"""
特征工程脚本：从 production_raw 读取，按时间顺序划分，训练段估计 Z-score 参数，
滑动窗口特征写入 production_features.feature_json。
运行：python scripts/production_anomaly/feature_engineering.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import PROD_WINDOW_SIZE, PRODUCTION_STATS_FILE  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.production_anomaly.features import (  # noqa: E402
    build_feature_frame,
    fit_zscore_stats,
    save_stats,
    time_split_tags,
)

META_KEY = "window"
META_COLS = "feature_columns"


def main() -> None:
    engine = get_engine()
    init_tables(engine)
    q = text(
        """
        SELECT id, ts, cost, mean_metric, std_metric, is_anomaly_injected
        FROM production_raw ORDER BY ts ASC
        """
    )
    with engine.connect() as c:
        raw = pd.read_sql(q, c)
    if raw.empty:
        raise SystemExit("production_raw 为空，请先运行 generate_data.py")
    raw = raw.rename(columns={"mean_metric": "mean", "std_metric": "std"})
    tags = time_split_tags(len(raw))
    raw["split_tag"] = tags
    train_mask = raw["split_tag"] == "train"
    stats = fit_zscore_stats(raw, train_mask)
    stats[META_KEY] = PROD_WINDOW_SIZE
    # 特征计算阶段不要带 is_anomaly_injected，否则与 inj merge 时 pandas 会生成 _x/_y 两列，找不到 is_anomaly_injected
    base = raw.drop(columns=["split_tag", "is_anomaly_injected"])
    out, feat_cols = build_feature_frame(base, stats, window=PROD_WINDOW_SIZE)
    # 必须用 id 对齐：仅用 ts merge 时，MySQL datetime 与 pandas 精度/类型不一致会导致匹配失败。
    inj = raw[["id", "is_anomaly_injected"]].drop_duplicates("id")
    out = out.merge(inj, on="id", how="left", validate="many_to_one")
    out["is_anomaly_injected"] = (
        pd.to_numeric(out["is_anomaly_injected"], errors="coerce").fillna(0).astype(int)
    )
    out.rename(columns={"id": "raw_id"}, inplace=True)

    save_stats(PRODUCTION_STATS_FILE, {**stats, META_COLS: feat_cols})

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM production_features"))

    records = []
    for _, row in out.iterrows():
        fj = {k: float(row[k]) for k in feat_cols}
        records.append(
            {
                "raw_id": int(row["raw_id"]) if pd.notna(row.get("raw_id")) else None,
                "ts": row["ts"],
                "split_tag": row["split_tag"],
                "feature_json": json.dumps(fj, ensure_ascii=False),
                "z_cost": float(row["z_cost"]),
                "z_mean": float(row["z_mean"]),
                "z_std": float(row["z_std"]),
                "is_anomaly_injected": int(row.get("is_anomaly_injected", 0)),
            }
        )

    with engine.begin() as conn:
        for r in records:
            conn.execute(
                text(
                    """
                    INSERT INTO production_features
                    (raw_id, ts, split_tag, feature_json, z_cost, z_mean, z_std, is_anomaly_injected)
                    VALUES (:raw_id, :ts, :split_tag, :feature_json, :z_cost, :z_mean, :z_std, :is_anomaly_injected)
                    """
                ),
                r,
            )
    te_pos = int(((out["split_tag"] == "test") & (out["is_anomaly_injected"] == 1)).sum())
    print(
        f"特征行数 {len(records)}，特征维度 {len(feat_cols)}；"
        f"注入正例合计 {int(out['is_anomaly_injected'].sum())}，test 段正例 {te_pos}。"
        f"若 test 段正例为 0 请检查造数脚本与 raw 表。"
    )
    print(f"统计量已保存 {PRODUCTION_STATS_FILE}")


if __name__ == "__main__":
    main()

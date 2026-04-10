"""
特征工程：构造滑动窗口监督样本，写入 supply_features 与 supply_lgbm_stats.json。
运行：python scripts/supply_forecast/feature_engineering.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import (  # noqa: E402
    SUPPLY_ROLL,
    SUPPLY_STATS_FILE,
    SUPPLY_WINDOW_SIZE,
)
from common.db import get_engine, init_tables  # noqa: E402
from common.supply_forecast.features import build_supervised_frame, save_stats  # noqa: E402


def main() -> None:
    engine = get_engine()
    init_tables(engine)
    q = text("SELECT id, ts, sales_qty FROM supply_sales_raw ORDER BY ts ASC")
    with engine.connect() as c:
        raw = pd.read_sql(q, c)
    if raw.empty:
        raise SystemExit("supply_sales_raw 为空，请先运行 generate_data.py")

    out, feat_cols = build_supervised_frame(raw, window=SUPPLY_WINDOW_SIZE, roll=SUPPLY_ROLL)
    meta = {
        "window": SUPPLY_WINDOW_SIZE,
        "roll": SUPPLY_ROLL,
        "feature_columns": feat_cols,
    }
    save_stats(SUPPLY_STATS_FILE, meta)

    records = []
    for _, row in out.iterrows():
        fj = {k: float(row[k]) for k in feat_cols}
        records.append(
            {
                "raw_end_id": int(row["raw_end_id"]) if pd.notna(row.get("raw_end_id")) else None,
                "ts": row["ts"],
                "split_tag": row["split_tag"],
                "feature_json": json.dumps(fj, ensure_ascii=False),
                "y": float(row["y"]),
            }
        )

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM supply_features"))
        for r in records:
            conn.execute(
                text(
                    """
                    INSERT INTO supply_features (raw_end_id, ts, split_tag, feature_json, y)
                    VALUES (:raw_end_id, :ts, :split_tag, :feature_json, :y)
                    """
                ),
                r,
            )

    te = int((out["split_tag"] == "test").sum())
    print(
        f"监督样本 {len(out)} 条（test={te}），特征维 {len(feat_cols)}，已写 {SUPPLY_STATS_FILE}"
    )


if __name__ == "__main__":
    main()

"""
模型训练脚本：在 train 段特征上仅使用 PyCaret 孤立森林（iforest），并保存模型到 models/。
验证集仅用于日志展示异常比例（可选）。
运行：python scripts/production_anomaly/train_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MODELS_DIR, PRODUCTION_MODEL_NAME  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.production_anomaly.features import load_stats  # noqa: E402
from common.config import PRODUCTION_STATS_FILE  # noqa: E402


def _load_feature_table(engine) -> pd.DataFrame:
    init_tables(engine)
    q = text("SELECT split_tag, feature_json, is_anomaly_injected FROM production_features ORDER BY ts ASC")
    with engine.connect() as c:
        df = pd.read_sql(q, c)
    if df.empty:
        raise SystemExit("production_features 为空，请先运行 feature_engineering.py")
    rows = []
    for _, r in df.iterrows():
        d = json.loads(r["feature_json"])
        d["split_tag"] = r["split_tag"]
        d["is_anomaly_injected"] = int(r["is_anomaly_injected"])
        rows.append(d)
    return pd.DataFrame(rows)


def main() -> None:
    if not PRODUCTION_STATS_FILE.exists():
        raise SystemExit(f"缺少统计文件 {PRODUCTION_STATS_FILE}，请先运行 feature_engineering.py")
    meta = load_stats(PRODUCTION_STATS_FILE)
    feat_cols = meta.get("feature_columns")
    if not feat_cols:
        raise SystemExit("统计文件中无 feature_columns")

    engine = get_engine()
    full = _load_feature_table(engine)
    train_df = full[full["split_tag"] == "train"][feat_cols].reset_index(drop=True)
    if len(train_df) < 30:
        raise SystemExit("训练样本过少，请检查造数或窗口设置。")

    try:
        from pycaret.anomaly import AnomalyExperiment
    except ImportError as e:
        raise SystemExit("未安装 pycaret，请执行: pip install pycaret") from e

    exp = AnomalyExperiment()
    exp.setup(data=train_df, session_id=42)
    frac = min(0.12, max(0.04, 6.0 / max(len(train_df), 100)))
    model = exp.create_model("iforest", fraction=frac)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_base = str((MODELS_DIR / PRODUCTION_MODEL_NAME).resolve())
    # PyCaret 3：函数式 save_model() 依赖全局 _CURRENT_EXPERIMENT，OOP 必须用 exp.save_model()
    exp.save_model(model, model_name=out_base, verbose=False)
    print(f"已保存 PyCaret 模型: {out_base}.pkl")

    val_df = full[full["split_tag"] == "val"][feat_cols]
    if len(val_df):
        val_pred = exp.predict_model(model, data=val_df)
        acol = "Anomaly" if "Anomaly" in val_pred.columns else next(c for c in val_pred.columns if "Anomaly" in c)
        ser = val_pred[acol]
        rate = float(pd.to_numeric(ser, errors="coerce").fillna(0).clip(0, 1).mean())
        print(f"验证集异常占比（模型输出）约 {rate:.2%}（列 {acol}）")


if __name__ == "__main__":
    main()

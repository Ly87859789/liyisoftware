"""
训练：仅使用 train 段样本，PyCaret 回归 + LightGBM，保存 models/supply_lgbm.pkl。
运行：python scripts/supply_forecast/train_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MODELS_DIR, SUPPLY_MODEL_NAME, SUPPLY_STATS_FILE  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.supply_forecast.features import load_stats  # noqa: E402
from common.supply_forecast.pycaret_pred import prediction_output_column  # noqa: E402


def _load_supervised(engine) -> pd.DataFrame:
    init_tables(engine)
    q = text("SELECT split_tag, feature_json, y FROM supply_features ORDER BY ts ASC")
    with engine.connect() as c:
        df = pd.read_sql(q, c)
    if df.empty:
        raise SystemExit("supply_features 为空，请先运行 feature_engineering.py")
    rows = []
    for _, r in df.iterrows():
        d = json.loads(r["feature_json"])
        d["y"] = float(r["y"])
        d["split_tag"] = r["split_tag"]
        rows.append(d)
    return pd.DataFrame(rows)


def main() -> None:
    if not SUPPLY_STATS_FILE.exists():
        raise SystemExit(f"缺少 {SUPPLY_STATS_FILE}")
    meta = load_stats(SUPPLY_STATS_FILE)
    feat_cols = meta["feature_columns"]

    engine = get_engine()
    full = _load_supervised(engine)
    train_df = full[full["split_tag"] == "train"][feat_cols + ["y"]].reset_index(drop=True)
    if len(train_df) < 40:
        raise SystemExit("训练样本过少")

    try:
        from pycaret.regression import RegressionExperiment
    except ImportError as e:
        raise SystemExit("请安装 pycaret") from e

    exp = RegressionExperiment()
    exp.setup(data=train_df, target="y", session_id=7, verbose=False)
    model = exp.create_model("lightgbm")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_base = str((MODELS_DIR / SUPPLY_MODEL_NAME).resolve())
    exp.save_model(model, model_name=out_base, verbose=False)
    print(f"已保存模型: {out_base}.pkl")

    val = full[full["split_tag"] == "val"][feat_cols + ["y"]]
    if len(val):
        vp = exp.predict_model(model, data=val[feat_cols])
        pred_col = prediction_output_column(vp)
        err = (vp[pred_col].astype(float) - val["y"].values) ** 2
        print(f"验证集 RMSE(近似): {float(err.mean()) ** 0.5:.4f}")


if __name__ == "__main__":
    main()

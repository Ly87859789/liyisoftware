"""
评估：test 段 RMSE / MAPE；可选对比简单移动平均基线。
运行：python scripts/supply_forecast/evaluate_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MODELS_DIR, SUPPLY_MODEL_NAME, SUPPLY_STATS_FILE  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.supply_forecast.features import load_stats  # noqa: E402
from common.supply_forecast.pycaret_pred import prediction_output_column  # noqa: E402


def main() -> None:
    meta = load_stats(SUPPLY_STATS_FILE)
    feat_cols = meta["feature_columns"]
    engine = get_engine()
    init_tables(engine)
    q = text("SELECT split_tag, feature_json, y FROM supply_features ORDER BY ts ASC")
    with engine.connect() as c:
        rawf = pd.read_sql(q, c)
    test_rows = []
    for _, r in rawf.iterrows():
        if r["split_tag"] != "test":
            continue
        d = json.loads(r["feature_json"])
        d["y"] = float(r["y"])
        test_rows.append(d)
    test_df = pd.DataFrame(test_rows)
    if test_df.empty:
        raise SystemExit("无测试集")
    X = test_df[feat_cols]
    y = test_df["y"].values

    try:
        from pycaret.regression import load_model, predict_model
    except ImportError as e:
        raise SystemExit("请安装 pycaret") from e

    pkl = (MODELS_DIR / SUPPLY_MODEL_NAME).with_suffix(".pkl")
    if not pkl.exists():
        raise SystemExit(f"缺少模型 {pkl}")
    model = load_model(str(pkl.parent / pkl.stem))
    pred = predict_model(model, data=X)
    pc = prediction_output_column(pred)
    yhat = pred[pc].astype(float).values
    rmse = float(np.sqrt(np.mean((yhat - y) ** 2)))
    mape = float(np.mean(np.abs((yhat - y) / np.maximum(y, 1e-6)))) * 100
    print("=== 测试集（LightGBM）===")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAPE: {mape:.2f}%")


if __name__ == "__main__":
    main()

"""加载 LightGBM 管道并对历史销量递归预测未来若干天（仅模型推理，不含移动平均）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from common.config import (
    MODELS_DIR,
    SUPPLY_FORECAST_DAYS,
    SUPPLY_MODEL_NAME,
    SUPPLY_STATS_FILE,
)
from common.supply_forecast.features import load_stats, row_from_history
from common.supply_forecast.pycaret_pred import prediction_output_column


def load_model_path() -> Path:
    pkl = (MODELS_DIR / SUPPLY_MODEL_NAME).with_suffix(".pkl")
    if not pkl.exists():
        raise FileNotFoundError(f"未找到模型 {pkl}，请先运行 scripts/supply_forecast/train_model.py")
    return pkl


def forecast_lightgbm_recursive(
    sales_history: List[float],
    days: int = SUPPLY_FORECAST_DAYS,
) -> Tuple[List[float], Dict[str, Any]]:
    """仅 LightGBM 递归多步预测，不包含移动平均基线。"""
    meta = load_stats(SUPPLY_STATS_FILE)
    feat_cols = meta["feature_columns"]
    window = int(meta.get("window", 14))
    roll = int(meta.get("roll", 7))

    from pycaret.regression import load_model, predict_model

    pkl = load_model_path()
    model = load_model(str(pkl.parent / pkl.stem))
    hist = [float(x) for x in sales_history]
    if len(hist) < window:
        raise ValueError(f"历史销量长度需 >= {window}")

    preds: List[float] = []
    for _ in range(days):
        row = row_from_history(hist, window=window, roll=roll)
        X = pd.DataFrame([row])[feat_cols]
        out = predict_model(model, data=X)
        yhat = float(out[prediction_output_column(out)].iloc[0])
        yhat = max(0.0, yhat)
        preds.append(yhat)
        hist.append(yhat)

    detail = {
        "model": "lightgbm_recursive",
        "window": window,
        "roll": roll,
    }
    return preds, detail


def forecast_recursive(
    sales_history: List[float],
    days: int = SUPPLY_FORECAST_DAYS,
) -> Tuple[List[float], Dict[str, Any]]:
    """
    兼容旧调用：LightGBM 预测 + 在 detail 中附带 MA 基线（仍由一处返回）。
    工作流请改用 forecast_lightgbm_recursive + 独立 MA 节点。
    """
    from common.supply_forecast.features import moving_average_forecast as ma_forecast

    preds, detail = forecast_lightgbm_recursive(sales_history, days=days)
    ma7 = ma_forecast(
        [float(x) for x in sales_history],
        days=days,
        ma_window=min(7, len(sales_history)),
    )
    detail = {**detail, "ma7_baseline": ma7}
    return preds, detail


def forecast_from_message(
    sales_history: List[float],
    days: int = SUPPLY_FORECAST_DAYS,
) -> Dict[str, Any]:
    preds, detail = forecast_recursive(sales_history, days=days)
    return {
        "forecast_7d": [{"day": i + 1, "sales_pred": preds[i]} for i in range(len(preds))],
        "detail": detail,
    }

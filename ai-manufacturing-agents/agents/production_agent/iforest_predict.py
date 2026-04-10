"""加载 PyCaret 保存的孤立森林模型并对单行特征推理。"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from common.config import MODELS_DIR, PRODUCTION_MODEL_NAME


def _pick_anomaly_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c == "Anomaly" or "Anomaly" in c:
            return c
    raise ValueError("预测结果缺少 Anomaly 列: " + ",".join(df.columns))


def load_model_path() -> Path:
    base = (MODELS_DIR / PRODUCTION_MODEL_NAME).resolve()
    pkl = base.with_suffix(".pkl")
    if not pkl.exists():
        raise FileNotFoundError(f"未找到模型 {pkl}，请先运行 scripts/production_anomaly/train_model.py")
    return pkl


def predict_is_anomaly(feature_row: pd.Series, feature_columns: list[str]) -> Tuple[bool, pd.DataFrame]:
    from pycaret.anomaly import load_model, predict_model

    pkl = load_model_path()
    model = load_model(str(pkl.parent / pkl.stem))
    X = pd.DataFrame([feature_row[feature_columns].values], columns=feature_columns)
    out = predict_model(model, data=X)
    col = _pick_anomaly_column(out)
    v = out.iloc[0][col]
    try:
        flag = float(v) > 0.5 or int(v) == 1
    except (TypeError, ValueError):
        flag = str(v).lower() in ("1", "true", "yes", "anomaly")
    return bool(flag), out

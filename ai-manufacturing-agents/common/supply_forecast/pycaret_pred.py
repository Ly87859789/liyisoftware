"""解析 PyCaret 回归 predict_model 输出中的预测列名。"""
from __future__ import annotations

import pandas as pd


def prediction_output_column(df: pd.DataFrame) -> str:
    """
    PyCaret 2/3 常见列名：Label、prediction_label（大小写与版本有关）。
    不可用 ``\"Label\" in col`` 去匹配 ``prediction_label``（子串规则不一致）。
    """
    for col in df.columns:
        key = col if isinstance(col, str) else "_".join(str(x) for x in col) if isinstance(col, tuple) else str(col)
        low = key.lower()
        if low in ("label", "prediction_label"):
            return col
    for col in df.columns:
        key = str(col).lower()
        if "prediction" in key and "label" in key:
            return col
    raise ValueError("未找到预测列（Label / prediction_label），当前列: " + ",".join(map(str, df.columns)))

"""滑动窗口 + 滚动统计，监督学习目标为次日销量 y = sales[t+1]。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from common.config import SUPPLY_ROLL, SUPPLY_TRAIN_RATIO, SUPPLY_VAL_RATIO, SUPPLY_WINDOW_SIZE


def time_split_tags(n: int, train_ratio: float = SUPPLY_TRAIN_RATIO, val_ratio: float = SUPPLY_VAL_RATIO) -> List[str]:
    if n <= 0:
        return []
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)
    tags: List[str] = []
    for i in range(n):
        if i < n_train:
            tags.append("train")
        elif i < n_train + n_val:
            tags.append("val")
        else:
            tags.append("test")
    return tags


def feature_column_names(window: int = SUPPLY_WINDOW_SIZE, roll: int = SUPPLY_ROLL) -> List[str]:
    cols = [f"lag_{i}" for i in range(1, window + 1)]
    cols.extend([f"roll_mean_{roll}", f"roll_std_{roll}"])
    return cols


def build_supervised_frame(
    raw: pd.DataFrame,
    window: int = SUPPLY_WINDOW_SIZE,
    roll: int = SUPPLY_ROLL,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    raw 需含列 ts, sales_qty，按 ts 升序。
    每个样本：用 [t-window+1, t] 的销量构造特征，预测 y = sales[t+1]。
    """
    df = raw.sort_values("ts").reset_index(drop=True)
    sales = df["sales_qty"].astype(float).values
    dates = df["ts"].values
    raw_ids = df["id"].values if "id" in df.columns else None
    n = len(sales)
    feat_cols = feature_column_names(window, roll)
    rows: List[Dict[str, Any]] = []
    for t in range(window - 1, n - 1):
        seg = sales[t - window + 1 : t + 1]
        lags = seg[::-1]
        row: Dict[str, Any] = {f"lag_{i+1}": float(lags[i]) for i in range(window)}
        tail = seg[-roll:] if len(seg) >= roll else seg
        row[f"roll_mean_{roll}"] = float(np.mean(tail))
        row[f"roll_std_{roll}"] = float(np.std(tail)) if len(tail) > 1 else 0.0
        row["y"] = float(sales[t + 1])
        row["ts"] = dates[t]
        row["raw_end_id"] = int(raw_ids[t]) if raw_ids is not None else None
        rows.append(row)
    out = pd.DataFrame(rows)
    tags = time_split_tags(len(out))
    out["split_tag"] = tags[: len(out)]
    return out, feat_cols


def row_from_history(
    history: List[float],
    window: int = SUPPLY_WINDOW_SIZE,
    roll: int = SUPPLY_ROLL,
) -> Dict[str, float]:
    """由最近 window 个销量构造单行特征（不含 y）。"""
    if len(history) < window:
        raise ValueError(f"历史长度需 >= 滑动窗口 {window}，当前 {len(history)}")
    seg = np.array(history[-window:], dtype=float)
    lags = seg[::-1]
    row = {f"lag_{i+1}": float(lags[i]) for i in range(window)}
    tail = seg[-roll:] if len(seg) >= roll else seg
    row[f"roll_mean_{roll}"] = float(np.mean(tail))
    row[f"roll_std_{roll}"] = float(np.std(tail)) if len(tail) > 1 else 0.0
    return row


def moving_average_forecast(history: List[float], days: int = 7, ma_window: int = 7) -> List[float]:
    """简单移动平均：用最近 ma_window 天均值为常数预测未来 days 天。"""
    if not history:
        return [0.0] * days
    w = min(ma_window, len(history))
    m = float(np.mean(history[-w:]))
    return [max(0.0, m)] * days


def save_stats(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_stats(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

"""特征工程：基于 cost/mean/std 的滑动窗口与 Z-score（训练集估计均值方差，避免泄露）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from common.config import (
    PROD_TRAIN_RATIO,
    PROD_VAL_RATIO,
    PROD_WINDOW_SIZE,
    Z_LEVEL_MILD,
    Z_LEVEL_MODERATE,
    Z_LEVEL_SEVERE,
)

RAW_COLS = ["cost", "mean", "std"]


def time_split_tags(n: int, train_ratio: float = PROD_TRAIN_RATIO, val_ratio: float = PROD_VAL_RATIO) -> List[str]:
    """按时间顺序划分 train / val / test 标签。"""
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


def fit_zscore_stats(df: pd.DataFrame, train_mask: pd.Series) -> Dict[str, Dict[str, float]]:
    """仅在训练段估计各列均值与标准差。"""
    sub = df.loc[train_mask, RAW_COLS].astype(float)
    stats: Dict[str, Dict[str, float]] = {}
    for c in RAW_COLS:
        mu = float(sub[c].mean())
        sigma = float(sub[c].std(ddof=0))
        if sigma < 1e-9:
            sigma = 1.0
        stats[c] = {"mu": mu, "sigma": sigma}
    return stats


def apply_zscores(df: pd.DataFrame, stats: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    for c in RAW_COLS:
        mu = stats[c]["mu"]
        sigma = stats[c]["sigma"]
        out[f"z_{c}"] = (out[c].astype(float) - mu) / sigma
    return out


def add_rolling_window_features(df: pd.DataFrame, window: int = PROD_WINDOW_SIZE) -> pd.DataFrame:
    """在 z 列上增加滑动窗口统计（min_periods=window 保证完整滑动窗）。"""
    out = df.copy()
    zcols = [f"z_{c}" for c in RAW_COLS]
    for zc in zcols:
        out[f"{zc}_roll_mean_{window}"] = out[zc].rolling(window=window, min_periods=window).mean()
        out[f"{zc}_roll_std_{window}"] = (
            out[zc].rolling(window=window, min_periods=window).std(ddof=0).fillna(0.0)
        )
    return out


def feature_columns_for_model(df: pd.DataFrame, window: int = PROD_WINDOW_SIZE) -> List[str]:
    zcols = [f"z_{c}" for c in RAW_COLS]
    extra = []
    for zc in zcols:
        extra.extend([f"{zc}_roll_mean_{window}", f"{zc}_roll_std_{window}"])
    cols = zcols + extra
    return [c for c in cols if c in df.columns]


def build_feature_frame(
    df: pd.DataFrame,
    stats: Dict[str, Dict[str, float]],
    window: int = PROD_WINDOW_SIZE,
) -> Tuple[pd.DataFrame, List[str]]:
    """对完整时间序列构建特征表（含 split_tag）。"""
    df = df.sort_values("ts").reset_index(drop=True)
    tags = time_split_tags(len(df))
    out = df.copy()
    out["split_tag"] = tags[: len(out)]
    out = apply_zscores(out, stats)
    out = add_rolling_window_features(out, window=window)
    feat_cols = feature_columns_for_model(out, window=window)
    out = out.dropna(subset=feat_cols).reset_index(drop=True)
    return out, feat_cols


def max_abs_z(row: pd.Series) -> float:
    return float(max(abs(row.get(f"z_{c}", 0.0)) for c in RAW_COLS))


def zscore_severity_label(z_max: float) -> Tuple[int, str]:
    """返回等级 0-3 与中文标签。"""
    if z_max < Z_LEVEL_MILD:
        return 0, "正常"
    if z_max < Z_LEVEL_MODERATE:
        return 1, "轻度偏离"
    if z_max < Z_LEVEL_SEVERE:
        return 2, "中度偏离"
    return 3, "重度偏离"


def combined_level(iforest_anomaly: bool, z_max: float) -> Tuple[int, str]:
    """综合孤立森林与 Z：模型判异且 Z 仍显示正常时，标记为轻度（模型检出）。"""
    zlev, zlab = zscore_severity_label(z_max)
    if iforest_anomaly and zlev == 0:
        return 1, "轻度（模型检出）"
    return zlev, zlab


def save_stats(path: Path, stats: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def load_stats(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pop_training_meta(meta: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, float]], int, List[str]]:
    """从持久化 JSON 中分离 Z-score 参数、窗口长度与特征列名。"""
    d = dict(meta)
    feat_cols = list(d.pop("feature_columns", []) or [])
    window = int(d.pop("window", PROD_WINDOW_SIZE))
    # 剩余键应为 cost / mean / std
    return d, window, feat_cols  # type: ignore[return-value]


def compute_latest_features(
    df: pd.DataFrame,
    stats: Dict[str, Dict[str, float]],
    window: int,
    feat_cols: List[str],
) -> pd.Series:
    """
    使用已保存的训练期 Z-score 统计量，对包含当前点在内的历史片段计算最后一行特征向量。
    df 需含列 ts, cost, mean, std，按时间升序；长度建议 >= window。
    """
    df = df.sort_values("ts").reset_index(drop=True)
    out = apply_zscores(df, stats)
    out = add_rolling_window_features(out, window=window)
    out = out.dropna(subset=feat_cols)
    if out.empty:
        raise ValueError("历史数据不足，无法形成完整滑动窗口特征，请增加采样条数。")
    return out.iloc[-1][feat_cols]

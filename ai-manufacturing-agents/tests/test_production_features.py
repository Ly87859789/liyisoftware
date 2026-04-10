"""特征与等级逻辑单元测试（不依赖 MySQL / PyCaret）。"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common.production_anomaly.features import (
    combined_level,
    compute_latest_features,
    fit_zscore_stats,
    time_split_tags,
    zscore_severity_label,
)


def test_time_split_tags_sum():
    tags = time_split_tags(100, train_ratio=0.7, val_ratio=0.15)
    assert len(tags) == 100
    assert tags[0] == "train"
    assert tags[-1] == "test"


def test_zscore_levels():
    assert zscore_severity_label(0.5)[0] == 0
    assert zscore_severity_label(2.5)[0] == 1
    assert zscore_severity_label(3.5)[0] == 2
    assert zscore_severity_label(5.0)[0] == 3


def test_combined_level():
    assert combined_level(False, 0.5)[0] == 0
    assert combined_level(True, 0.5)[0] == 1


def test_compute_latest_features_small_series():
    rng = np.random.default_rng(0)
    n = 30
    start = datetime(2025, 1, 1)
    ts = [start + timedelta(hours=i) for i in range(n)]
    df = pd.DataFrame(
        {
            "ts": ts,
            "cost": rng.normal(100, 1, n),
            "mean": rng.normal(50, 0.5, n),
            "std": rng.uniform(0.5, 2.0, n),
        }
    )
    train_mask = pd.Series([i < int(n * 0.7) for i in range(n)])
    stats = fit_zscore_stats(df, train_mask)
    window = 14
    feat_cols = [
        "z_cost",
        "z_mean",
        "z_std",
        f"z_cost_roll_mean_{window}",
        f"z_cost_roll_std_{window}",
        f"z_mean_roll_mean_{window}",
        f"z_mean_roll_std_{window}",
        f"z_std_roll_mean_{window}",
        f"z_std_roll_std_{window}",
    ]
    row = compute_latest_features(df, stats, window, feat_cols)
    assert len(row) == len(feat_cols)


def test_pop_training_meta_roundtrip(tmp_path):
    from common.production_anomaly.features import load_stats, pop_training_meta, save_stats

    p = tmp_path / "s.json"
    payload = {
        "cost": {"mu": 1.0, "sigma": 1.0},
        "mean": {"mu": 2.0, "sigma": 1.0},
        "std": {"mu": 0.5, "sigma": 0.1},
        "window": 14,
        "feature_columns": ["z_cost", "z_mean"],
    }
    save_stats(p, payload)
    raw = load_stats(p)
    stats, w, cols = pop_training_meta(raw)
    assert w == 14
    assert cols == ["z_cost", "z_mean"]
    assert "cost" in stats

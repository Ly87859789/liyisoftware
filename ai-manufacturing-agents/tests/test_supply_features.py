"""供应链特征单元测试（不依赖 PyCaret / MySQL）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.supply_forecast.features import (
    build_supervised_frame,
    moving_average_forecast,
    row_from_history,
    time_split_tags,
)


def test_time_split_tags():
    t = time_split_tags(100)
    assert len(t) == 100
    assert t[0] == "train"
    assert t[-1] == "test"


def test_row_from_history():
    h = [float(i) for i in range(20)]
    r = row_from_history(h, window=14, roll=7)
    assert "lag_1" in r
    assert len(r) == 14 + 2


def test_moving_average_forecast():
    f = moving_average_forecast([10.0, 12.0, 11.0], days=3, ma_window=2)
    assert len(f) == 3
    assert abs(f[0] - 11.0) < 1e-6


def test_build_supervised_frame():
    n = 50
    df = pd.DataFrame(
        {
            "id": range(n),
            "ts": pd.date_range("2024-01-01", periods=n, freq="D"),
            "sales_qty": np.linspace(100, 120, n) + np.random.default_rng(0).normal(0, 1, n),
        }
    )
    out, cols = build_supervised_frame(df, window=10, roll=7)
    assert "y" in out.columns
    assert "split_tag" in out.columns
    assert len(cols) == 10 + 2
    assert len(out) == n - 10

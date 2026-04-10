"""
造数脚本：向 MySQL `production_raw` 写入模拟 cost / mean / std 时间序列，并注入已知异常点。
运行（项目根目录）：python scripts/production_anomaly/generate_data.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MYSQL_DATABASE, PROD_TRAIN_RATIO, PROD_VAL_RATIO  # noqa: E402
from common.db import ensure_database_exists, get_engine, init_tables  # noqa: E402


def main() -> None:
    ensure_database_exists()
    engine = get_engine()
    init_tables(engine)

    rng = np.random.default_rng(2026)
    n = 600
    start = datetime(2025, 1, 1, 8, 0, 0)
    ts_list = [start + timedelta(hours=i) for i in range(n)]

    base_cost = 120 + np.cumsum(rng.normal(0, 0.4, n))
    base_mean = 98.5 + 0.01 * np.arange(n) + rng.normal(0, 0.15, n)
    base_std = 1.2 + 0.002 * np.sin(np.linspace(0, 20, n)) + rng.normal(0, 0.05, n)

    inj = np.zeros(n, dtype=np.int8)
    # 与特征工程中的时间划分一致，按段注入，保证 train/val/test 在原始序列上都有异常点，
    # 避免测试集评估时 y_true 全为 0、类别 1 指标无意义。
    n_train = int(n * PROD_TRAIN_RATIO)
    n_val = int(n * PROD_VAL_RATIO)
    n_test = n - n_train - n_val
    segments = [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, n)]
    target = max(15, int(n * 0.06))
    base_each, rem = divmod(target, 3)
    counts = [base_each + (1 if i < rem else 0) for i in range(3)]
    idx_set: list[int] = []
    for (lo, hi), k in zip(segments, counts):
        k = min(k, hi - lo)
        part = rng.choice(np.arange(lo, hi), size=k, replace=False)
        idx_set.extend(int(x) for x in part)
    for i in idx_set:
        base_cost[i] += rng.normal(25, 5)
        base_mean[i] += rng.normal(4, 1.2)
        base_std[i] += rng.normal(2.5, 0.6)
        inj[i] = 1

    df = pd.DataFrame(
        {
            "ts": ts_list,
            "cost": np.round(base_cost, 4),
            "mean_metric": np.round(base_mean, 4),
            "std_metric": np.round(np.maximum(0.05, base_std), 4),
            "is_anomaly_injected": inj,
        }
    )

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM production_raw"))
        conn.execute(text("DELETE FROM production_features"))
    rows = df.to_dict(orient="records")
    with engine.begin() as conn:
        for r in rows:
            conn.execute(
                text(
                    """
                    INSERT INTO production_raw (ts, cost, mean_metric, std_metric, is_anomaly_injected)
                    VALUES (:ts, :cost, :mean_metric, :std_metric, :is_anomaly_injected)
                    """
                ),
                r,
            )
    tr = int(inj[:n_train].sum())
    va = int(inj[n_train : n_train + n_val].sum())
    te = int(inj[n_train + n_val :].sum())
    print(
        f"已写入 {len(rows)} 条到 {MYSQL_DATABASE}.production_raw（注入异常共 {int(inj.sum())} 条；"
        f"train/val/test 段内分别 {tr}/{va}/{te} 条）。"
    )


if __name__ == "__main__":
    main()

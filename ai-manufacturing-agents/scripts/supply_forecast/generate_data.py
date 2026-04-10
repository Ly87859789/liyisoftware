"""
造数脚本：写入 supply_sales_raw 日销量序列（趋势 + 周内季节 + 噪声）。
运行：python scripts/supply_forecast/generate_data.py
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import MYSQL_DATABASE  # noqa: E402
from common.db import ensure_database_exists, get_engine, init_tables  # noqa: E402


def main() -> None:
    ensure_database_exists()
    engine = get_engine()
    init_tables(engine)

    rng = np.random.default_rng(2026)
    n = 900
    start = date(2023, 1, 1)
    days = [start + timedelta(days=i) for i in range(n)]

    t = np.arange(n, dtype=float)
    base = 80 + 0.03 * t + 8 * np.sin(2 * np.pi * t / 7.0)
    sales = base + rng.normal(0, 6, n)
    sales = np.maximum(5.0, sales)

    df = pd.DataFrame({"ts": days, "sales_qty": np.round(sales, 2)})

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM supply_features"))
        conn.execute(text("DELETE FROM supply_sales_raw"))

    rows = df.to_dict(orient="records")
    with engine.begin() as conn:
        for r in rows:
            conn.execute(
                text("INSERT INTO supply_sales_raw (ts, sales_qty) VALUES (:ts, :sales_qty)"),
                {"ts": r["ts"], "sales_qty": r["sales_qty"]},
            )
    print(f"已写入 {len(rows)} 条到 {MYSQL_DATABASE}.supply_sales_raw。")


if __name__ == "__main__":
    main()

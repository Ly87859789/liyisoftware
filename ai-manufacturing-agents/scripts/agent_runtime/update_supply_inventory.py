"""
更新 supply_inventory_snapshot（当前库存、提前期），供供应链 Agent 自然语言入口使用。
项目根目录运行:
  python scripts/agent_runtime/update_supply_inventory.py --stock 800 --lead 10
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sqlalchemy import text  # noqa: E402

from common.db import get_engine, init_tables  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stock", type=float, default=500.0, help="当前库存数量")
    p.add_argument("--lead", type=int, default=7, help="采购提前期（天）")
    args = p.parse_args()

    engine = get_engine()
    init_tables(engine)
    is_sqlite = str(engine.url).startswith("sqlite")
    with engine.begin() as c:
        if is_sqlite:
            c.execute(
                text(
                    "INSERT OR REPLACE INTO supply_inventory_snapshot (id, stock_qty, lead_time_days, updated_at) "
                    "VALUES (1, :sq, :ld, :ts)"
                ),
                {"sq": args.stock, "ld": max(1, min(90, args.lead)), "ts": datetime.utcnow()},
            )
        else:
            c.execute(
                text(
                    "INSERT INTO supply_inventory_snapshot (id, stock_qty, lead_time_days, updated_at) "
                    "VALUES (1, :sq, :ld, :ts) ON DUPLICATE KEY UPDATE "
                    "stock_qty=VALUES(stock_qty), lead_time_days=VALUES(lead_time_days), updated_at=VALUES(updated_at)"
                ),
                {"sq": args.stock, "ld": max(1, min(90, args.lead)), "ts": datetime.utcnow()},
            )
    print("已更新 supply_inventory_snapshot id=1")


if __name__ == "__main__":
    main()

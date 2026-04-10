"""本地 MySQL 连接与表初始化（数据库：smart_manufact_demo）。"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Generator, Iterator, List, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from common.config import MYSQL_DATABASE, MYSQL_URL


def get_engine(url: Optional[str] = None) -> Engine:
    use_sqlite = os.environ.get("SMART_MANUFACT_USE_SQLITE", "").lower() in ("1", "true", "yes")
    if use_sqlite:
        path = os.environ.get("SMART_MANUFACT_SQLITE_PATH", ":memory:")
        return create_engine(f"sqlite:///{path}" if path != ":memory:" else "sqlite:///:memory:", future=True)
    return create_engine(url or MYSQL_URL, pool_pre_ping=True, pool_recycle=3600, future=True)


def ensure_database_exists() -> None:
    """若仅配置了库名，尝试创建数据库（需用户已授权）。"""
    if os.environ.get("SMART_MANUFACT_USE_SQLITE"):
        return
    root = MYSQL_URL.rsplit("/", 1)[0]
    eng = create_engine(root, future=True)
    with eng.begin() as c:
        c.execute(text(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}` CHARACTER SET utf8mb4"))
    eng.dispose()


INIT_SQL_MYSQL = """
CREATE TABLE IF NOT EXISTS production_raw (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  ts DATETIME NOT NULL,
  cost DOUBLE NOT NULL,
  mean_metric DOUBLE NOT NULL,
  std_metric DOUBLE NOT NULL,
  is_anomaly_injected TINYINT NOT NULL DEFAULT 0,
  INDEX idx_ts (ts)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS production_features (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  raw_id BIGINT NULL,
  ts DATETIME NOT NULL,
  split_tag VARCHAR(16) NOT NULL,
  feature_json JSON NOT NULL,
  z_cost DOUBLE NULL,
  z_mean DOUBLE NULL,
  z_std DOUBLE NULL,
  is_anomaly_injected TINYINT NOT NULL DEFAULT 0,
  INDEX idx_ts (ts),
  INDEX idx_split (split_tag)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS supply_sales_raw (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  ts DATE NOT NULL,
  sales_qty DOUBLE NOT NULL,
  INDEX idx_ts (ts)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS supply_features (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  raw_end_id BIGINT NULL,
  ts DATE NOT NULL,
  split_tag VARCHAR(16) NOT NULL,
  feature_json JSON NOT NULL,
  y DOUBLE NOT NULL,
  INDEX idx_ts (ts),
  INDEX idx_split (split_tag)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS supply_inventory_snapshot (
  id INT NOT NULL PRIMARY KEY,
  stock_qty DOUBLE NULL COMMENT '当前可用库存，供补货建议',
  lead_time_days INT NOT NULL DEFAULT 7,
  updated_at DATETIME NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS customer_kb_documents (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  title VARCHAR(512) NOT NULL,
  category VARCHAR(128),
  body MEDIUMTEXT NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS customer_kb_chunks (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  doc_id BIGINT NOT NULL,
  chunk_index INT NOT NULL,
  content TEXT NOT NULL,
  INDEX idx_doc (doc_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

INIT_SQL_SQLITE = """
CREATE TABLE IF NOT EXISTS production_raw (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TIMESTAMP NOT NULL,
  cost REAL NOT NULL,
  mean_metric REAL NOT NULL,
  std_metric REAL NOT NULL,
  is_anomaly_injected INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS production_features (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id INTEGER,
  ts TIMESTAMP NOT NULL,
  split_tag VARCHAR(16) NOT NULL,
  feature_json TEXT NOT NULL,
  z_cost REAL,
  z_mean REAL,
  z_std REAL,
  is_anomaly_injected INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS supply_sales_raw (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts DATE NOT NULL,
  sales_qty REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS supply_features (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_end_id INTEGER,
  ts DATE NOT NULL,
  split_tag VARCHAR(16) NOT NULL,
  feature_json TEXT NOT NULL,
  y REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS supply_inventory_snapshot (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  stock_qty REAL NULL,
  lead_time_days INTEGER NOT NULL DEFAULT 7,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS customer_kb_documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title VARCHAR(512) NOT NULL,
  category VARCHAR(128),
  body TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS customer_kb_chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id INTEGER NOT NULL,
  chunk_index INTEGER NOT NULL,
  content TEXT NOT NULL
);
"""


def init_tables(engine: Optional[Engine] = None) -> None:
    eng = engine or get_engine()
    is_sqlite = str(eng.url).startswith("sqlite")
    sql_blob = INIT_SQL_SQLITE if is_sqlite else INIT_SQL_MYSQL
    with eng.begin() as c:
        for stmt in sql_blob.split(";"):
            s = stmt.strip()
            if s:
                c.execute(text(s))
        # 单行库存快照，便于 Agent 自然语言入口读取
        if is_sqlite:
            c.execute(
                text(
                    "INSERT OR IGNORE INTO supply_inventory_snapshot (id, stock_qty, lead_time_days) "
                    "VALUES (1, 500.0, 7)"
                )
            )
        else:
            c.execute(
                text(
                    "INSERT IGNORE INTO supply_inventory_snapshot (id, stock_qty, lead_time_days) "
                    "VALUES (1, 500.0, 7)"
                )
            )


@contextmanager
def session_scope(engine: Engine) -> Generator[Any, None, None]:
    from sqlalchemy.orm import sessionmaker

    Session = sessionmaker(bind=engine)
    s = Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def fetch_production_history(engine: Engine, limit: int = 200) -> "Any":
    import pandas as pd

    q = text(
        """
        SELECT id, ts, cost, mean_metric, std_metric
        FROM production_raw
        ORDER BY ts DESC
        LIMIT :lim
        """
    )
    with engine.connect() as c:
        df = pd.read_sql(q, c, params={"lim": limit})
    if df.empty:
        return df
    df = df.rename(columns={"mean_metric": "mean", "std_metric": "std"})
    return df.sort_values("ts").reset_index(drop=True)


def fetch_latest_production_point(engine: Engine) -> Optional[Dict[str, Any]]:
    """最新一条产线原始指标（用于生产 Agent 自然语言入口，无需手填 cost/mean/std）。"""
    q = text(
        """
        SELECT ts, cost, mean_metric, std_metric
        FROM production_raw
        ORDER BY ts DESC
        LIMIT 1
        """
    )
    with engine.connect() as c:
        row = c.execute(q).mappings().first()
    if not row:
        return None
    return {
        "ts": row["ts"],
        "cost": float(row["cost"]),
        "mean": float(row["mean_metric"]),
        "std": float(row["std_metric"]),
    }


def fetch_supply_sales_recent(engine: Engine, limit: int) -> List[float]:
    """按时间正序返回最近 limit 天的销量序列（用于供应链预测）。"""
    import pandas as pd

    q = text(
        """
        SELECT ts, sales_qty
        FROM supply_sales_raw
        ORDER BY ts DESC
        LIMIT :lim
        """
    )
    with engine.connect() as c:
        df = pd.read_sql(q, c, params={"lim": int(max(1, limit))})
    if df.empty:
        return []
    df = df.sort_values("ts").reset_index(drop=True)
    return [float(x) for x in df["sales_qty"].tolist()]


def fetch_supply_inventory_snapshot(engine: Engine) -> Dict[str, Any]:
    """单行库存与提前期（supply_inventory_snapshot.id=1）。"""
    q = text(
        """
        SELECT stock_qty, lead_time_days, updated_at
        FROM supply_inventory_snapshot
        WHERE id = 1
        """
    )
    with engine.connect() as c:
        row = c.execute(q).mappings().first()
    if not row:
        return {"stock_qty": None, "lead_time_days": 7, "updated_at": None}
    lead = int(row["lead_time_days"] or 7)
    sq = row["stock_qty"]
    return {
        "stock_qty": float(sq) if sq is not None else None,
        "lead_time_days": max(1, min(90, lead)),
        "updated_at": row.get("updated_at"),
    }

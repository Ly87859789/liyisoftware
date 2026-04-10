"""
特征工程（分块）：将 customer_kb_documents.body 切块写入 customer_kb_chunks。
运行：python scripts/customer_rag/ingest_chunks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.db import get_engine, init_tables  # noqa: E402
from common.utils import chunk_text  # noqa: E402


def main() -> None:
    engine = get_engine()
    init_tables(engine)
    q = text("SELECT id, title, body FROM customer_kb_documents ORDER BY id")
    with engine.connect() as c:
        docs = pd.read_sql(q, c)
    if docs.empty:
        raise SystemExit("customer_kb_documents 为空，请先运行 generate_data.py")
    records = []
    for _, r in docs.iterrows():
        did = int(r["id"])
        chunks = chunk_text(str(r["body"]))
        if not chunks:
            chunks = [str(r["body"])[:400]]
        for i, ch in enumerate(chunks):
            records.append({"doc_id": did, "chunk_index": i, "content": ch})
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM customer_kb_chunks"))
        for rec in records:
            conn.execute(
                text(
                    """
                    INSERT INTO customer_kb_chunks (doc_id, chunk_index, content)
                    VALUES (:doc_id, :chunk_index, :content)
                    """
                ),
                rec,
            )
    print(f"已写入 {len(records)} 条文本块到 customer_kb_chunks。")


if __name__ == "__main__":
    main()

"""从 MySQL 读取知识块，供构建 TF-IDF 索引。"""
from __future__ import annotations

from typing import List, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Engine


def load_chunk_tuples(engine: Engine) -> List[Tuple[str, str]]:
    """返回 (source_id, chunk_text)，source_id = 文档标题#块序号。"""
    q = text(
        """
        SELECT d.title, c.chunk_index, c.content
        FROM customer_kb_chunks c
        JOIN customer_kb_documents d ON d.id = c.doc_id
        ORDER BY d.id, c.chunk_index
        """
    )
    import pandas as pd

    with engine.connect() as conn:
        df = pd.read_sql(q, conn)
    if df.empty:
        return []
    out: List[Tuple[str, str]] = []
    for _, r in df.iterrows():
        sid = f"{r['title']}#c{int(r['chunk_index'])}"
        out.append((sid, str(r["content"])))
    return out

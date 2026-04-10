"""
“训练”脚本：从 customer_kb_chunks 构建 TF-IDF 检索器并保存为 models/customer_rag_tfidf.pkl。
运行：python scripts/customer_rag/build_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import CUSTOMER_RAG_INDEX_FILE  # noqa: E402
from common.customer_rag.data import load_chunk_tuples  # noqa: E402
from common.customer_rag.persist import save_retriever  # noqa: E402
from common.db import get_engine, init_tables  # noqa: E402
from common.retrieval import TfidfRetriever  # noqa: E402


def main() -> None:
    engine = get_engine()
    init_tables(engine)
    pairs = load_chunk_tuples(engine)
    if not pairs:
        raise SystemExit("无知识块，请先执行 generate_data.py 与 ingest_chunks.py")
    retriever = TfidfRetriever(pairs)
    save_retriever(retriever, CUSTOMER_RAG_INDEX_FILE)
    print(f"已保存 TF-IDF 索引: {CUSTOMER_RAG_INDEX_FILE}（块数 {len(pairs)}）")


if __name__ == "__main__":
    main()

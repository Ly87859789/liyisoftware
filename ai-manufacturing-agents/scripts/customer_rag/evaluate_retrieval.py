"""
评估：对若干测试问句检查 Top-1 是否命中预期文档标题关键词（粗粒度召回）。
运行：python scripts/customer_rag/evaluate_retrieval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.config import CUSTOMER_RAG_INDEX_FILE, RAG_TOP_K  # noqa: E402
from common.customer_rag.persist import load_retriever  # noqa: E402

# (query, 预期 Top1 标题须包含的子串)
CASES = [
    ("七天退货怎么算", "退换货"),
    ("发票在哪里下载", "发票"),
    ("保修期从哪天开始算", "保修"),
    ("安装要提前多久预约", "安装"),
]


def main() -> None:
    if not CUSTOMER_RAG_INDEX_FILE.exists():
        raise SystemExit(f"缺少索引文件 {CUSTOMER_RAG_INDEX_FILE}，请先运行 build_index.py")
    r = load_retriever(CUSTOMER_RAG_INDEX_FILE)
    hit = 0
    for q, needle in CASES:
        hits = r.query(q, top_k=RAG_TOP_K)
        top = hits[0].source if hits else ""
        ok = needle in top
        hit += int(ok)
        print(f"Q: {q}\n  Top1: {top[:80]}...  命中预期「{needle}」: {ok}")
    print(f"\nHit@1（标题子串）: {hit}/{len(CASES)}")


if __name__ == "__main__":
    main()

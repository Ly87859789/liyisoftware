"""客服 FAQ 向量检索（实现见 common.chroma_faq）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from common.chroma_faq.matcher import ChromaFaqMatcher
from common.config import CUSTOMER_CHROMA_COLLECTION, CUSTOMER_CHROMA_DIR, CUSTOMER_EMBEDDING_MODEL


class FaqMatcher:
    def __init__(
        self,
        faq_path: Path,
        chroma_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
        force_rebuild: bool = False,
    ):
        self._inner = ChromaFaqMatcher(
            faq_path=Path(faq_path),
            chroma_dir=Path(chroma_dir or CUSTOMER_CHROMA_DIR),
            collection_name=collection_name or CUSTOMER_CHROMA_COLLECTION,
            embedding_model=CUSTOMER_EMBEDDING_MODEL,
            force_rebuild=force_rebuild,
        )

    def match(self, user_question: str, top_k: int = 1):
        return self._inner.match(user_question, top_k=top_k)

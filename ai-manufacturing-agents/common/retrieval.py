"""基于 TF-IDF 的轻量检索，供客服 RAG 与研发文档问答复用。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from common.utils import chunk_text, normalize_text


@dataclass
class RetrievedChunk:
    source: str
    text: str
    score: float


class TfidfRetriever:
    def __init__(self, documents: Sequence[Tuple[str, str]], language: str = "zh"):
        """
        documents: (source_id, full_text) 列表，内部会分块建索引。
        """
        self._sources: List[str] = []
        self._chunks: List[str] = []
        for source_id, full in documents:
            for ch in chunk_text(full):
                self._sources.append(source_id)
                self._chunks.append(ch)
        if not self._chunks:
            self._chunks = ["（知识库暂无内容）"]
            self._sources = ["empty"]
        self._vectorizer = TfidfVectorizer(
            max_features=8192,
            analyzer="char",
            ngram_range=(2, 4),
        )
        self._matrix = self._vectorizer.fit_transform(self._chunks)

    def query(self, question: str, top_k: int = 4) -> List[RetrievedChunk]:
        q = normalize_text(question)
        if not q:
            return []
        qv = self._vectorizer.transform([q])
        sim = cosine_similarity(qv, self._matrix).ravel()
        idx = np.argsort(-sim)[:top_k]
        return [
            RetrievedChunk(source=self._sources[int(i)], text=self._chunks[int(i)], score=float(sim[int(i)]))
            for i in idx
        ]

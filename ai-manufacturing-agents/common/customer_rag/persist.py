"""TF-IDF 检索器序列化。"""
from __future__ import annotations

import pickle
from pathlib import Path

from common.retrieval import TfidfRetriever


def save_retriever(retriever: TfidfRetriever, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(retriever, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_retriever(path: Path) -> TfidfRetriever:
    with open(path, "rb") as f:
        return pickle.load(f)

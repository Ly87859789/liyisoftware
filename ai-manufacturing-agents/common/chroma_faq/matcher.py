"""通用：FAQ 条目（question/answer JSON）+ Chroma 向量检索。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.models.Collection import Collection


def load_faq_items(path: Path) -> List[Dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("知识库文件应为 JSON 数组")
    out = []
    for x in data:
        q = (x.get("question") or "").strip()
        a = (x.get("answer") or "").strip()
        if q and a:
            out.append({"question": q, "answer": a})
    return out


def _faq_signature(items: List[Dict[str, str]], embedding_model: str) -> str:
    raw = json.dumps(items, ensure_ascii=False, sort_keys=True) + "|" + embedding_model
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _signature_path(chroma_dir: Path) -> Path:
    return chroma_dir / ".faq_signature"


def _read_signature(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8").strip()


def _write_signature(path: Path, sig: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sig, encoding="utf-8")


def _make_embedding_function(model_name: str):
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        return SentenceTransformerEmbeddingFunction(model_name=model_name)
    except Exception:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        return DefaultEmbeddingFunction()


def _get_collection(
    chroma_dir: Path,
    collection_name: str,
    items: List[Dict[str, str]],
    force_rebuild: bool,
    embedding_model: str,
) -> Collection:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    sig = _faq_signature(items, embedding_model)
    sig_file = _signature_path(chroma_dir)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    ef = _make_embedding_function(embedding_model)

    need_rebuild = force_rebuild or (_read_signature(sig_file) != sig)

    if need_rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        coll = client.create_collection(name=collection_name, embedding_function=ef)
        ids = [f"faq_{i}" for i in range(len(items))]
        documents = [x["question"] for x in items]
        metadatas = [{"answer": x["answer"]} for x in items]
        if ids:
            coll.add(ids=ids, documents=documents, metadatas=metadatas)
        _write_signature(sig_file, sig)
        return coll

    return client.get_or_create_collection(name=collection_name, embedding_function=ef)


def _distance_to_score(distance: float) -> float:
    if distance is None:
        return 0.0
    d = float(distance)
    return float(max(0.0, min(1.0, 1.0 / (1.0 + d))))


class ChromaFaqMatcher:
    """同一套逻辑：不同业务使用不同 faq 文件、Chroma 目录与 collection 名隔离。"""

    def __init__(
        self,
        faq_path: Path,
        chroma_dir: Path,
        collection_name: str,
        embedding_model: str,
        force_rebuild: bool = False,
    ):
        self._path = Path(faq_path)
        self._items = load_faq_items(self._path)
        if not self._items:
            raise ValueError(f"知识库为空: {faq_path}")
        self._collection = _get_collection(
            Path(chroma_dir),
            collection_name,
            self._items,
            force_rebuild,
            embedding_model,
        )

    def match(self, user_question: str, top_k: int = 1) -> List[Dict[str, Any]]:
        q = (user_question or "").strip()
        if not q:
            return []
        k = max(1, top_k)
        res = self._collection.query(
            query_texts=[q],
            n_results=min(k, len(self._items)),
            include=["documents", "distances", "metadatas"],
        )
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        out: List[Dict[str, Any]] = []
        for rank, (doc, dist, meta) in enumerate(zip(docs, dists, metas)):
            ans = (meta or {}).get("answer", "")
            sc = _distance_to_score(dist)
            out.append(
                {
                    "answer": ans,
                    "matched_question": doc,
                    "score": sc,
                    "distance": float(dist) if dist is not None else None,
                    "rank": rank + 1,
                }
            )
        return out

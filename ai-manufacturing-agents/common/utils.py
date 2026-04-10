"""通用工具：文本分块、简单规范化。"""
from __future__ import annotations

import re
from typing import List

from common.config import DOC_CHUNK_OVERLAP, DOC_CHUNK_SIZE


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    return text


def chunk_text(text: str, size: int = DOC_CHUNK_SIZE, overlap: int = DOC_CHUNK_OVERLAP) -> List[str]:
    """按字符窗口滑动分块，用于检索。"""
    text = normalize_text(text)
    if not text:
        return []
    chunks: List[str] = []
    step = max(1, size - overlap)
    i = 0
    while i < len(text):
        chunk = text[i : i + size]
        if chunk.strip():
            chunks.append(chunk.strip())
        i += step
    return chunks

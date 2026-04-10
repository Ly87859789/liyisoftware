"""加载演示 CSV 与文本文件。"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_text_dir(directory: Path, patterns: Tuple[str, ...] = ("*.txt", "*.md")) -> List[Tuple[str, str]]:
    """返回 (相对路径, 全文) 列表。"""
    out: List[Tuple[str, str]] = []
    if not directory.is_dir():
        return out
    for pat in patterns:
        for p in sorted(directory.glob(pat)):
            if p.is_file():
                rel = str(p.relative_to(directory))
                out.append((rel, load_text_file(p)))
    return out

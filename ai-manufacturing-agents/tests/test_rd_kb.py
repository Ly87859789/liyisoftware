"""研发知识库（Chroma）单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from common.chroma_faq.matcher import ChromaFaqMatcher
from common.config import DEMO_DATA, RD_EMBEDDING_MODEL


def test_chroma_rd_matcher(tmp_path: Path):
    p = tmp_path / "kb.json"
    p.write_text(
        '[{"question":"BOM如何发布","answer":"在PLM中发布"}]',
        encoding="utf-8",
    )
    chroma = tmp_path / "chroma_rd"
    m = ChromaFaqMatcher(
        faq_path=p,
        chroma_dir=chroma,
        collection_name="test_rd",
        embedding_model=RD_EMBEDDING_MODEL,
        force_rebuild=True,
    )
    r = m.match("BOM 发布流程", top_k=1)
    assert len(r) == 1
    assert r[0].get("answer")
    assert r[0].get("score", 0) > 0


def test_rd_agent_ask():
    from agents.rd_agent import RdAgent

    if not (DEMO_DATA / "rd_kb.json").exists():
        pytest.skip("无 demo 研发知识库文件")
    a = RdAgent(force_rebuild=True)
    out = a.ask("试产流程")
    assert out.get("answer")

"""客服 FAQ（Chroma）单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agents.customer_agent.faq_engine import FaqMatcher


def test_faq_matcher_chroma(tmp_path: Path):
    p = tmp_path / "f.json"
    p.write_text(
        '[{"question":"如何退货","answer":"7天内可退"},{"question":"保修多久","answer":"一年"}]',
        encoding="utf-8",
    )
    chroma = tmp_path / "chroma"
    m = FaqMatcher(p, chroma_dir=chroma, force_rebuild=True)
    r = m.match("退货怎么办理", top_k=1)
    assert len(r) == 1
    assert r[0].get("answer")
    assert r[0].get("score", 0) > 0


def test_customer_agent_ask():
    from agents.customer_agent import CustomerAgent
    from common.config import DEMO_DATA

    if not (DEMO_DATA / "customer_faq.json").exists():
        pytest.skip("无 demo FAQ 文件")
    a = CustomerAgent(force_rebuild=True)
    out = a.ask("发票下载")
    assert out.get("answer")

"""生产 Agent run() 对 cost/mean/std 的解析。"""
from __future__ import annotations

from agents.production_agent.service import _triplet_from_text


def test_triplet_named():
    assert _triplet_from_text("cost=12.5 mean=3.2 std=0.8") == (12.5, 3.2, 0.8)


def test_triplet_three_numbers():
    assert _triplet_from_text("帮我看一下 100 50 2.5 是否异常") == (100.0, 50.0, 2.5)


def test_triplet_none_when_no_numbers():
    assert _triplet_from_text("帮我看一下产线 cost、mean、std 是否异常") is None

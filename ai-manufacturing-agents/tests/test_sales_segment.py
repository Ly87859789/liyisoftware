"""销售分群规则测试。"""
from __future__ import annotations

from agents.sales_agent.rules import tier_from_spending


def test_tier_boundaries():
    assert tier_from_spending(1500)[0] == "high"
    assert tier_from_spending(1000.01)[0] == "high"
    assert tier_from_spending(1000)[0] == "medium"
    assert tier_from_spending(300)[0] == "medium"
    assert tier_from_spending(299.99)[0] == "low"
    assert tier_from_spending(0)[0] == "low"

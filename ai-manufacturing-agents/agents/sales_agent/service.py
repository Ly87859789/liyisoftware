"""销售 Agent：按消费金额规则分群 + Ollama 生成运营说明。"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from agents.sales_agent.ollama_segment import explain_segment
from agents.sales_agent.rules import tier_from_spending


class SalesAgent:
    """
    输入用户消费金额（元），输出价值等级：高价值 / 中 / 低，并由 Ollama 生成简短说明。
    规则：>1000 高价值；300～1000（含边界）为中；<300 为低。
    """

    def segment(self, spending: float) -> Dict[str, Any]:
        code, label = tier_from_spending(spending)
        advice = explain_segment(spending, code, label)
        return {
            "spending": float(spending),
            "tier_code": code,
            "tier_label": label,
            "advice": advice,
        }


def run(message: str, spending: Optional[float] = None, **_: Any) -> Dict[str, Any]:
    """
    兼容路由：可从 kwargs 传入 spending，或从 message 中解析数字。
    """
    amt: Optional[float] = None
    if spending is not None:
        try:
            amt = float(spending)
        except (TypeError, ValueError):
            pass
    if amt is None:
        m = re.search(r"[\d.]+", message or "")
        if m:
            try:
                amt = float(m.group())
            except ValueError:
                pass
    if amt is None:
        return {
            "agent": "sales",
            "summary": "请提供用户消费金额（元），或在对话中包含数字。",
            "detail": {"example": "SalesAgent().segment(580) 或 message='消费800'"},
            "query": message,
        }
    out = SalesAgent().segment(amt)
    return {
        "agent": "sales",
        "summary": f"{out['tier_label']}价值客户，消费 {out['spending']:.2f} 元。",
        "answer": out["advice"],
        "detail": {
            "tier_code": out["tier_code"],
            "tier_label": out["tier_label"],
            "spending": out["spending"],
        },
        "query": message,
    }

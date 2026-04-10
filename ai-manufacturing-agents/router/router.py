"""根据用户自然语言或显式指定，路由到对应业务 Agent。"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from agents.customer_agent import run_customer
from agents.production_agent import run_production
from agents.rd_agent import run_rd
from agents.sales_agent import run_sales
from agents.supply_agent import run_supply

# 关键词权重：命中词则该场景 +1 分
KEYWORDS: Dict[str, List[str]] = {
    "production": [
        "异常",
        "产线",
        "设备",
        "传感器",
        "良率",
        "停机",
        "故障",
        "质检",
        "oee",
        "振动",
        "温度",
    ],
    "supply": ["供应链", "预测", "库存", "采购", "需求", "物料", "供应商", "交货", "排产", "mrp"],
    "customer": ["客服", "退换", "保修", "安装", "投诉", "售后", "维修", "发票", "物流查询"],
    "sales": ["销售", "分群", "客户画像", "渠道", "促销", "crm", "大客户", "经销商"],
    "rd": ["研发", "文档", "规格", "专利", "电路", "bom", "试产", "图纸", "技术指标"],
}

AGENT_RUNNERS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "production": run_production,
    "supply": run_supply,
    "customer": run_customer,
    "sales": run_sales,
    "rd": run_rd,
}

# 前端与文档展示顺序：研发 → 生产 → 供应链 → 销售 → 客服
AGENT_ORDER: List[str] = ["rd", "production", "supply", "sales", "customer"]

AGENT_LABELS_ZH: Dict[str, str] = {
    "rd": "研发 Agent",
    "production": "生产 Agent",
    "supply": "供应链 Agent",
    "sales": "销售 Agent",
    "customer": "客服 Agent",
}


def _score_message(text: str) -> Dict[str, int]:
    t = text.lower()
    scores: Dict[str, int] = {k: 0 for k in KEYWORDS}
    for agent, words in KEYWORDS.items():
        for w in words:
            if len(w) <= 2:
                if w in text or w.lower() in t:
                    scores[agent] += 1
            else:
                if w in text or w.lower() in t:
                    scores[agent] += 2
    return scores


def route_agent(message: str, explicit_agent: Optional[str] = None) -> str:
    """
    返回 agent 名称: production | supply | customer | sales | rd
    explicit_agent 若提供且合法，直接采用。
    """
    if explicit_agent:
        key = explicit_agent.strip().lower()
        alias = {
            "prod": "production",
            "manufacturing": "production",
            "supply_chain": "supply",
            "cs": "customer",
            "service": "customer",
            "rag": "customer",
            "sale": "sales",
            "segment": "sales",
            "research": "rd",
            "r&d": "rd",
        }
        key = alias.get(key, key)
        if key in AGENT_RUNNERS:
            return key
    msg = (message or "").strip()
    if not msg:
        return "rd"
    scores = _score_message(msg)
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        # 英文简单规则
        if re.search(r"\b(anomaly|sensor|production line)\b", msg, re.I):
            return "production"
        if re.search(r"\b(forecast|supply|inventory)\b", msg, re.I):
            return "supply"
        if re.search(r"\b(warranty|return|support)\b", msg, re.I):
            return "customer"
        if re.search(r"\b(segment|cluster|sales)\b", msg, re.I):
            return "sales"
        return "rd"
    return best


def invoke(message: str, explicit_agent: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
    name = route_agent(message, explicit_agent)
    runner = AGENT_RUNNERS[name]
    out = runner(message, **kwargs)
    out["routed_agent"] = name
    return out

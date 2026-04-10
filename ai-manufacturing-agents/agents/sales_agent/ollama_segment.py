"""使用本地 Ollama 对分群结果生成简短运营说明。"""
from __future__ import annotations

import httpx

from common.config import OLLAMA_BASE_URL, OLLAMA_MODEL


def explain_segment(
    spending: float,
    tier_code: str,
    tier_label: str,
    timeout: float = 120.0,
) -> str:
    prompt = (
        "你是制造业企业的销售与客户运营助手。"
        f"某客户累计消费金额为 {spending:.2f} 元；按公司规则划分为「{tier_label}」价值客户（代码 {tier_code}）。\n"
        "规则说明：大于1000元为高价值，300元至1000元（含）为中，300元以下为低。\n"
        "请用2~4句中文，说明该等级的大致含义及可采取的维护/跟进建议；不要改写金额数字，不要编造客户姓名。"
    )
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    try:
        r = httpx.post(
            url,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        return text or _fallback(spending, tier_label)
    except Exception:
        return _fallback(spending, tier_label)


def _fallback(spending: float, tier_label: str) -> str:
    return (
        f"消费金额 {spending:.2f} 元，判定为「{tier_label}」价值客户。"
        "（大模型服务暂不可用，以上为规则结果摘要。）"
    )

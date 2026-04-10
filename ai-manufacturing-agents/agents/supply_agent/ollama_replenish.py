"""基于预测结果调用 Ollama 生成补货建议文案。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from common.config import OLLAMA_BASE_URL, OLLAMA_MODEL


def replenish_with_ollama(
    forecast_7d: List[float],
    ma7_baseline: List[float],
    current_stock: Optional[float],
    lead_time_days: int,
    timeout: float = 120.0,
) -> str:
    s = sum(forecast_7d)
    prompt = (
        "你是创维供应链计划员。根据未来7天销量预测与移动平均参考，给出补货建议（中文，分点列出）："
        "建议订货量区间、安全库存提示、是否与移动平均预测对比。\n"
        f"- 未来7天模型预测日销量: {[round(x,2) for x in forecast_7d]}\n"
        f"- 7日移动平均基线(每日): {[round(x,2) for x in ma7_baseline[:7]]}\n"
        f"- 预测7日合计: {s:.2f}\n"
        f"- 当前库存(未知可忽略): {current_stock}\n"
        f"- 采购提前期(天): {lead_time_days}\n"
        "勿寒暄，勿重复罗列全部数字。"
    )
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    try:
        r = httpx.post(
            url,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        return (r.json().get("response") or "").strip() or _fallback(s, lead_time_days)
    except Exception:
        return _fallback(s, lead_time_days)


def _fallback(sum7: float, lead: int) -> str:
    sug = max(sum7 * 1.1, sum7 + 10)
    return (
        f"未来7日预测合计约 {sum7:.1f} 件；建议在提前期 {lead} 天前下达约 {sug:.0f} 件（含约10%缓冲），"
        "并结合安全库存策略复核。"
    )

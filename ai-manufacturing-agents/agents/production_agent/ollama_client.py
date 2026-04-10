"""调用本地 Ollama 生成异常原因说明。"""
from __future__ import annotations

from typing import Any, Dict

import httpx

from common.config import OLLAMA_BASE_URL, OLLAMA_MODEL


def explain_with_ollama(ctx: Dict[str, Any], timeout: float = 180.0) -> str:
    prompt = (
        "你是创维制造产线质量工程师。请根据下列结构化检测结果，用 2~4 句中文说明："
        "是否应视为异常、可能成因（结合 cost/mean/std 与统计偏离）、现场建议。\n"
        f"- cost={ctx.get('cost')}, mean={ctx.get('mean')}, std={ctx.get('std')}\n"
        f"- max(|z|)={ctx.get('z_max')}\n"
        f"- 孤立森林判异={ctx.get('model_anomaly')}\n"
        f"- 综合等级={ctx.get('level_label')}（数值等级 {ctx.get('anomaly_level')}）\n"
        f"- 各分量 z：z_cost={ctx.get('z_cost')}, z_mean={ctx.get('z_mean')}, z_std={ctx.get('z_std')}\n"
        "勿输出无关寒暄，勿重复字段名列表。"
    )
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    try:
        r = httpx.post(
            url,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        text = (data.get("response") or "").strip()
        return text or _fallback(ctx)
    except Exception:
        return _fallback(ctx)


def _fallback(ctx: Dict[str, Any]) -> str:
    return (
        f"统计上 max(|z|) 为 {ctx.get('z_max')}, 孤立森林{'判定为异常点' if ctx.get('model_anomaly') else '未判异'}。"
        f"综合等级为「{ctx.get('level_label')}」。建议结合当班工艺参数与设备点检记录复核。"
    )

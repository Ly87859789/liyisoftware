"""SupplyAgent：库存 / 销量预测 + 补货建议（LightGBM + LangGraph + Ollama）。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from common.config import (
    AGENT_SUPPLY_DB_LOOKBACK,
    AGENT_USE_DB_CONTEXT,
    SUPPLY_STATS_FILE,
    SUPPLY_WINDOW_SIZE,
)

from agents.supply_agent.workflow import run_supply_workflow

_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")


def _split_number_tokens(blob: str) -> List[float]:
    """从逗号/空格/分号分隔的片段中解析数字。"""
    out: List[float] = []
    for part in re.split(r"[,，;\s]+", blob.strip()):
        part = part.strip()
        if not part:
            continue
        m = _NUM.fullmatch(part)
        if m:
            out.append(float(m.group(0)))
    return out


def _parse_sales_history(message: str) -> Optional[List[float]]:
    """
    从对话中解析历史销量序列：
    - sales_history=[1, 2, 3, ...]
    - 方括号 [...] 内仅数字
    - 否则取文本中按出现顺序的所有数字（需达到最小长度）
    """
    text = message or ""
    for pattern in (
        r"sales_history\s*[:=]\s*\[([^\]]+)\]",
        r"历史销量\s*[:：]?\s*\[([^\]]+)\]",
        r"\[([^\]]+)\]",
    ):
        m = re.search(pattern, text, re.I)
        if m:
            nums = _split_number_tokens(m.group(1))
            if nums:
                return nums
    nums = [float(x) for x in _NUM.findall(text)]
    return nums if nums else None


def _parse_stock(message: str) -> Optional[float]:
    text = message or ""
    m = re.search(r"(?:库存|current_stock|stock)\s*[:=]\s*([-+\d.]+)", text, re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def _parse_lead_time_days(message: str) -> Optional[int]:
    text = message or ""
    m = re.search(r"(?:提前期|交货期|lead_time)\s*[:=]?\s*(\d+)", text, re.I)
    if m:
        return max(1, min(90, int(m.group(1))))
    return None


def _min_supply_history_length() -> int:
    """与已训练模型窗口一致，至少为 SUPPLY_WINDOW_SIZE。"""
    try:
        from common.supply_forecast.features import load_stats

        meta = load_stats(SUPPLY_STATS_FILE)
        w = int(meta.get("window", SUPPLY_WINDOW_SIZE))
        return max(SUPPLY_WINDOW_SIZE, w)
    except Exception:
        return max(1, SUPPLY_WINDOW_SIZE)


def _sales_history_from_database() -> Optional[List[float]]:
    """从 supply_sales_raw 拉取最近若干天的销量（时间正序）。"""
    if not AGENT_USE_DB_CONTEXT:
        return None
    try:
        from common.db import fetch_supply_sales_recent, get_engine, init_tables

        engine = get_engine()
        init_tables(engine)
        return fetch_supply_sales_recent(engine, AGENT_SUPPLY_DB_LOOKBACK)
    except Exception:
        return None


class SupplyAgent:
    """
    输入：历史销量列表（长度需 ≥ 训练时滑动窗口，默认 14）。
    输出：未来 7 天预测（LightGBM 递归 + 移动平均基线）、补货建议文案。
    需先完成：MySQL 造数 → 特征工程 → train_model，并存在 models/supply_lgbm.pkl 与 supply_lgbm_stats.json。
    """

    def __init__(self, lead_time_days: int = 7) -> None:
        self.lead_time_days = lead_time_days

    def run(
        self,
        sales_history: List[float],
        current_stock: Optional[float] = None,
        *,
        lead_time_days: Optional[int] = None,
    ) -> Dict[str, Any]:
        lead = int(lead_time_days if lead_time_days is not None else self.lead_time_days)
        return run_supply_workflow(
            sales_history=sales_history,
            current_stock=current_stock,
            lead_time_days=lead,
        )


def run(
    message: str,
    sales_history: Optional[List[float]] = None,
    current_stock: Optional[float] = None,
    lead_time_days: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    路由入口：若消息或参数中能提供足够长的 sales_history，则执行预测；
    否则提示需补充历史销量（与 POST /api/v1/supply/forecast 一致）。
    """
    hist: Optional[List[float]] = None
    if sales_history is not None:
        try:
            hist = [float(x) for x in sales_history]
        except (TypeError, ValueError):
            hist = None
    if hist is None and kwargs.get("sales_history") is not None:
        raw = kwargs.get("sales_history")
        if isinstance(raw, (list, tuple)):
            try:
                hist = [float(x) for x in raw]
            except (TypeError, ValueError):
                hist = None
    if hist is None:
        hist = _parse_sales_history(message)

    min_len = _min_supply_history_length()
    data_source = "message"
    if (hist is None or len(hist) < min_len) and AGENT_USE_DB_CONTEXT:
        db_hist = _sales_history_from_database()
        if db_hist and len(db_hist) >= min_len:
            hist = db_hist
            data_source = "database"

    if hist is None or len(hist) < min_len:
        return {
            "agent": "supply",
            "summary": (
                f"供应链预测需要至少 {min_len} 天的历史销量（与已训练模型窗口一致）。"
                "可手写序列，或先在库表 supply_sales_raw 中造数后，直接用自然语言如「根据历史销量预测未来一周」。"
                f"手写示例：{', '.join(str(120 + i) for i in range(min_len))}；"
                "也可 POST /api/v1/supply/forecast。库存与提前期可读 supply_inventory_snapshot（默认已插入演示库存）。"
            ),
            "detail": {
                "query": message,
                "min_days": min_len,
                "parsed_length": len(hist) if hist is not None else 0,
            },
        }

    stock = current_stock
    if stock is None and kwargs.get("current_stock") is not None:
        try:
            stock = float(kwargs["current_stock"])
        except (TypeError, ValueError):
            stock = None
    if stock is None:
        stock = _parse_stock(message)

    lead = lead_time_days
    if lead is None and kwargs.get("lead_time_days") is not None:
        try:
            lead = int(kwargs["lead_time_days"])
        except (TypeError, ValueError):
            lead = None
    if lead is None:
        lead = _parse_lead_time_days(message)

    if AGENT_USE_DB_CONTEXT:
        try:
            from common.db import fetch_supply_inventory_snapshot, get_engine, init_tables

            engine = get_engine()
            init_tables(engine)
            snap = fetch_supply_inventory_snapshot(engine)
            if stock is None:
                stock = snap.get("stock_qty")
            if lead is None:
                lead = snap.get("lead_time_days")
        except Exception:
            pass

    if lead is None:
        lead = 7

    try:
        agent = SupplyAgent(lead_time_days=lead)
        out = agent.run(sales_history=hist, current_stock=stock, lead_time_days=lead)
    except Exception as e:
        return {
            "agent": "supply",
            "summary": f"预测执行失败: {e}",
            "detail": {
                "error": str(e),
                "sales_history_len": len(hist),
                "data_source": data_source,
            },
        }

    err = out.get("error")
    if err:
        return {
            "agent": "supply",
            "summary": str(err)[:800],
            "detail": out,
        }

    advice = (out.get("replenishment_advice") or "").strip()
    fc = out.get("forecast_7d") or []
    head = (
        f"未来 {len(fc)} 天预测已生成。"
        + (f" 补货建议摘要见下。" if advice else "")
    )
    summary = (advice[:700] + "…") if len(advice) > 700 else (advice or head)
    detail_out = dict(out) if isinstance(out, dict) else {}
    detail_out["data_source"] = data_source
    detail_out["sales_history_length"] = len(hist)
    return {
        "agent": "supply",
        "summary": summary,
        "answer": advice or head,
        "detail": detail_out,
    }

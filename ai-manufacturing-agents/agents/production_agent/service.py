"""生产 Agent：异常检测工作流（MySQL + PyCaret 孤立森林 + Z-score + LangGraph + Ollama）。"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from agents.production_agent.workflow import run_production_anomaly_workflow
from common.config import AGENT_USE_DB_CONTEXT

_FLOAT = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")


def run_anomaly_detection(cost: float, mean: float, std: float) -> Dict[str, Any]:
    """
    输入当前生产统计量 cost / mean / std，返回是否异常、等级与原因说明。
    需完成：MySQL 造数、特征工程、train_model，并启动 Ollama deepseek-r1:14b。
    """
    return run_production_anomaly_workflow(cost=cost, mean=mean, std=std)


def _triplet_from_text(message: str) -> Optional[Tuple[float, float, float]]:
    """从对话中解析三个数：优先 cost/mean/std 命名，否则取连续出现的三个数字。"""
    text = message or ""
    cm = re.search(r"cost\s*[:=]\s*([-+\d.eE]+)", text, re.I)
    mm = re.search(r"mean\s*[:=]\s*([-+\d.eE]+)", text, re.I)
    sm = re.search(r"std\s*[:=]\s*([-+\d.eE]+)", text, re.I)
    if cm and mm and sm:
        return float(cm.group(1)), float(mm.group(1)), float(sm.group(1))
    nums = [float(x) for x in _FLOAT.findall(text)]
    if len(nums) >= 3:
        return nums[0], nums[1], nums[2]
    return None


def _triplet_from_database() -> Optional[Tuple[float, float, float, Any]]:
    """使用 production_raw 最新一条作为当前观测点。"""
    if not AGENT_USE_DB_CONTEXT:
        return None
    try:
        from common.db import fetch_latest_production_point, get_engine, init_tables

        engine = get_engine()
        init_tables(engine)
        row = fetch_latest_production_point(engine)
        if not row:
            return None
        return (row["cost"], row["mean"], row["std"], row.get("ts"))
    except Exception:
        return None


def run(
    message: str,
    cost: Optional[float] = None,
    mean: Optional[float] = None,
    std: Optional[float] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    路由入口：若消息或 kwargs 中能提供 cost、mean、std，则直接跑异常检测；
    否则提示需补充三个数值（与 POST /api/v1/production/anomaly 一致）。
    """
    triplet: Optional[Tuple[float, float, float]] = None
    if cost is not None and mean is not None and std is not None:
        try:
            triplet = (float(cost), float(mean), float(std))
        except (TypeError, ValueError):
            triplet = None
    if triplet is None:
        triplet = _triplet_from_text(message)

    ts_db: Any = None
    data_source = "message"
    if triplet is None and AGENT_USE_DB_CONTEXT:
        db_t = _triplet_from_database()
        if db_t is not None:
            c, m, s, ts_db = db_t[0], db_t[1], db_t[2], db_t[3]
            triplet = (c, m, s)
            data_source = "database"

    if triplet is None:
        return {
            "agent": "production",
            "summary": (
                "生产异常检测需要三个数值 cost、mean、std，或先在库表 production_raw 中有数据。"
                "可手写例如「cost=12.5 mean=3.2 std=0.8」；"
                "若已造数，可直接问「当前产线是否异常」由系统读取最新一条。"
                "也可 POST /api/v1/production/anomaly。"
            ),
            "detail": {
                "hint": "run_anomaly_detection(cost, mean, std)",
                "query": message,
                "example_message": "cost=100 mean=50 std=2.5",
            },
        }

    c, m, s = triplet[0], triplet[1], triplet[2]
    try:
        raw = run_anomaly_detection(c, m, s)
    except Exception as e:
        return {
            "agent": "production",
            "summary": f"检测执行失败: {e}",
            "detail": {"error": str(e), "cost": c, "mean": m, "std": s},
        }

    err = raw.get("error")
    if err:
        return {
            "agent": "production",
            "summary": (raw.get("reason") or str(err))[:800],
            "detail": raw,
        }

    reason = (raw.get("reason") or "").strip()
    label = raw.get("level_label") or ""
    line = (
        f"是否异常: {raw.get('is_anomaly')} | 等级: {label}"
        + (f" | {reason}" if reason else "")
    )
    detail = dict(raw)
    detail["data_source"] = data_source
    if ts_db is not None:
        detail["observation_ts"] = str(ts_db)
    return {
        "agent": "production",
        "summary": line[:600] + ("…" if len(line) > 600 else ""),
        "answer": reason or line,
        "detail": detail,
    }

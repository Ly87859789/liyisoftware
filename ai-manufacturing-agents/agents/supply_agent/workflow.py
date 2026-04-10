"""LangGraph：LightGBM 预测节点 -> 移动平均基线节点 -> Ollama 补货建议节点。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.supply_agent.lgbm_predict import forecast_lightgbm_recursive
from agents.supply_agent.ollama_replenish import replenish_with_ollama
from common.config import SUPPLY_FORECAST_DAYS
from common.supply_forecast.features import moving_average_forecast


class SupplyState(TypedDict, total=False):
    sales_history: List[float]
    current_stock: Optional[float]
    lead_time_days: int
    forecast_7d: List[float]
    ma7_baseline: List[float]
    replenishment: str
    error: str
    detail: Dict[str, Any]


def _node_lightgbm_forecast(state: SupplyState) -> SupplyState:
    try:
        hist = state["sales_history"]
        preds, lgbm_detail = forecast_lightgbm_recursive(hist, days=SUPPLY_FORECAST_DAYS)
        return {
            **state,
            "forecast_7d": preds,
            "detail": {**(state.get("detail") or {}), **lgbm_detail, "stage": "lightgbm"},
        }
    except Exception as e:
        return {**state, "error": str(e)}


def _node_moving_average_baseline(state: SupplyState) -> SupplyState:
    if state.get("error"):
        return state
    try:
        hist = state["sales_history"]
        ma7 = moving_average_forecast(
            [float(x) for x in hist],
            days=SUPPLY_FORECAST_DAYS,
            ma_window=min(7, len(hist)),
        )
        prev = state.get("detail") or {}
        return {
            **state,
            "ma7_baseline": ma7,
            "detail": {
                **prev,
                "ma_window": min(7, len(hist)),
                "stage": "ma_baseline",
            },
        }
    except Exception as e:
        return {**state, "error": (state.get("error") or "") + f"; ma_baseline: {e}"}


def _node_replenish(state: SupplyState) -> SupplyState:
    if state.get("error"):
        return {**state, "replenishment": state["error"]}
    fc = state.get("forecast_7d") or []
    ma = state.get("ma7_baseline") or []
    stock = state.get("current_stock")
    lead = int(state.get("lead_time_days") or 7)
    text = replenish_with_ollama(fc, ma, stock, lead)
    prev = state.get("detail") or {}
    return {
        **state,
        "replenishment": text,
        "detail": {**prev, "stage": "ollama_replenish"},
    }


def build_supply_graph():
    g = StateGraph(SupplyState)
    g.add_node("lightgbm_forecast", _node_lightgbm_forecast)
    g.add_node("ma_baseline", _node_moving_average_baseline)
    g.add_node("replenish", _node_replenish)
    g.set_entry_point("lightgbm_forecast")
    g.add_edge("lightgbm_forecast", "ma_baseline")
    g.add_edge("ma_baseline", "replenish")
    g.add_edge("replenish", END)
    return g.compile()


def run_supply_workflow(
    sales_history: List[float],
    current_stock: Optional[float] = None,
    lead_time_days: int = 7,
) -> Dict[str, Any]:
    graph = build_supply_graph()
    init: SupplyState = {
        "sales_history": [float(x) for x in sales_history],
        "current_stock": current_stock,
        "lead_time_days": lead_time_days,
    }
    out = graph.invoke(init)
    fc = out.get("forecast_7d") or []
    return {
        "forecast_7d": [{"day": i + 1, "sales_pred": fc[i]} for i in range(len(fc))],
        "moving_avg_baseline_7d": out.get("ma7_baseline", []),
        "replenishment_advice": out.get("replenishment", ""),
        "detail": out.get("detail"),
        "error": out.get("error"),
    }

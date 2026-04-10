"""LangGraph 工作流：历史数据 -> 特征 -> 孤立森林 -> Z-score 等级 -> Ollama 解释。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from agents.production_agent.iforest_predict import predict_is_anomaly
from agents.production_agent.ollama_client import explain_with_ollama
from common.config import PRODUCTION_STATS_FILE
from common.db import fetch_production_history, get_engine, init_tables
from common.production_anomaly.features import (
    combined_level,
    compute_latest_features,
    load_stats as load_stats_json,
    pop_training_meta,
)


class ProductionAnomalyState(TypedDict, total=False):
    cost: float
    mean: float
    std: float
    feature_row: Dict[str, float]
    feature_columns: list
    z_cost: float
    z_mean: float
    z_std: float
    z_max: float
    model_anomaly: bool
    anomaly_level: int
    level_label: str
    is_anomaly: bool
    reason: str
    error: str
    detail: Dict[str, Any]


def _prepare_features(state: ProductionAnomalyState) -> ProductionAnomalyState:
    try:
        if not PRODUCTION_STATS_FILE.exists():
            return {**state, "error": f"缺少 {PRODUCTION_STATS_FILE}，请先运行 feature_engineering.py 与 train_model.py。"}
        raw_meta = load_stats_json(PRODUCTION_STATS_FILE)
        stats, window, feat_cols = pop_training_meta(dict(raw_meta))
        engine = get_engine()
        init_tables(engine)
        hist = fetch_production_history(engine, limit=400)
        if hist.empty or len(hist) < 2:
            return {**state, "error": "数据库中历史数据不足，请先运行 generate_data.py / feature_engineering.py。"}
        hist = hist.copy()
        hist["ts"] = pd.to_datetime(hist["ts"])
        # 与 MySQL/SQLite 读出的 naive 时间对齐，避免与当前行 tz-aware 混用导致 sort/compare 报错
        _dtype = hist["ts"].dtype
        if hasattr(_dtype, "tz") and _dtype.tz is not None:
            hist["ts"] = hist["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
        now_naive_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        cur = pd.DataFrame(
            [
                {
                    "id": -1,
                    "ts": now_naive_utc,
                    "cost": state["cost"],
                    "mean": state["mean"],
                    "std": state["std"],
                }
            ]
        )
        merged = pd.concat([hist, cur], ignore_index=True).sort_values("ts").reset_index(drop=True)
        row = compute_latest_features(merged, stats, window, feat_cols)
        z_cost = float(row.get("z_cost", 0.0))
        z_mean = float(row.get("z_mean", 0.0))
        z_std = float(row.get("z_std", 0.0))
        z_max = max(abs(z_cost), abs(z_mean), abs(z_std))
        return {
            **state,
            "feature_row": {k: float(row[k]) for k in feat_cols},
            "feature_columns": feat_cols,
            "z_cost": z_cost,
            "z_mean": z_mean,
            "z_std": z_std,
            "z_max": z_max,
            "detail": {"history_rows": len(merged), "window": window},
        }
    except Exception as e:
        return {**state, "error": f"特征计算失败: {e}"}


def _predict_iforest(state: ProductionAnomalyState) -> ProductionAnomalyState:
    if state.get("error"):
        return state
    try:
        row = pd.Series(state["feature_row"])
        cols = list(state["feature_columns"])
        flag, _ = predict_is_anomaly(row, cols)
        return {**state, "model_anomaly": flag}
    except Exception as e:
        return {**state, "error": f"模型推理失败: {e}"}


def _merge_levels(state: ProductionAnomalyState) -> ProductionAnomalyState:
    if state.get("error"):
        return state
    z_max = float(state.get("z_max", 0.0))
    lev, lab = combined_level(bool(state.get("model_anomaly")), z_max)
    is_anom = lev >= 1 or bool(state.get("model_anomaly"))
    return {
        **state,
        "anomaly_level": lev,
        "level_label": lab,
        "is_anomaly": is_anom,
    }


def _explain(state: ProductionAnomalyState) -> ProductionAnomalyState:
    if state.get("error"):
        return {**state, "reason": state["error"]}
    ctx = {
        "cost": state.get("cost"),
        "mean": state.get("mean"),
        "std": state.get("std"),
        "z_max": state.get("z_max"),
        "z_cost": state.get("z_cost"),
        "z_mean": state.get("z_mean"),
        "z_std": state.get("z_std"),
        "model_anomaly": state.get("model_anomaly"),
        "anomaly_level": state.get("anomaly_level"),
        "level_label": state.get("level_label"),
    }
    return {**state, "reason": explain_with_ollama(ctx)}


def build_production_anomaly_graph():
    g = StateGraph(ProductionAnomalyState)
    g.add_node("prepare_features", _prepare_features)
    g.add_node("predict_iforest", _predict_iforest)
    g.add_node("merge_levels", _merge_levels)
    g.add_node("explain", _explain)
    g.set_entry_point("prepare_features")
    g.add_edge("prepare_features", "predict_iforest")
    g.add_edge("predict_iforest", "merge_levels")
    g.add_edge("merge_levels", "explain")
    g.add_edge("explain", END)
    return g.compile()


def run_production_anomaly_workflow(cost: float, mean: float, std: float) -> Dict[str, Any]:
    graph = build_production_anomaly_graph()
    init: ProductionAnomalyState = {"cost": cost, "mean": mean, "std": std}
    out = graph.invoke(init)
    return {
        "is_anomaly": bool(out.get("is_anomaly")),
        "anomaly_level": int(out.get("anomaly_level", 0)),
        "level_label": out.get("level_label", ""),
        "reason": out.get("reason", ""),
        "model_anomaly": bool(out.get("model_anomaly")),
        "z_max": float(out.get("z_max", 0.0)),
        "z_cost": float(out.get("z_cost", 0.0)),
        "z_mean": float(out.get("z_mean", 0.0)),
        "z_std": float(out.get("z_std", 0.0)),
        "detail": out.get("detail"),
        "error": out.get("error"),
    }

"""Supply 工作流 mock 测试。"""
from __future__ import annotations

import pytest


def test_supply_workflow_mocked(monkeypatch):
    pytest.importorskip("langgraph")
    from agents.supply_agent.workflow import run_supply_workflow

    monkeypatch.setattr(
        "agents.supply_agent.lgbm_predict.forecast_lightgbm_recursive",
        lambda hist, days=7: ([80.0] * days, {"model": "mock_lgbm"}),
    )
    monkeypatch.setattr(
        "agents.supply_agent.ollama_replenish.replenish_with_ollama",
        lambda *a, **k: "建议补货100件",
    )

    out = run_supply_workflow([float(i) for i in range(30)], current_stock=50.0, lead_time_days=5)
    assert out.get("error") is None
    assert len(out["forecast_7d"]) == 7
    assert "补货" in out.get("replenishment_advice", "")

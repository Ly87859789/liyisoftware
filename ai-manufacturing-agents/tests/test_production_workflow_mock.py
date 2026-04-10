"""工作流测试：通过 monkeypatch 避免真实数据库与模型文件。"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import pytest


def test_run_workflow_with_monkeypatch(monkeypatch, tmp_path):
    pytest.importorskip("langgraph")
    from agents.production_agent.workflow import run_production_anomaly_workflow
    from common import config as cfg

    stats = {
        "cost": {"mu": 100.0, "sigma": 2.0},
        "mean": {"mu": 50.0, "sigma": 1.0},
        "std": {"mu": 1.0, "sigma": 0.2},
        "window": 14,
        "feature_columns": [
            "z_cost",
            "z_mean",
            "z_std",
            "z_cost_roll_mean_14",
            "z_cost_roll_std_14",
            "z_mean_roll_mean_14",
            "z_mean_roll_std_14",
            "z_std_roll_mean_14",
            "z_std_roll_std_14",
        ],
    }
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(cfg, "PRODUCTION_STATS_FILE", p)

    hist = pd.DataFrame(
        {
            "id": range(20),
            "ts": pd.date_range(datetime(2025, 1, 1), periods=20, freq="h"),
            "cost": 100.0,
            "mean": 50.0,
            "std": 1.0,
        }
    )

    from unittest.mock import MagicMock

    eng = MagicMock()
    monkeypatch.setattr("common.db.get_engine", lambda *a, **k: eng)
    monkeypatch.setattr("common.db.fetch_production_history", lambda *a, **k: hist)
    monkeypatch.setattr("common.db.init_tables", lambda *a, **k: None)

    monkeypatch.setattr(
        "agents.production_agent.iforest_predict.predict_is_anomaly",
        lambda *a, **k: (False, pd.DataFrame()),
    )
    monkeypatch.setattr(
        "agents.production_agent.ollama_client.explain_with_ollama",
        lambda ctx: "mock 说明",
    )

    out = run_production_anomaly_workflow(100.0, 50.0, 1.0)
    assert out.get("reason") == "mock 说明"
    assert out.get("is_anomaly") is False

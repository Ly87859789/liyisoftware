"""供应链 run() 对 sales_history 的解析。"""
from __future__ import annotations

from common.config import SUPPLY_WINDOW_SIZE

from agents.supply_agent.service import _parse_lead_time_days, _parse_sales_history, _parse_stock


def _sample_hist(n: int) -> str:
    return ",".join(str(100 + i) for i in range(n))


def test_parse_bracket_list():
    s = "[" + _sample_hist(SUPPLY_WINDOW_SIZE) + "]"
    h = _parse_sales_history("预测 " + s)
    assert h is not None and len(h) == SUPPLY_WINDOW_SIZE


def test_parse_sales_history_keyword():
    inner = _sample_hist(SUPPLY_WINDOW_SIZE)
    h = _parse_sales_history(f"sales_history=[{inner}]")
    assert h is not None and len(h) == SUPPLY_WINDOW_SIZE


def test_parse_plain_numbers():
    h = _parse_sales_history(_sample_hist(SUPPLY_WINDOW_SIZE) + " 根据历史销量预测")
    assert h is not None and len(h) == SUPPLY_WINDOW_SIZE


def test_parse_too_short():
    h = _parse_sales_history("1,2,3")
    assert h is not None and len(h) == 3


def test_stock_and_lead():
    assert _parse_stock("库存=500 预测") == 500.0
    assert _parse_lead_time_days("提前期=14") == 14

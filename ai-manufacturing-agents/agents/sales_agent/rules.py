"""消费金额 → 用户价值等级（规则分群）。"""

from __future__ import annotations

from typing import Tuple

# 单位：元（与业务约定一致）
HIGH_ABOVE = 1000.0  # >1000 高价值
MEDIUM_MIN = 300.0  # >=300 且 <=1000 为中


def tier_from_spending(amount: float) -> Tuple[str, str]:
    """
    返回 (等级代码, 等级中文)。
    - >1000：高价值
    - 300～1000：中
    - <300：低
    """
    try:
        x = float(amount)
    except (TypeError, ValueError):
        x = 0.0
    if x < 0:
        x = 0.0
    if x > HIGH_ABOVE:
        return "high", "高价值"
    if x >= MEDIUM_MIN:
        return "medium", "中"
    return "low", "低"

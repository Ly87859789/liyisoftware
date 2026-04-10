"""HTTP 接口：统一对话入口与各 Agent 直连调试。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agents.production_agent.service import run_anomaly_detection
from agents.customer_agent import CustomerAgent
from agents.rd_agent import RdAgent
from agents.sales_agent import SalesAgent
from agents.supply_agent import SupplyAgent
from router.router import (
    AGENT_LABELS_ZH,
    AGENT_ORDER,
    AGENT_RUNNERS,
    KEYWORDS,
    invoke,
    route_agent,
)

_STATIC_DIR = _ROOT / "static"

app = FastAPI(
    title="创维制造场景 AI Agents",
    description="研发知识库 RAG、生产异常检测、供应链预测、客服 RAG、销售分群",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatBody(BaseModel):
    message: str = Field(..., min_length=1, description="用户输入或业务问题")
    agent: Optional[str] = Field(
        None,
        description="可选：强制指定 rd / production / supply / sales / customer；留空则自动路由",
    )


class ChatResponse(BaseModel):
    routed_agent: str
    summary: str
    answer: Optional[str] = None
    detail: Dict[str, Any] = Field(default_factory=dict)
    agent: str


class ProductionAnomalyBody(BaseModel):
    cost: float = Field(..., description="生产成本或单耗类指标")
    mean: float = Field(..., description="过程均值类指标")
    std: float = Field(..., description="过程波动（标准差）类指标")


class SupplyForecastBody(BaseModel):
    sales_history: List[float] = Field(..., min_length=1, description="历史日销量，长度需≥训练窗口(默认14)")
    current_stock: Optional[float] = Field(None, description="当前库存（可选）")
    lead_time_days: int = Field(7, ge=1, le=90, description="采购提前期（天）")


class CustomerFaqBody(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")


class RdFaqBody(BaseModel):
    question: str = Field(..., min_length=1, description="研发相关问题")


class SalesSegmentBody(BaseModel):
    spending: float = Field(..., description="用户消费金额（元）")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/agents")
def list_agents() -> Dict[str, Any]:
    desc = {
        "production": "生产异常检测（PyCaret 孤立森林 + Z-score + LangGraph + Ollama）",
        "supply": "供应链销量预测（PyCaret LightGBM + 滑动窗口 + 补货建议）",
        "customer": "客服 FAQ（Chroma + 句向量）",
        "sales": "销售分群（消费金额规则 + Ollama）",
        "rd": "研发知识库（Chroma + 句向量，与客服同模式）",
    }
    return {
        "agents": list(AGENT_RUNNERS.keys()),
        "order": AGENT_ORDER,
        "labels_zh": AGENT_LABELS_ZH,
        "description": desc,
    }


@app.get("/api/v1/router/info")
def router_info() -> Dict[str, Any]:
    """Router 元数据：顺序、中文名、关键词（供前端展示）。"""
    return {
        "order": AGENT_ORDER,
        "labels_zh": AGENT_LABELS_ZH,
        "keywords": KEYWORDS,
    }


@app.post("/api/v1/production/anomaly")
def production_anomaly(body: ProductionAnomalyBody) -> Dict[str, Any]:
    """生产异常检测：输入 cost / mean / std，返回是否异常、等级与原因。"""
    return run_anomaly_detection(cost=body.cost, mean=body.mean, std=body.std)


@app.post("/api/v1/supply/forecast")
def supply_forecast(body: SupplyForecastBody) -> Dict[str, Any]:
    """供应链：历史销量 → 未来7天预测 + 补货建议。"""
    agent = SupplyAgent(lead_time_days=body.lead_time_days)
    return agent.run(
        sales_history=body.sales_history,
        current_stock=body.current_stock,
        lead_time_days=body.lead_time_days,
    )


@app.post("/api/v1/customer/faq")
def customer_faq(body: CustomerFaqBody) -> Dict[str, Any]:
    """客服：根据问题返回最相似 FAQ 答案。"""
    agent = CustomerAgent()
    return agent.ask(body.question)


@app.post("/api/v1/rd/faq")
def rd_faq(body: RdFaqBody) -> Dict[str, Any]:
    """研发：根据问题返回最相似知识库答案（Chroma 向量检索）。"""
    agent = RdAgent()
    return agent.ask(body.question)


@app.post("/api/v1/sales/segment")
def sales_segment(body: SalesSegmentBody) -> Dict[str, Any]:
    """销售：按消费金额划分高/中/低价值并生成 Ollama 说明。"""
    return SalesAgent().segment(body.spending)


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(body: ChatBody) -> ChatResponse:
    raw = invoke(body.message, explicit_agent=body.agent)
    return ChatResponse(
        routed_agent=raw.get("routed_agent", raw.get("agent", "")),
        agent=raw.get("agent", ""),
        summary=raw.get("summary", ""),
        answer=raw.get("answer"),
        detail=raw.get("detail", {}),
    )


@app.get("/api/v1/route/preview")
def preview_route(message: str = Query(..., min_length=1)) -> Dict[str, str]:
    return {"message": message, "routed_agent": route_agent(message)}


@app.post("/api/v1/agent/{name}")
def call_agent(name: str, body: ChatBody) -> Dict[str, Any]:
    key = name.strip().lower()
    if key not in AGENT_RUNNERS:
        raise HTTPException(404, f"未知 agent: {name}")
    runner = AGENT_RUNNERS[key]
    return runner(body.message)


@app.get("/")
def spa_index() -> FileResponse:
    """单页控制台：架构图 + 统一对话入口。"""
    index = _STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(
            404,
            "未找到 static/index.html，请将前端页面置于项目 static 目录。",
        )
    return FileResponse(index)


def main() -> None:
    """从项目根目录执行：python -m api.app 或 python api/app.py。"""
    import uvicorn

    # 优先通过根目录 main.py 加载，避免仅解析 "api.app" 时的路径/包名问题
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()

"""客服 Agent：FAQ + Chroma 向量库检索，返回最相似答案。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from common.config import CUSTOMER_CHROMA_DIR, DEMO_DATA

from agents.customer_agent.faq_engine import FaqMatcher

DEFAULT_FAQ_PATH = DEMO_DATA / "customer_faq.json"
DEFAULT_SCORE_THRESHOLD = float(os.environ.get("CUSTOMER_SCORE_THRESHOLD", "0.32"))


class CustomerAgent:
    """
    输入用户问题，用 Chroma 持久化向量库检索与 FAQ「问题」最相近的条目并返回答案。
    嵌入默认使用 sentence-transformers 多语言模型（见环境变量 CUSTOMER_EMBEDDING_MODEL）。
    FAQ 内容变更后会自动按签名重建集合。
    """

    def __init__(
        self,
        faq_path: Optional[Path] = None,
        chroma_dir: Optional[Path] = None,
        score_threshold: Optional[float] = None,
        force_rebuild: bool = False,
    ):
        self.faq_path = Path(faq_path or DEFAULT_FAQ_PATH)
        if not self.faq_path.is_file():
            raise FileNotFoundError(f"FAQ 文件不存在: {self.faq_path}")
        self._matcher = FaqMatcher(
            self.faq_path,
            chroma_dir=chroma_dir or CUSTOMER_CHROMA_DIR,
            force_rebuild=force_rebuild,
        )
        self.score_threshold = (
            float(score_threshold) if score_threshold is not None else DEFAULT_SCORE_THRESHOLD
        )

    def ask(self, question: str, top_k: int = 1) -> Dict[str, Any]:
        hits = self._matcher.match(question.strip(), top_k=max(1, top_k))
        if not hits:
            return {
                "answer": "",
                "matched_question": None,
                "score": 0.0,
                "message": "未识别问题，请尝试更完整的描述。",
            }
        best = hits[0]
        if best["score"] < self.score_threshold:
            return {
                "answer": best["answer"],
                "matched_question": best["matched_question"],
                "score": best["score"],
                "message": "相似度较低，答案仅供参考，建议联系人工客服。",
                "candidates": hits,
            }
        out: Dict[str, Any] = {
            "answer": best["answer"],
            "matched_question": best["matched_question"],
            "score": best["score"],
        }
        if top_k > 1:
            out["candidates"] = hits
        return out


def run(message: str, **_: Any) -> Dict[str, Any]:
    """供路由调用：单轮问答。"""
    agent = CustomerAgent()
    r = agent.ask(message)
    ans = r.get("answer", "")
    return {
        "agent": "customer",
        "summary": (ans[:200] + "…") if len(ans) > 200 else ans,
        "answer": ans,
        "detail": {
            "matched_question": r.get("matched_question"),
            "score": r.get("score"),
            "message": r.get("message"),
        },
        "query": message,
    }

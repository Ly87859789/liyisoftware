"""研发 Agent：研发知识库 FAQ + Chroma 向量检索（与客服 Agent 同模式）。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from common.chroma_faq.matcher import ChromaFaqMatcher
from common.config import (
    DEMO_DATA,
    RD_CHROMA_COLLECTION,
    RD_CHROMA_DIR,
    RD_EMBEDDING_MODEL,
)

DEFAULT_KB_PATH = DEMO_DATA / "rd_kb.json"
DEFAULT_SCORE_THRESHOLD = float(os.environ.get("RD_SCORE_THRESHOLD", "0.32"))


class RdAgent:
    """
    输入用户问题，用 Chroma 持久化向量库检索与知识库「问题」最相近的条目并返回答案。
    嵌入默认使用 sentence-transformers 多语言模型（见环境变量 RD_EMBEDDING_MODEL）。
    """

    def __init__(
        self,
        kb_path: Optional[Path] = None,
        chroma_dir: Optional[Path] = None,
        score_threshold: Optional[float] = None,
        force_rebuild: bool = False,
    ):
        self.kb_path = Path(kb_path or DEFAULT_KB_PATH)
        if not self.kb_path.is_file():
            raise FileNotFoundError(f"研发知识库文件不存在: {self.kb_path}")
        self._matcher = ChromaFaqMatcher(
            faq_path=self.kb_path,
            chroma_dir=Path(chroma_dir or RD_CHROMA_DIR),
            collection_name=RD_CHROMA_COLLECTION,
            embedding_model=RD_EMBEDDING_MODEL,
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
                "message": "未识别问题，请尝试更完整的描述或联系研发接口人。",
            }
        best = hits[0]
        if best["score"] < self.score_threshold:
            return {
                "answer": best["answer"],
                "matched_question": best["matched_question"],
                "score": best["score"],
                "message": "相似度较低，答案仅供参考，建议查阅正式文档或人工确认。",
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
    agent = RdAgent()
    r = agent.ask(message)
    ans = r.get("answer", "")
    return {
        "agent": "rd",
        "summary": (ans[:200] + "…") if len(ans) > 200 else ans,
        "answer": ans,
        "detail": {
            "matched_question": r.get("matched_question"),
            "score": r.get("score"),
            "message": r.get("message"),
        },
        "query": message,
    }

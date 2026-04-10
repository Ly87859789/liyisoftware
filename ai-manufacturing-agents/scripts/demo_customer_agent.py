"""
可运行 Demo：命令行体验 FAQ 客服 Agent（Chroma 向量库 + 句向量）。

首次运行会下载嵌入模型（默认 paraphrase-multilingual-MiniLM-L12-v2），
向量数据目录见环境变量 CUSTOMER_CHROMA_DIR（默认 demo_data/chroma_customer_faq）。

用法（项目根目录）：
  python scripts/demo_customer_agent.py
  python scripts/demo_customer_agent.py "电子发票怎么拿"
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.customer_agent import CustomerAgent  # noqa: E402


def main() -> None:
    q = " ".join(sys.argv[1:]).strip() or "我想退货，有什么条件"
    agent = CustomerAgent()
    r = agent.ask(q)
    print("问题:", q)
    print("匹配 FAQ:", r.get("matched_question"))
    print("相似度:", round(float(r.get("score", 0)), 4))
    if r.get("message"):
        print("提示:", r["message"])
    print("回答:\n", r.get("answer", ""))


if __name__ == "__main__":
    main()

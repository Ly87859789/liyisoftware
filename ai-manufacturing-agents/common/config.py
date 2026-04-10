"""项目路径与可调参数。"""
import os
from pathlib import Path

# 包所在目录的上一级 = 项目根
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DATA = PROJECT_ROOT / "demo_data"
RD_DOCS = DEMO_DATA / "rd_docs"
CUSTOMER_KB = DEMO_DATA / "customer_kb"

MODELS_DIR = PROJECT_ROOT / "models"
PRODUCTION_MODEL_NAME = "production_iforest"
PRODUCTION_STATS_FILE = MODELS_DIR / "production_iforest_stats.json"

# 供应链销量预测（LightGBM + 滑动窗口）
SUPPLY_MODEL_NAME = "supply_lgbm"
SUPPLY_STATS_FILE = MODELS_DIR / "supply_lgbm_stats.json"
SUPPLY_WINDOW_SIZE = int(os.environ.get("SUPPLY_WINDOW_SIZE", "14"))
SUPPLY_ROLL = int(os.environ.get("SUPPLY_ROLL", "7"))
SUPPLY_FORECAST_DAYS = int(os.environ.get("SUPPLY_FORECAST_DAYS", "7"))
SUPPLY_TRAIN_RATIO = float(os.environ.get("SUPPLY_TRAIN_RATIO", "0.70"))
SUPPLY_VAL_RATIO = float(os.environ.get("SUPPLY_VAL_RATIO", "0.15"))

# Agent 自然语言入口：是否从库表拉取「当前」销量 / 最新生产点（默认开启）
AGENT_USE_DB_CONTEXT = os.environ.get("AGENT_USE_DB_CONTEXT", "1").lower() not in (
    "0",
    "false",
    "no",
)
# 从 supply_sales_raw 拉取用于预测的历史天数上限（按时间倒序取再正序排列）
AGENT_SUPPLY_DB_LOOKBACK = int(os.environ.get("AGENT_SUPPLY_DB_LOOKBACK", "180"))

# 客服 FAQ：Chroma 持久化目录（向量 + 嵌入模型由环境变量 CUSTOMER_EMBEDDING_MODEL 指定）
CUSTOMER_CHROMA_DIR = Path(
    os.environ.get("CUSTOMER_CHROMA_DIR", str(DEMO_DATA / "chroma_customer_faq"))
)
CUSTOMER_CHROMA_COLLECTION = os.environ.get("CUSTOMER_CHROMA_COLLECTION", "customer_faq")
CUSTOMER_EMBEDDING_MODEL = os.environ.get(
    "CUSTOMER_EMBEDDING_MODEL",
    "paraphrase-multilingual-MiniLM-L12-v2",
)

# 研发知识库（Chroma + FAQ 格式 JSON，与客服 Agent 同模式）
RD_CHROMA_DIR = Path(os.environ.get("RD_CHROMA_DIR", str(DEMO_DATA / "chroma_rd_kb")))
RD_CHROMA_COLLECTION = os.environ.get("RD_CHROMA_COLLECTION", "rd_kb")
RD_EMBEDDING_MODEL = os.environ.get("RD_EMBEDDING_MODEL", CUSTOMER_EMBEDDING_MODEL)

# 检索与模型
RAG_TOP_K = 4
DOC_CHUNK_SIZE = 400
DOC_CHUNK_OVERLAP = 80

# 生产异常（旧演示参数，新流水线见 production_anomaly）
ANOMALY_CONTAMINATION = 0.08

# 销售分群
SALES_N_CLUSTERS = 3

# MySQL（可通过环境变量覆盖）
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "oracle")
MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "smart_manufact_demo")

MYSQL_URL = os.environ.get(
    "MYSQL_URL",
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}",
)

# Ollama 本地大模型
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "deepseek-r1:14b")

# 生产异常检测：滑动窗口与时间划分比例
PROD_WINDOW_SIZE = int(os.environ.get("PROD_WINDOW_SIZE", "14"))
PROD_TRAIN_RATIO = float(os.environ.get("PROD_TRAIN_RATIO", "0.70"))
PROD_VAL_RATIO = float(os.environ.get("PROD_VAL_RATIO", "0.15"))
# Z-score 等级阈值（基于 max(|z|)）
Z_LEVEL_MILD = 2.0
Z_LEVEL_MODERATE = 3.0
Z_LEVEL_SEVERE = 4.0

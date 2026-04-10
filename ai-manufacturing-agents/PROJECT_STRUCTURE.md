# 创维制造场景 AI Agents — 代码结构与机器学习说明

本文档总结仓库目录职责、各业务 Agent 功能，以及**生产异常**与**供应链销量预测**两条 ML 线的原始数据、特征、标签与工作流节点设计。非表格学习模块（客服/研发 Chroma RAG、销售规则分群）仅作简要说明。

---

## 1. 仓库目录结构（功能概览）

| 路径 | 作用 |
|------|------|
| `main.py` | ASGI 入口：修正 `sys.path`、可选 TF 日志环境变量后加载 `api.app:app` |
| `api/app.py` | FastAPI：健康检查、`/api/v1/chat` 统一对话、各 Agent 直连接口、`/` 静态前端 |
| `router/router.py` | **Agent Router**：关键词打分 + 别名映射，路由到 `rd / production / supply / sales / customer` |
| `agents/production_agent/` | 生产异常：LangGraph 工作流 + PyCaret 孤立森林 + Ollama 解释 |
| `agents/supply_agent/` | 供应链：LangGraph + LightGBM 递归预测 + 移动平均基线 + Ollama 补货文案 |
| `agents/customer_agent/` | 客服：Chroma + 句向量 FAQ（`demo_data/customer_faq.json`） |
| `agents/rd_agent/` | 研发：Chroma + 句向量知识库（`demo_data/rd_kb.json`） |
| `agents/sales_agent/` | 销售：消费金额规则分群 + Ollama 话术（非表格 ML） |
| `common/` | 配置 `config.py`、数据库 `db.py`、生产特征 `production_anomaly/`、供应链特征 `supply_forecast/`、Chroma FAQ `chroma_faq/` 等 |
| `common/db.py` | MySQL/SQLite 建表、`production_raw`、`supply_sales_raw`、`supply_inventory_snapshot` 等 |
| `demo_data/` | FAQ JSON、Chroma 持久化目录等 |
| `models/` | 训练产物：`production_iforest.pkl`、`supply_lgbm.pkl`、`*_stats.json` |
| `scripts/production_anomaly/` | 造数、特征工程、训练、评估（生产） |
| `scripts/supply_forecast/` | 造数、特征工程、训练、评估（供应链） |
| `scripts/agent_runtime/` | 运行时辅助（如更新 `supply_inventory_snapshot`） |
| `static/index.html` | 单页控制台：架构图 + `POST /api/v1/chat` |
| `tests/` | 单元测试与 workflow mock |

---

## 2. Agent Router（简单路由）

- **入口**：`router/router.py` 中 `route_agent(message, explicit_agent)` → 返回 Agent 名；`invoke()` 调用对应 `run_*`。
- **机制**：各场景 **KEYWORDS** 命中加权；无命中时用少量英文规则；可显式指定 Agent（含别名如 `prod`→`production`）。
- **顺序常量**：`AGENT_ORDER` 供前端展示：研发 → 生产 → 供应链 → 销售 → 客服。

---

## 3. 生产异常检测（Production）— ML 数据与标签

### 3.1 原始数据（库表）

| 表名 | 含义 |
|------|------|
| `production_raw` | 时间序列：`ts`，`cost`，`mean_metric`，`std_metric`，`is_anomaly_injected`（造数时注入异常，用于评估而非训练监督标签） |

脚本：`scripts/production_anomaly/generate_data.py` 写入 `production_raw`。

### 3.2 特征（特征工程）

- **模块**：`common/production_anomaly/features.py`，流水线脚本：`scripts/production_anomaly/feature_engineering.py`。
- **步骤概要**：
  1. 在 **train 段**上估计 `cost / mean / std` 各维的 Z-score 参数（`mu`、`sigma`）。
  2. 全序列计算 `z_cost`、`z_mean`、`z_std`，再做 **滑动窗口**（`PROD_WINDOW_SIZE`）上的 rolling mean/std，得到模型输入列（见 `feature_columns_for_model`）。
  3. 结果写入 `production_features`（`feature_json` 存特征向量；保留 `z_*` 与 `split_tag`）。

持久化统计：`models/production_iforest_stats.json`（含 `window`、`feature_columns` 及各列 Z-score 统计）。

### 3.3 模型与“标签”含义

- **算法**：**PyCaret Anomaly — Isolation Forest**（`scripts/production_anomaly/train_model.py`）。
- **训练数据**：仅使用 `split_tag == "train"` 的 **特征矩阵**（无监督异常检测，**无单独 target 列**）。
- **`is_anomaly_injected`**：来自造数脚本，用于 **evaluate** 对比模型输出与注入异常，**不**作为 iforest 的拟合标签。
- **在线推理**：`compute_latest_features` 将 **历史 `production_raw` + 当前点 (cost, mean, std)** 拼成序列，取最后一行特征 → 孤立森林 `predict` 得 `model_anomaly`；再与 Z 分等级 `combined_level` 融合。

### 3.4 LangGraph 工作流（节点与边）

实现文件：`agents/production_agent/workflow.py`。

```
prepare_features → predict_iforest → merge_levels → explain → END
```

| 节点 | 作用 |
|------|------|
| `prepare_features` | 读 `production_iforest_stats.json`，拉取 `production_raw` 历史，拼接当前观测，计算最后一行特征与 `z_max` |
| `predict_iforest` | 用 `models/production_iforest.pkl` 对特征向量做异常判定 |
| `merge_levels` | `combined_level(model_anomaly, z_max)` → `anomaly_level`、`level_label`、`is_anomaly` |
| `explain` | `ollama_client.explain_with_ollama` 生成自然语言原因 |

对外 API：`POST /api/v1/production/anomaly`；自然语言入口：`agents/production_agent/service.py` 的 `run()`（可解析数字或使用 **库表最新一条**）。

---

## 4. 供应链销量预测（Supply）— ML 数据与标签

### 4.1 原始数据（库表）

| 表名 | 含义 |
|------|------|
| `supply_sales_raw` | 按日：`ts`（DATE），`sales_qty` |
| `supply_inventory_snapshot` | 单行快照：`stock_qty`、`lead_time_days`（Agent 自然语言补货建议用） |

脚本：`scripts/supply_forecast/generate_data.py` 写入 `supply_sales_raw`。

### 4.2 特征与标签（监督学习）

- **模块**：`common/supply_forecast/features.py` 中 `build_supervised_frame`。
- **样本构造**（每个时间点 `t`）：
  - **特征**：过去 `window` 天销量构成的 **lag_1 … lag_window**，以及尾部 `roll` 天内的 `roll_mean_roll`、`roll_std_roll`（默认 `SUPPLY_WINDOW_SIZE`、`SUPPLY_ROLL` 见 `config.py`）。
  - **标签 `y`**：**次日销量** `sales[t+1]`（文档原句：用 `[t-window+1, t]` 构造特征，预测 `y = sales[t+1]`）。

写入表：`supply_features`（`feature_json`、`y`、`split_tag`）。  
元数据：`models/supply_lgbm_stats.json`（`window`、`roll`、`feature_columns`）。

### 4.3 模型

- **算法**：**PyCaret Regression — LightGBM**（`scripts/supply_forecast/train_model.py`），`target="y"`。
- **推理**：`agents/supply_agent/lgbm_predict.py` 中 **递归多步**：每一步预测次日、将预测值 append 到历史中再预测，共 `SUPPLY_FORECAST_DAYS` 天。

### 4.4 LangGraph 工作流（节点与边）

实现文件：`agents/supply_agent/workflow.py`。

```
lightgbm_forecast → ma_baseline → replenish → END
```

| 节点 | 作用 |
|------|------|
| `lightgbm_forecast` | LightGBM 递归得到 `forecast_7d` |
| `ma_baseline` | `moving_average_forecast` 生成移动平均基线（对比用） |
| `replenish` | `ollama_replenish` 结合预测、基线、库存、提前期生成补货建议文案 |

对外 API：`POST /api/v1/supply/forecast`；自然语言入口：`agents/supply_agent/service.py` 的 `run()`（可解析序列或从 **`supply_sales_raw` 拉历史** + 库存表）。

---

## 5. 其他模块（非表格 ML 简述）

| 模块 | 数据 | 说明 |
|------|------|------|
| **客服 / 研发** | `demo_data/*.json`（question/answer）、Chroma 持久化目录 | 句向量检索 FAQ，无传统特征/标签文件 |
| **销售** | 无库表强依赖 | `tier_from_spending` 规则 + Ollama 解释 |
| **customer_rag（脚本）** | MySQL `customer_kb_documents` / `chunks` | TF-IDF 索引等，与主路由 Chroma FAQ 为不同路径 |

---

## 6. 配置与环境（与数据/模型相关）

- **数据库**：`common/config.py` 中 `MYSQL_*`；可用 `SMART_MANUFACT_USE_SQLITE=1` 走 SQLite。
- **Agent 读库**：`AGENT_USE_DB_CONTEXT`、`AGENT_SUPPLY_DB_LOOKBACK` 控制生产/供应链自然语言是否回落到库表。
- **模型文件**：默认位于 `models/`，名称见 `PRODUCTION_MODEL_NAME`、`SUPPLY_MODEL_NAME`。

---

## 7. 推荐阅读顺序（新人上手）

1. `common/config.py` → `common/db.py`（表结构）  
2. `scripts/*/generate_data.py` → `scripts/*/feature_engineering.py` → `scripts/*/train_model.py`  
3. `agents/production_agent/workflow.py` 与 `agents/supply_agent/workflow.py`  
4. `api/app.py` + `router/router.py` + `static/index.html`

---

*文档随代码演进可继续补充各脚本的命令行用法与依赖版本。*

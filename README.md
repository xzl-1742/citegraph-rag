# CiteGraph-RAG

面向技术文档库的 **Agentic Hybrid RAG 与自动化消融评测引擎**（基于 FastAPI + LangGraph + PostgreSQL `pgvector` + Redis + DeepSeek / BGE）。

项目针对研发技术文档问答中 **“代码块被切碎、精确 API 符号召回差、模型脱离文档瞎编、缺乏量化评测”** 四大核心痛点，构建了从结构感知入库、混合检索精排、CRAG 防幻觉状态机到 60 题自动化消融评测的完整工程闭环。

---

## 一、系统架构

```mermaid
flowchart TB
    subgraph Chain1["链路 1：结构感知切分与增量入库 (ingestion/)"]
        MD["90 篇 FastAPI 官方中文 Markdown\n(自动内联 docs_src 源码宏)"] --> AST["标题树解析 + 代码块零截断保护"]
        AST --> PC["Small-to-Big 父子块\nParent ≤1200 tok / Child ≤300 tok"]
        PC --> HASH["SHA-256 指纹比对\n(0 冗余跳过 / 事务更新 / 软删除)"]
        HASH --> PG[("PostgreSQL 16 + pgvector\n874 父块 / 1,173 子块 HNSW 索引")]
        HASH --> BM25[("中英代码混合分词 BM25 索引")]
    end

    subgraph Chain2["链路 2：混合检索与两级缓存 (retrieval/)"]
        Q["用户提问"] --> RC{"Redis 两级缓存\nret:mode:* / emb:*"}
        RC -- "未命中" --> PAR["asyncio.gather 并行召回"]
        PAR --> D["Dense 向量 Top-20\n(pgvector cosine)"]
        PAR --> S["Sparse 关键词 Top-20\n(jieba + 代码标识符保留)"]
        D & S --> RRF["RRF 倒数排名融合 (k=60) → Top-20"]
        RRF --> RR["Cross-Encoder Rerank\n(bge-reranker-v2-m3 · 失败降级 RRF)"]
        RR --> DEDUP["父块回查 + parent_id 去重 + Token 预算"]
    end

    subgraph Chain3["链路 3：LangGraph CRAG 状态机 (agent/)"]
        DEDUP --> GRADE{"grade_documents\n双层置信度门控"}
        GRADE -- "高置信 ≥0.70 或灰区判定通过" --> GEN["generate_with_citations\nSSE 流式生成 + 后置引用校验"]
        GRADE -- "低置信 & retry < 1" --> RW["rewrite_query\n快模型换词改写"]
        RW --> PAR
        GRADE -- "仍无有效证据" --> REF["refuse_answer\n明确拒答 · 零幻觉"]
    end
```

---

## 二、60 题消融实验核心数据（真实可复现）

基于 60 道分层黄金测试集（精确 API 15 题 + 概念机制 15 题 + 口语模糊 15 题 + 库外超纲拒答 15 题），关闭结果缓存测得三组对照指标（详见 [BENCHMARK.md](BENCHMARK.md)）：

| 实验组 | Recall@5 | MRR@5 | Faithfulness | Citation Acc | 库外拒答率 | 误拒答率 | P50 延迟 | 平均 Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline**（纯向量） | 93.3% | 0.878 | 95.8% | 100.0% | 100.0% | 4.4% | 3152ms | 2299 |
| **V1_Hybrid_Rerank** | **95.6%** | **0.896** | **96.3%** | 100.0% | 100.0% | 4.4% | 4543ms | 2344 |
| **V2_Agentic_CRAG** | **100.0%** | **0.915** | **96.5%** | 100.0% | 100.0% | **0.0%** | 5222ms | **1907** |

- **口语/模糊题提升最显著**：`Recall@5` 从 `80.0% → 86.7% → 100.0%`，`MRR@5` 从 `0.750 → 0.811`；精确 API 题 `MRR@5` 达到 `1.000`。
- **误拒答率归零且省 Token**：CRAG 改写重搜将库内误拒答率从 `4.4% → 0.0%`；同时高/低置信度双层门控短路使平均 Token 消耗下降 **18.6%**（`2344 → 1907`）。
- **两级 Redis 缓存实测**：Query 向量复用使 `hybrid` 冷查降至 `56.35ms`，结果缓存命中时检索降至 **`0.61ms ~ 0.78ms`**（降级结果不写缓存，防脏数据污染）。

---

## 三、核心工程设计亮点

1. **语料预处理与零截断切分（`scripts/fetch_corpus.py`, `src/citegraph/ingestion/splitter.py`）**：
   - 自动解析 FastAPI 文档中的 `{* ../../docs_src/... *}` 宏并内联为完整 Python 代码块；
   - 状态机维护标题树路径（`header_path`）与代码块原子性（全量 90 篇文档单测校验 **0 处代码块截断**），算向量时注入章节路径前缀。
2. **中英代码混合检索与高可用降级（`src/citegraph/retrieval/`, `src/citegraph/llm/reranker.py`）**：
   - 正则提取保留/拆分驼峰与蛇形英文标识符（如 `OAuth2PasswordBearer`、`use_cache`）+ `jieba` 搜索引擎模式切分中文；
   - `asyncio.gather` 并行召回 + `RRF (k=60)` 无量纲融合 + Rerank 超时/429 自动降级回退 RRF + Redis 故障自动降级直查 PG。
3. **LangGraph CRAG 编排与可观测调试台（`src/citegraph/agent/crag_graph.py`, `src/citegraph/static/index.html`）**：
   - 5 节点显式 `StateGraph`，硬约束 `retry_count < 1` 防死循环；
   - 后置 `verify_citations()` 正则剔除模型越界假引用；
   - 内置可视化调试台（`GET /`），支持按轮次实时对比 **第 1 轮召回 → 问题改写 → 第 2 轮召回**、流式 SSE 回答与全链路节点耗时。

---

## 四、目录结构

```text
citegraph-rag/
├── BENCHMARK.md                # 60 题完整消融评测报告与 Trade-off / Bad Case 复盘
├── docker-compose.yml          # PostgreSQL 16 (pgvector) + Redis 7
├── infra/init_db.sql           # 容器初始化自动启用 pgvector 扩展
├── pyproject.toml              # 依赖声明、pytest 与 ruff 配置
├── .env.example                # 环境变量模板（PG / Redis / DeepSeek / SiliconFlow）
├── scripts/
│   ├── fetch_corpus.py         # Git 稀疏检出 90 篇中文文档 + 源码宏展开
│   ├── ingest_corpus.py        # CLI 增量入库脚本（SHA-256 防重）
│   └── test_search.py          # 命令行三模式检索对比工具
├── src/citegraph/
│   ├── main.py                 # FastAPI 入口、异步连接池 lifespan 与调试台挂载
│   ├── core/                   # pydantic-settings 配置与日志
│   ├── db/                     # SQLAlchemy 2.0 异步引擎、父子块 ORM 模型、Redis 客户端
│   ├── api/routes/             # /health, /api/v1/ingest, /api/v1/chat, /api/v1/chat/stream
│   ├── llm/                    # 异步 Embedding / Reranker（带降级）/ DeepSeek 模型路由
│   ├── ingestion/              # 结构感知切分器 + SHA-256 增量入库流水线
│   ├── retrieval/              # 中英代码 BM25 + RRF + Rerank + 两级 Redis 缓存
│   ├── agent/                  # LangGraph CRAG 5 节点状态机 + 后置引用校验
│   └── static/index.html       # 单文件可视化 SSE 调试台
├── evals/
│   ├── golden_dataset.jsonl    # 60 题分层黄金测试集
│   ├── metrics.py              # Recall@5 / MRR@5 / Citation Acc / P50-P95 / LLM-as-Judge
│   └── run_eval.py             # 三组消融评测一键运行脚本
└── tests/                      # 17 项单元与集成冒烟测试（pytest）
```

---

## 五、快速启动与复现

```powershell
# 1. 配置环境变量（填入 SiliconFlow EMBEDDING/RERANK Key 与 DeepSeek LLM Key）
Copy-Item .env.example .env

# 2. 启动 PostgreSQL (pgvector) 与 Redis
docker compose up -d

# 3. 安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 4. 拉取 90 篇中文文档并增量入库（二次运行 0 冗余写入）
python scripts/fetch_corpus.py
python scripts/ingest_corpus.py

# 5. 启动服务并打开可视化调试台（http://127.0.0.1:8000）
uvicorn citegraph.main:app --port 8000

# 6. 运行全套 17 项单元测试 & 消融评测
pytest -v
python evals/run_eval.py --limit 8
```

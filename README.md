# milvus-ai-internet-apps

面向互联网 AI 场景的 **Milvus 工业级多租户知识库检索服务**：覆盖大模型知识库与智能客服、多模态推荐、非结构化数据检索等 Milvus 典型应用背后的检索基础设施，提供文档分块、向量化、幂等入库、租户隔离、向量 + 关键词混合排序与 FastAPI HTTP 接口。

> 本地（Windows）不运行 Milvus：默认 `memory` 后端即可启动、调试与执行单元测试；CI 在 Linux runner 内使用 Milvus Lite 做真实 Milvus 集成验证，生产环境切换到独立 Milvus / Zilliz Cloud 仅需改环境变量。

## 核心特性

- **多租户隔离**：Milvus collection 使用 `tenant_id` 作为 partition key，查询/删除同时带租户过滤，避免跨租户泄漏。
- **幂等入库**：chunk 主键由 `tenant_id + doc_id + chunk_index + content_sha256` 计算，重复提交不产生重复向量；重新入库文档会先清理旧版本残留分块。
- **混合检索**：Milvus 稠密向量召回候选，结合查询词覆盖度做 lexical 重排，`alpha` 可调（1.0 纯向量、0.0 纯关键词）；支持 metadata 精确过滤。
- **上下文分块**：识别 Markdown 标题层级生成章节路径，向量化输入自动拼接文档标题与章节上下文，展示与引用仍使用原始正文。
- **真实模型适配**：内置 `OpenAICompatibleEmbedder`（`/embeddings`）与 `HttpReranker`（`/rerank`）适配器，通过环境变量切换；默认仍保留离线 `HashingEmbedder` + `LexicalReranker` 用于 CI。
- **离线评测**：提供 `poetry run milvus-ai-apps eval --dataset examples/eval_sample.json`，输出 Recall@k、MRR、nDCG@k 与平均/P95 延迟。
- **工业可用性**：批量写入分片、结构化请求校验、请求 ID 与耗时日志、`/healthz` 存活探针、`/readyz` 就绪探针、后端可插拔（Protocol/ABC）。
- **离线可测**：内置确定性 `HashingEmbedder` 与 `InMemoryVectorStore`，CI 额外用 Milvus Lite 验证真实 `pymilvus` 链路（schema、index、upsert、search、delete、metadata filter）。
- **Poetry 官方格式打包**：PEP 621 `[project]` + PEP 735 `[dependency-groups]` + `poetry-core` 构建后端，产出 sdist 与 wheel。

## 架构

```text
Client / RAG / 智能客服 / 推荐服务
                │ HTTP
                ▼
        FastAPI (api.py)
                │
                ▼
 KnowledgeBaseService (service.py)
   ├─ TextChunker     结构感知分块 + Markdown 章节路径 + 重叠
   ├─ Embedder        HashingEmbedder（默认）/ OpenAICompatibleEmbedder / 自定义
   ├─ Reranker        LexicalReranker（默认）/ HttpReranker / 自定义
   └─ VectorStore
        ├─ InMemoryVectorStore   本地 / 单测，无需 Milvus（支持 metadata 过滤）
        └─ MilvusVectorStore     生产：Milvus Standalone / Distributed / Zilliz Cloud
                                 测试：Milvus Lite（CI，本地 .db 文件）
```

Milvus Collection 字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `pk` | VARCHAR(64), PK | chunk 幂等主键 |
| `tenant_id` | VARCHAR(64), partition key | 租户隔离与分区裁剪 |
| `doc_id` | VARCHAR(128) | 文档标识 |
| `chunk_index` | INT64 | 分块序号 |
| `title` / `source` | VARCHAR | 标题 / 来源，可用于展示与关键词加权 |
| `content` | VARCHAR(16384) | 分块正文 |
| `content_sha256` | VARCHAR(64) | 内容指纹 |
| `metadata` | JSON | 业务元数据（语言、团队、类目等） |
| `vector` | FLOAT_VECTOR(dim) | 稠密向量，默认 `COSINE` + `AUTOINDEX` |

## 快速开始（本地不运行 Milvus）

依赖：Python 3.12+、Poetry 2.x。

```bash
poetry install
poetry run pytest -m "not integration"   # 单元测试，全程不连接 Milvus
poetry run uvicorn milvus_ai_apps.api:app --host 127.0.0.1 --port 8000
# 或
poetry run milvus-ai-apps serve --host 127.0.0.1 --port 8000
```

默认配置 `MILVUS_APP_STORE_BACKEND=memory`，进程内使用精确余弦检索，无需 Docker、无需 Milvus 服务。构建产物：

```bash
poetry build        # dist/milvus_ai_internet_apps-0.1.0-py3-none-any.whl + .tar.gz
poetry check --lock # 校验元数据与锁文件
```

## API 示例

```bash
# 1. 批量入库（多租户路径参数；支持批量幂等提交）
curl -X POST http://127.0.0.1:8000/v1/tenants/acme/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [{
      "doc_id": "faq-001",
      "title": "Milvus 知识库",
      "source": "kb/faq.md",
      "content": "Milvus 是向量数据库，用于向量相似性检索和大模型知识库。",
      "metadata": {"lang": "zh", "team": "platform"}
    }]
  }'

# 2. 混合检索（top_k / candidate_k / alpha 均可省略，使用服务端默认值）
curl -X POST http://127.0.0.1:8000/v1/tenants/acme/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "Milvus 向量检索", "top_k": 3}'

# 3. 删除文档全部 chunk
curl -X DELETE http://127.0.0.1:8000/v1/tenants/acme/documents/faq-001

# 4. 探针
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
```

响应与请求校验均使用 Pydantic v2 模型，非法租户 ID / 文档 ID、空查询、超批量限制会返回 4xx。

## 生产接入 Milvus

仅需设置环境变量（完整示例见 `.env.example`）：

```bash
export MILVUS_APP_STORE_BACKEND=milvus
export MILVUS_APP_MILVUS_URI=http://127.0.0.1:19530   # TLS 关闭用 http://，开启用 https://
export MILVUS_APP_MILVUS_USER=root                     # 用户名/密码鉴权
export MILVUS_APP_MILVUS_PASSWORD=...                  # 或使用 MILVUS_APP_MILVUS_TOKEN=...
export MILVUS_APP_MILVUS_DB=default
export MILVUS_APP_MILVUS_COLLECTION=milvus_ai_chunks
export MILVUS_APP_MILVUS_INDEX_TYPE=AUTOINDEX          # 可按需改为 HNSW
export MILVUS_APP_MILVUS_METRIC_TYPE=COSINE
```

也可以把上述变量写入项目根目录的 `.env`（已被 `.gitignore` 忽略，禁止提交真实密码），`pydantic-settings` 会自动加载。

可选模型/重排配置（默认 `hash` + `lexical` 离线基线）：

```bash
export MILVUS_APP_EMBEDDER_BACKEND=openai_compatible
export MILVUS_APP_EMBEDDING_BASE_URL=https://api.openai.com/v1
export MILVUS_APP_EMBEDDING_API_KEY=...
export MILVUS_APP_EMBEDDING_MODEL=text-embedding-3-small
export MILVUS_APP_EMBEDDING_DIM=1536

export MILVUS_APP_RERANKER_BACKEND=http
export MILVUS_APP_RERANKER_URL=http://127.0.0.1:9000/rerank
export MILVUS_APP_RERANKER_MODEL=bge-reranker-v2-m3
```

Embedding 维度变化必须同步重建 collection 或修改 `MILVUS_APP_MILVUS_COLLECTION`；`HttpReranker` 兼容 `{"results":[{"index":..,"relevance_score":..}]}` 或 `{"data":[{"index":..,"score":..}]}` 响应。

## 离线评测

```bash
poetry run milvus-ai-apps eval --dataset examples/eval_sample.json --tenant eval --top-k 5
```

数据集 JSON 包含 `documents` 与 `cases`（`query` + `relevant_doc_ids`），输出 `recall_at_k`、`mrr`、`ndcg_at_k`、`avg_latency_ms`、`p95_latency_ms` 以及逐条查询明细。

- `MilvusVectorStore` 首次启动时 `ensure_ready()` 自动建 collection、schema 与向量索引（并发创建有兜底判断）。
- 生产建议使用独立 Milvus 集群、鉴权 Token、持久化卷与监控；Embedding 模型可通过实现 `milvus_ai_apps.embeddings.Embedder` 注入 `create_app(embedder=...)` 或 `KnowledgeBaseService`，保证 `dim` 与 `MILVUS_APP_EMBEDDING_DIM` 一致即可。

## GitHub Actions

`.github/workflows/ci.yml` 包含两个 job：

1. **Poetry build & unit tests**：Python 3.12.16 / 3.13.18 矩阵，`poetry install`、`poetry check --lock`、`ruff`、`poetry build`、`pytest -m "not integration"`，并安装构建出的 wheel 做 CLI/import 冒烟验证，上传 dist artifact。
2. **Milvus Lite integration**：在 `ubuntu-latest` 中 `poetry install --extras milvus-lite`，以 `MILVUS_APP_STORE_BACKEND=milvus` + 临时 `.db` 文件启动内嵌 Milvus Lite，完整验证建表、写入、租户隔离检索与删除。

> Milvus Lite 仅用于 CI 集成测试，不在本地 Windows 运行；也没有任何 workflow 在本地机器执行。

## 目录结构

```text
.
├── .github/workflows/ci.yml
├── AGENTS.md                    # 版本号固定规则（freshpin）
├── README.md
├── README.txt                   # 原始 Milvus 工业界场景笔记
├── docs/architecture.md         # 架构与生产落地说明
├── docs/benchmark-2026-12.md    # 2026-12 对标分析与演进路线
├── docs/github_action/          # Actions 运行日志与结论归档
├── examples/eval_sample.json    # 离线评测示例数据集
├── pyproject.toml               # PEP 621 + Poetry 构建配置
├── poetry.lock
├── src/milvus_ai_apps/
│   ├── api.py                   # FastAPI 应用工厂与路由
│   ├── cli.py                   # 命令行入口（serve / eval）
│   ├── chunking.py              # 文本分块 + Markdown 章节上下文
│   ├── config.py                # pydantic-settings 配置
│   ├── embeddings.py            # Embedder 协议 / Hashing / OpenAI 兼容
│   ├── evaluation.py            # Recall@k / MRR / nDCG@k 离线评测
│   ├── http_json.py             # 模型 API JSON-over-HTTP 工具
│   ├── models.py                # 请求/响应模型
│   ├── rerank.py                # 混合打分 + Lexical / HTTP reranker
│   ├── service.py               # 业务编排
│   └── stores/
│       ├── base.py              # VectorStore 抽象
│       ├── memory.py            # 内存后端（本地/单测）
│       └── milvus.py            # Milvus 后端（含 metadata 过滤表达式）
└── tests/                       # 单元测试 + Milvus Lite 集成测试
```

## 版本固定说明

遵循 `AGENTS.md`：所有 GitHub Actions、Poetry、Poetry-core、Python 运行时与 Python 依赖版本均通过 `freshpin resolve` 查询后写入，不凭记忆填写版本号。

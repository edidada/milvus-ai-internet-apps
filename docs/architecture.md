# 架构与生产落地说明

## 1. 工业界定位

`README.txt` 总结了 Milvus 在工业界的典型应用：大模型知识库与智能客服、多模态推荐、非结构化数据检索（以图搜图、语音检索、工业质检缺陷匹配）。这些场景共享同一套检索底座：**多租户、批量写入、低延迟向量召回、标量过滤与混合排序**。

本项目将这套底座实现为一个可独立部署的 Python 服务：

- 业务侧通过 HTTP API 写入文档（标题、来源、正文、JSON 元数据）并按租户检索；
- 底层使用 Milvus collection 存储分块向量、正文与元数据，`tenant_id` 作为 partition key 实现物理隔离；
- 召回阶段由 Milvus 执行向量近邻搜索，重排阶段融合关键词覆盖度，兼顾语义相似与精确术语命中；
- 本地/CI 无 Milvus 进程时使用内存实现，保证开发与流水线可重复。

## 2. 关键设计决策

### 2.1 多租户隔离

- `tenant_id` 是 schema 的 partition key，Milvus 按租户哈希分桶，检索时只扫描相关分区。
- 所有 search / delete 表达式都显式带 `tenant_id == "<id>"`，即使分区裁剪失效也不会跨租户返回数据。
- 租户与文档 ID 在 API 层（Pydantic path pattern）和存储层（正则 fullmatch）双重校验，杜绝表达式注入。

### 2.2 幂等写入与文档版本更新

- 每个 chunk 的主键 `pk = sha256(tenant_id | doc_id | chunk_index | content_sha256)`。
- 同一内容重复提交会 upsert 到相同主键，不会产生重复向量。
- 重新入库时先按 `tenant_id + doc_id` 删除旧分块，再分批 upsert 新分块，避免文档变短后残留旧 chunk。
- `upsert_batch_size` 控制单次批大小，大文档避免超大单请求。

### 2.3 分块与向量化

- `TextChunker` 识别 Markdown 标题层级并生成章节路径（如 `总则 > 报销`）；按空行分段、按中英文句末标点断句，再贪心拼装到 `chunk_size`；块间保留 `chunk_overlap` 字符重叠；单句超长时按步长 `chunk_size - chunk_overlap` 硬切。
- 向量化前由 `_embedding_text` 拼接文档标题与章节路径作为上下文（Contextual Chunks），存储的 `content` 仍保留原始正文，避免污染引用展示。
- 默认 `HashingEmbedder` 使用 BLAKE2b 对英文词、中文单字与二元组做带符号特征哈希并 L2 归一化，完全离线、确定性、无外部模型依赖，适合冒烟与 CI。
- 生产可设置 `MILVUS_APP_EMBEDDER_BACKEND=openai_compatible` 接入 `/embeddings` 语义模型（OpenAI、vLLM、TEI 网关等），或注入任意实现 `Embedder` 协议的适配器。切换 embedding 模型或维度时应重建 collection 并重新入库。

### 2.4 混合检索与重排

1. 检索入口先按配置决定是否启用 query rewrite：`OpenAICompatibleQueryRewriter` 通过 `/chat/completions` 生成改写查询与 HyDE 句子；每个查询分别生成向量与关键词查询，向存储后端请求 `candidate_k` 个候选，多路结果用 RRF（`rrf_merge`）融合。
2. Milvus 新建 collection 默认启用原生 BM25 稀疏向量与稠密向量 `hybrid_search`：`content` 开启 analyzer，`FunctionType.BM25` 自动将正文写入 `sparse` 字段，检索时稠密与稀疏 `AnnSearchRequest` 经 `RRFRanker(k=... )` 融合。旧 collection 缺少 `sparse` 字段时自动回退纯稠密 `search`。
3. 请求可带 `filters`（metadata 精确匹配，最多 `MILVUS_APP_MAX_FILTERS` 个键），Milvus 侧编译为 `metadata["key"] == value` 前置过滤表达式。
4. 默认 `LexicalReranker` 对候选计算 `lexical_coverage_score`（英文词、中文单字/二元组覆盖比例），再按 `alpha * normalize(cosine) + (1-alpha) * lexical` 排序；可设置 `MILVUS_APP_RERANKER_BACKEND=http` 调用 `/rerank` 交叉编码器服务。
5. 当 `MILVUS_APP_MMR_LAMBDA < 1` 时，对重排候选执行 MMR 多样性选择：优先保留向量相似度低、内容不重复的结果。

### 2.5 文档解析、ACL/版本、异步任务与可观测性

- `parsers.py` 支持 TXT/Markdown、HTML（stdlib `HTMLParser`，屏蔽 script/style）、DOCX（zip + XML 标题样式识别）、XLSX（zip + sharedStrings）、PDF（`pypdf` 提取文本）以及图片 OCR（调用系统 `tesseract` CLI，支持 PNG/JPG/TIFF/BMP/WebP，语言由 `MILVUS_APP_OCR_LANG` 配置）；`POST /v1/tenants/{tenant_id}/documents/file` 接收 base64 文件，解析为纯文本后进入统一分块与入库链路。tesseract 缺失时返回 400 并提示安装；复杂 PDF 版面还原仍未实现。
- ACL 与版本：文档支持多组 `acl_groups`（最多 8 组，兼容 `acl_group` 单值，`public` 表示租户内公开）与 `version`，入库写入 metadata `acl_group`、`acl_slot_0..7`、`doc_version`；检索请求带 `acl_groups` 时在 Milvus/内存后端生成 `acl_group/acl_slot_i == public 或组列表` 前置过滤，`doc_version` 生成版本精确过滤。当前是按文档单组/多组标签的轻量 ACL，不是用户-角色-权限完整 RBAC。
- 异步入库：`POST .../ingest-jobs` 与 `.../ingest-jobs/file` 返回 202 + `job_id`，由 `IngestJobManager` 线程池执行并支持 `GET .../ingest-jobs/{job_id}` 轮询状态/结果/错误；配置 `MILVUS_APP_JOB_STORE_PATH` 时任务状态与待处理文档持久化到 SQLite，服务重启 `recover()` 会把 queued/running 任务重新入队（入库按文档幂等，可安全重试）。未配置时状态仅保存在内存。
- 备份恢复：`GET .../export` 导出该租户所有 chunk（含向量与 metadata，单次上限 16384 chunk），`POST .../restore` 按主键幂等 upsert 恢复；请求 `replace=true` 会先按租户删除全部旧 chunk 再恢复，用于备份快照回滚。
- `evaluation.py` 提供冻结数据集加载、Recall@k、MRR、nDCG@k、平均/P95 延迟计算；CLI `milvus-ai-apps eval` 可对内存或真实 Milvus 后端运行。
- 每个 HTTP 响应回写 `x-request-id`（可透传客户端值），并记录方法、路径、状态码、耗时；配置 `MILVUS_APP_AUDIT_LOG_PATH` 时写 JSONL 审计日志（时间、租户、路由、状态、耗时）。
- `/metrics` 输出 Prometheus 文本格式的请求计数、累计耗时与计数；`MILVUS_APP_RATE_LIMIT_REQUESTS_PER_MINUTE > 0` 时按租户执行固定窗口限流，超限返回 429。
- `/healthz` 仅表示进程存活；`/readyz` 检查存储后端，Milvus 不可用返回 503 及原因。
- 入库/检索响应带 `took_ms`，便于业务侧监控。

## 3. 部署形态与配置

| 环境 | `MILVUS_APP_STORE_BACKEND` | URI | 说明 |
| --- | --- | --- | --- |
| 本地开发/单测 | `memory` | 不需要 | 不启动 Milvus，进程内精确余弦检索 |
| CI 集成测试 | `milvus` | `*.db` 本地文件 | Ubuntu runner 内 Milvus Lite 嵌入运行 |
| 生产/预发 | `milvus` | `http://host:19530` 或 Zilliz Cloud | 独立 Milvus 集群，建议开启鉴权与持久化 |

生产上线检查清单：

- 使用独立 Milvus 集群或云服务，配置 Token、TLS、备份与监控告警。
- 根据数据规模调整索引类型（如 `HNSW` 与 `M`/`efConstruction`）和 `candidate_k`。
- 真实 Embedding 模型推理建议独立服务化/批处理化，保持 `MILVUS_APP_EMBEDDING_DIM` 与模型一致。
- 在网关层限制请求体大小、租户配额与并发；本服务已实现租户/文档 ID 校验、单请求文档数上限、按租户固定窗口限流与 JSONL 审计日志。
- 多副本部署时 collection 创建有并发兜底，可安全横向扩容；无状态 API 可直接挂负载均衡。
- 当前尚未实现的能力：用户-角色-权限完整 RBAC、版本化 collection 重建与别名切换、备份快照版本元数据管理、Milvus 3.x SINDI/StructArray/ColBERT/ColPali、复杂 PDF 版面还原与扫描件 PDF OCR、cross-encoder 真模型 CI 测评。

## 4. CI 与本地边界

- 本地 Windows 不安装、不启动 Milvus，也不执行本地编译/测试；`poetry install` 与 `pytest` 仅由 GitHub Actions 执行并以 `gh run view --log` 验收。
- CI 的 `Milvus Lite integration` job 通过 `poetry install --extras milvus-lite` 安装 `milvus-lite`，设置 `RUN_MILVUS_LITE=1` 与临时 `.db` URI，由 `tests/test_milvus_integration.py` 走完整 HTTP 链路；未开启该环境变量时集成测试自动 skip。
- 所有依赖与 Action 版本均由 `freshpin resolve` 固定，详见 `pyproject.toml` 与 `.github/workflows/ci.yml`。

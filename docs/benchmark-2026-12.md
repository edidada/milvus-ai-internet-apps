# 2026-12 Milvus 知识库检索对标分析与演进路线

- 对标时间：2026-12-30
- 对标对象：`milvus-ai-internet-apps` 当前已实现的企业文档检索链路
- 结论：当前实现属于“可运行的 RAG 检索基线”，架构方向正确，但与 2026 年 12 月业界先进水平仍有明显差距；不能用 CI 功能测试替代效果与性能对标。

## 1. 当前已实现范围

截至 2026-12-30，仓库已覆盖“企业文档解析 → 上下文分块 → 向量化/稀疏化 → Milvus 混合召回 → 重排/MMR → 评测与基础运维”的链路，包含：

- `POST /v1/tenants/{tenant_id}/documents` 批量入库、`POST .../documents/file` base64 文件解析入库、`POST .../search` 检索、`DELETE .../documents/{doc_id}` 删除
- `TextChunker` 按 Markdown 标题路径与中英文标点分块，支持 `chunk_size`、`chunk_overlap` 与上下文拼入
- `HashingEmbedder` 默认特征哈希向量化；`OpenAICompatibleEmbedder` 可切换真实语义模型
- `MilvusVectorStore`：`tenant_id` partition key、幂等主键 upsert、AUTOINDEX/COSINE、用户名/密码鉴权、原生 BM25 稀疏 + 稠密 `hybrid_search`/RRF（旧 collection 自动回退稠密检索）
- `OpenAICompatibleQueryRewriter` 查询改写/HyDE、多路召回 RRF 融合、`HttpReranker` 交叉编码器重排、MMR 去冗余、metadata 精确过滤
- HTML / DOCX / XLSX / PDF 解析；JSONL 审计日志、Prometheus 风格 `/metrics`、按租户固定窗口限流、健康检查与请求 ID/耗时日志
- 多组 ACL（`acl_groups`/`acl_group`）与文档版本过滤（`version`/`doc_version`）；SQLite 持久化异步任务队列（提交/状态查询/重启恢复）；租户级 export/restore（支持 `replace` 快照回滚）
- `milvus-ai-apps eval` 离线评测（Recall@k、MRR、nDCG@k、P50/P95 延迟）与 Milvus Lite 集成测试

## 2. 与 2026-12 先进水平对标

| 维度 | 仓库现状 | 2026-12 先进水平 | 差距判断 |
| --- | --- | --- | --- |
| 文档解析与分块 | 只接收纯文本 `content`；按标点和字符数切块 | 结构化解析 PDF/Word/表格/OCR、章节/表格切块、Contextual Chunks（块前拼文档上下文再向量化/建索引） | 缺企业文档解析、标题路径、表格完整性和上下文增强 |
| Embedding | 默认 `HashingEmbedder` 特征哈希，不是语义模型 | Qwen3-Embedding、Seed1.5-Embedding、voyage-4 等强语义模型，按 C-MTEB/MTEB 或业务集选型 | 没有真实语义向量模型，也没有模型对比与选型评测 |
| 召回 | 单路稠密向量 top-k + 应用层关键词覆盖度重排 | Dense + BM25/稀疏向量混合召回，RRF/加权融合；支持 query rewrite/HyDE/多路查询；元数据、版本、权限前置过滤 | 缺原生 BM25/稀疏混合、RRF、查询改写与权限/版本过滤 |
| 重排 | 简单 lexical coverage 打分 | 召回 50–100 条后接 cross-encoder 或 LLM reranker，再截断到 5–20 条；MMR 去冗余 | 没有神经网络/LLM reranker，也没有多样性去重 |
| Milvus 能力利用 | 基础 schema、partition key、AUTOINDEX、top-k search | Milvus 3.0 支持 Lake-native、StructArray/ColBERT/ColPali、SINDI/BM25 压缩、服务端排序与分面聚合 | 只使用基础能力，未利用 Milvus 3.x 稀疏压缩、多向量/晚交互和聚合能力 |
| 评测体系 | 没有效果 benchmark | 200 题以上冻结评测集，统计 Recall@k、证据命中率、回答正确率、引用支持率、正确拒答率、权限泄露、P50/P95 延迟 | 目前完全缺失，无法判断检索质量与性能是否达标 |
| 生产工程 | FastAPI + 同步批量入库；无鉴权、任务队列、审计、监控指标 | 异步/增量同步、ACL、审计日志、可观测性、限流重试、版本化重建索引、灰度切换 | 离生产级仍有较大距离 |

## 3. 关键判断

1. 检索管线方向与业界一致，但实现深度不足。2026 年主流 RAG 管线是“结构化解析 → 上下文分块 → 混合检索 → rerank → 引用与评测”，当前仅覆盖最小闭环。
2. Embedding 是最明显的质量短板。`HashingEmbedder` 只能词面哈希匹配，不能提供真实语义召回；至少应接入一个真实中文语义 embedding 模型并用业务评测集选型。
3. Milvus 只用了基础功能。Milvus 3.0 已提供服务端稀疏检索压缩、多向量/晚交互、排序与分面聚合等能力，当前 schema 仍是最简单单向量模型。
4. 没有评测就不能称为“对标”。需要建立冻结评测集与量化指标，才能判断改造是否真的带来召回质量与延迟收益。

## 4. 分阶段落地路线

### 第一阶段：先补齐可度量的最小增强（已落地，2026-12-30）

- 建立离线评测模块与 CLI：支持冻结数据集、Recall@k、MRR、nDCG@k、平均/P95 延迟输出
- Contextual Chunking：识别 Markdown 标题层级生成章节路径，将标题/章节上下文拼入向量化输入，同时保留原始正文用于展示与引用
- 可插拔真实 Embedding 适配器（OpenAI-compatible `/embeddings`）与 HTTP Reranker 适配器（`/rerank`），默认仍保留离线哈希/词面基线用于 CI
- 搜索增加 metadata 精确过滤（内存与 Milvus 后端一致实现），并加入 API 校验
- 验证：GitHub Actions Run `52651869007` 全部通过（32 个单测 × Python 3.12/3.13 + 1 个 Milvus Lite 集成测试，含 metadata 过滤）

### 第二阶段：检索质量升级（已落地，2026-12-30）

- Milvus 原生 BM25/稀疏 + 稠密向量 `hybrid_search` 与 RRF 融合；旧 collection 自动回退稠密检索
- 查询改写/HyDE 适配器（OpenAI 兼容 `/chat/completions`），多路召回经 `rrf_merge` 融合
- MMR 去冗余（`MILVUS_APP_MMR_LAMBDA < 1` 启用）；cross-encoder 重排通过 `HttpReranker` 接入
- 权限/版本：多组 ACL（`acl_groups` 最多 8 组，`public` 租户内公开）+ `acl_groups` 查询过滤；`version` / `doc_version` 版本过滤；完整用户-角色-权限 RBAC 尚未实现
- 异步与备份：SQLite 持久化异步入库任务（`job_store_path`，重启恢复 queued/running 任务）、租户 export/restore（支持 `replace=true` 快照回滚）；跨进程任务调度与备份版本目录尚未实现

### 第三阶段：企业级工程与 Milvus 3.x 能力（部分落地，2026-12-30）

- 已落地：TXT/MD、HTML、DOCX、XLSX、PDF 解析与 base64 上传接口；图片 OCR（可选 tesseract CLI）；JSONL 审计日志；Prometheus 风格 `/metrics`；按租户固定窗口限流；SQLite 持久化异步入库任务；租户导出/恢复与快照回滚
- 未实现：复杂版面解析、版本化 collection 重建与别名切换、备份版本目录管理、Milvus 3.x SINDI/StructArray/ColBERT/ColPali 与服务端分面聚合

## 5. 参考资料

- RAG 2026 管线与 Contextual Retrieval：https://slash-digital.io/en/insights/rag-2026/
- UCSD CSE 234 Retrieval & Context Engineering 课程资料：https://cseweb.ucsd.edu/classes/sp26/cse234-a/downloads/Topic2-RetrievalContextEng-Part2.pdf
- Milvus 3.0 发布说明：https://blog.milvus.io/blog/announcing-milvus-3-lake-native-vector-search-and-a-more-powerful-retrieval-engine.md
- Milvus 3.0 中文解读：https://zilliz.com.cn/blog/milvus-3-0-release
- 2026 Embedding 模型对比：https://theairankings.com/best-embedding-models/ 、https://www.codesota.com/benchmark/mteb
- 企业 RAG 知识库建设与使用白皮书：https://www.shuyukeji.cn/statics/files/%E4%BC%81%E4%B8%9ARAG%E7%9F%A5%E8%AF%86%E5%BA%93%E5%BB%BA%E8%AE%BE%E4%B8%8E%E4%BD%BF%E7%94%A8%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf
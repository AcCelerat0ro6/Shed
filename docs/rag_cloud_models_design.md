# 百炼 Qwen3-VL 图文检索与 SmartOCR 云端视觉模型适配设计文档

本文档记录 Shed 多模态文献 RAG 接入真实云端模型服务的架构设计，覆盖阿里云百炼北京地域 DashScope 原生多模态向量化与重排（`src/shed_agent/RAG/retrieval/bailian.py`）、SmartOCR 双路 OpenAI 兼容视觉模型（`src/shed_agent/RAG/multimodal/image_models.py`）、脱敏环境配置（`settings.py` / `.env.example`）及容器级生命周期托管（`container.py`）。

---

## 1. 模型选型与职责分工

为兼顾学术论文中英文混排、数学公式、密集表格与科研图表的检索精度及成本控制，系统将四路云端模型按职责解耦，各自独立鉴权、独立限流、独立开启或跳过：

| 业务能力 | 适配器实现 | 默认模型 | 协议与端点 | 凭据变量 |
| :--- | :--- | :--- | :--- | :--- |
| 图文共享空间向量化 | `BailianEmbedder` | `qwen3-vl-embedding`（默认 1024 维） | DashScope 原生 `/services/embeddings/multimodal-embedding/multimodal-embedding` | `EMBEDDING_API_KEY` |
| 图文交叉重排 | `BailianReranker` | `qwen3-vl-rerank` | DashScope 原生 `/services/rerank/text-rerank/text-rerank` | `RERANK_API_KEY` |
| 图片属性观察与图注 | `BailianCaptioner` | `qwen4-35b-a3b` | 百炼北京 OpenAI 兼容 `/compatible-mode/v1/chat/completions` | `CAPTION_API_KEY` |
| 学术图表/页面文字转录 | `SiliconFlowOCRer` | `PaddlePaddle/PaddleOCR-VL-1.5` | 硅基流动 OpenAI 兼容 `/v1/chat/completions` | `OCR_API_KEY` |

```mermaid
flowchart TB
    CFG["RagSettings (.env / 进程环境)<br/>BailianSettings + ImageModelSettings<br/>全密钥 repr=False 脱敏 + 端点白名单强校验"]
    CONT["open_rag_container(read_only=...)"]
    CFG --> CONT

    CONT --> BM["open_bailian_models()<br/>共享 httpx.AsyncClient<br/>逐请求注入独立 Bearer Key"]
    CONT -->|"仅非 read_only 且配置任一视觉密钥"| IP["open_image_pipeline()<br/>共享 httpx.AsyncClient<br/>逐请求分流供应商鉴权"]

    BM --> EMB["BailianEmbedder<br/>Embedder / ImageEmbedder / SearchModelService<br/>EmbeddingPreflight 本地预检"]
    BM --> RRK["BailianReranker<br/>Reranker / ImageReranker / RerankModelService"]
    IP --> CAP["BailianCaptioner<br/>attrs/2 属性观察 + 语义图注"]
    IP --> OCR["SiliconFlowOCRer<br/>OCR: / Table / Formula 专用指令"]

    EMB --> SVC1["KnowledgeService / ImageMultimodalService<br/>PostProcessService / HybridSearchService"]
    RRK --> SVC2["HybridSearchService / search_papers"]
    CAP --> SVC3["SmartOCRPipeline"]
    OCR --> SVC3
```

---

## 2. 百炼 Qwen3-VL 图文检索适配器（`retrieval/bailian.py`）

### 2.1 `BailianEmbedder` 设计要点

1. **多协议统一实现**：同时满足 `Embedder`、`ImageEmbedder`、`EmbeddingPreflight` 与单模型 `SearchModelService` 协议，支持文本正文、图注、OCR 文本与论文图表原图映射到同一向量空间。
2. **独立向量化与非对称查询指令**：请求固定设置 `enable_fusion=False`，保证批内每个分块或图表各自产出独立稠密向量；仅当调用处于 `embed_query()` / `embed_image_query()` 上下文（`is_embed_query() == True`）时附加学术论文检索任务指令 `_INSTRUCT`，入库文档向量不附加查询指令。
3. **零远程调用的入库预检（`validate_embedding_inputs`）**：
   - 基于 Qwen 字节级 BPE 特性，以保守 UTF-8 字节预算（单条上限 `32,000` 字节）校验整篇文献拼入标题、章节路径并剥离内嵌图片后的实际索引文本；
   - 在 `KnowledgeService.process_chunks()` 替换 PostgreSQL 旧分块或删除 ES 旧索引之前前置执行，若缺失 `EMBEDDING_API_KEY`、出现空输入或超长分块，立即标记失败并保留旧数据，不消耗远程 API 额度也不触发无意义退避重试。
4. **窗口并发与强响应校验**：
   - 文本按 20 条分批、4 路并发窗口（`batch_embed_with_pool`）调度，等待本窗所有协程退出后再上抛失败，避免重试任务与上轮在途请求交叠；
   - 图像按每批最多 10 张且累计原图字节 ≤ 10 MiB 分批（防止 Base64 编码后内存与 HTTP 请求体膨胀）；
   - 严格按 `index` 重建响应顺序，校验返回维度等于 `embedding_dimensions`（不符时抛出 `QueryEmbeddingDimensionError`）、全部元素为有限浮点数且非全零向量。

### 2.2 `BailianReranker` 设计要点

1. **全量候选打分与保守 Token 预算分批**：
   - 查询限制 ≤ `4,000` UTF-8 字节；单条候选文档在副本上保留 UTF-8 字符边界裁剪至 ≤ `8,000` 字节（绝不修改原始分块正文，且先去前导空白防止裁剪为空）；
   - 按每批最多 100 条（图像每批最多 40 张）且单请求累计 ≤ `120,000` 字节预算自动拆批，设置 `return_documents=False, top_n=len(documents)` 保留全量相关性分数，交由上层复合打分、三级阈值降级与 MMR 多样性算法决策。
2. **检索工具与服务的重排参数继承**：
   - `SearchPapersRuntime` 检测到 `HybridSearchService` 时，自动继承其 `rerank_models`、`rerank_model_id` 与有效阈值，同时保留调用方显式指定的 `rerank_threshold=0.0`（保留零分候选）与 `enable_rerank=False`（完全跳过重排）。

---

## 3. SmartOCR 云端视觉模型适配器（`multimodal/image_models.py`）

1. **凭据与供应商严格隔离**：
   - `BailianCaptioner` 仅向北京百炼兼容端点（`CAPTION_BASE_URL`）发送 `CAPTION_API_KEY`，`SiliconFlowOCRer` 仅向硅基流动端点（`OCR_BASE_URL`）发送 `OCR_API_KEY`，且禁用 HTTP 重定向（`follow_redirects=False`）防止鉴权头跨域名泄漏；
   - 底层共享同一个 `httpx.AsyncClient` 连接池，并通过 `limiter: asyncio.Semaphore | None` 支持后台 Worker 对图注与 OCR 独立限流。
2. **图像预处理与任务指令映射**：
   - 原图经 `prepare_image(..., ImageLimits(max_bytes=7_000_000, mime_types=("image/png", "image/jpeg", "image/webp")))` 编码为 `data:` URI，为 Base64 膨胀与提示词预留空间；
   - `BailianCaptioner.observe()` 根据 `thinking` 开关动态调整 `enable_thinking` 与 `max_tokens`（思考模式 8192 / 标准模式 1024）；
   - `SiliconFlowOCRer.ocr()` 以 `temperature=0` 运行，将管线内置通用提示词自动映射为 PaddleOCR-VL 专用 `"OCR:"` 任务指令，同时透传调用方显式传入的 `"Formula Recognition:"` / `"Table Recognition:"` 等专用指令。
3. **截断识别与异常脱敏**：
   - 当 `finish_reason == "length"` 时抛出 `TruncatedCompletionError`，供 SmartOCR 标记 `OCR_TRUNCATED`；
   - 非 2xx 或拒答统一包装为脱敏的 `ImageModelAPIError(message, status_code)`，保留 HTTP 状态码供队列区分永久 4xx 与可重试 408/429/5xx，绝不在日志中输出响应体、图片或鉴权头；
   - 网络传输错误保留原始 `httpx.RequestError` 子类类型以便任务队列识别瞬态超时。

---

## 4. 安全配置校验、容器托管与联调脚本

### 4.1 强校验与脱敏边界（`settings.py` & `.env.example`）

- **端点域名白名单**：`BailianSettings.base_url` 仅允许 `https://dashscope.aliyuncs.com/api/v1` 或北京业务空间专属 `https://<workspace>.cn-beijing.maas.aliyuncs.com/api/v1`；`ImageModelSettings` 仅允许百炼北京兼容端点与 `https://api.siliconflow.cn/v1`；
- **向量维度枚举**：`EMBEDDING_DIMENSIONS` 限定为 `(256, 512, 768, 1024, 1536, 2048, 2560)`；
- **密钥字符与打印保护**：四路 API Key 均通过 `_api_key()` 拦截换行/控制字符防止 HTTP 头注入，并标记 `repr=False`。

### 4.2 容器生命周期与只读隔离（`container.py`）

- `open_rag_container(settings, read_only=...)` 统一托管 `open_bailian_models()`，并仅在 `read_only=False` 且配置了任一视觉密钥时打开 `open_image_pipeline()`（只读检索进程不启动入库视觉客户端）；
- `RagContainer._resolve_image_pipeline()` 校验知识库 `VLMConfig`：仅当启用且 `model_id` 匹配容器默认图注模型、且未覆写自定义端点/密钥时才发放容器托管的云端凭据，杜绝凭据被自定义端点误用；
- 四大服务工厂（`create_knowledge_service` / `create_image_multimodal_service` / `create_knowledge_post_process_service` / `create_document_search`）默认复用容器托管的百炼与视觉适配器，同时允许宿主通过显式参数覆盖。

### 4.3 独立联调入口（`scripts/`）

- [`scripts/check_bailian.py`](../scripts/check_bailian.py)：脱离数据库，用内置短句与纯色测试图依次验证 Query Embedding、Document Embedding、Image Embedding、Text Rerank 与 Image Rerank 五项接口；
- [`scripts/check_image_models.py`](../scripts/check_image_models.py)：脱离数据库，用内存合成含文字与数值的 PNG 独立验证百炼属性观察/图注与硅基流动 OCR 转录。

---

## 5. 验证与回归覆盖

| 测试文件 | 核心验证内容 |
| :--- | :--- |
| `tests/rag/test_bailian.py` | 配置优先级与脱敏、非法端点/维度拒绝、文本/图像向量分批与乱序还原、120k 重排预算与 UTF-8 字符边界裁剪、容器端到端写入/双语检索/纯关键词免调用闭环 |
| `tests/rag/test_image_models.py` | 双路密钥隔离、端点白名单、容器按 `VLMConfig` 鉴权准入、单篇未注册模型回退知识库配置、截断与 4xx/5xx 故障分类 |
| `src/shed_agent/RAG/tests/test_process_chunks.py` | 百炼入库预检拦截缺密钥/后窗超长/拼入标题超长输入且零破坏旧分块与旧索引、内嵌 Base64 净化后正常编码 |
| `tests/rag/test_retrieval_boundaries.py` | `search_papers` 继承 `HybridSearchService` 重排模型/阈值、`rerank_threshold=0.0` 保留零分、空重排不回退原始候选、混合库向量锚点选择 |

# Evidence RAG · 证据优先的企业知识问答引擎（教学项目）

> **墨圆大模型（Moyuan Teach）官方公开教学旗舰项目 · Stage 1 · AI 基础与 RAG 检索基础**
>
> 在线配套分屏源码工作台与逐行精读教程：[https://cs.playoffer.cn/projects/evidence-rag](https://cs.playoffer.cn/projects/evidence-rag)

## 目录结构

```text
teach-evidence-rag/
├── starter/      # 学员动手实现脚手架（带 TODO 契约与 verify.py）
├── reference/    # 官方参考实现（全部自动化用例 100% 通过）
└── tests/        # 平台同款 pytest 验收测试套件
```

---

# Evidence RAG · 项目全景与架构设计

## 1. 业务目标与真实生产痛点

在企业知识库问答（客服政策、研发 SOP、运营手册）场景中，把文档扔进向量库再套一层 LLM 对话框只需半天，但推上真实生产流量后第一周几乎必然撞上四类致命故障：

1. **权限越界泄露（ACL Bypass）**：先做全局 Top-K 召回，再靠系统提示词嘱咐模型“不要吐出机密”。结果要么机密文档占满 Top-K 后置过滤成空（召回塌陷），要么在外部投稿的间接 Prompt 注入下，把财务底价 `INTERNAL_SECRET_BUDGET_98001` 原文泄露。
2. **分块断章与失源**：按固定字数硬切把“7 天内且学习进度未超 20%”与“可自助全额退款”拆成两块，且丢失 `doc_version` 与原文字符偏移，答错条款后无法追责。
3. **低分硬答与虚假引用**：用户问知识库根本没有的问题（如“火星火箭燃料配比”），采用组内最大值归一化的 BM25 会把碰巧命中一个单字的文档拉满成 `1.0` 分，模型胡编还贴上伪造的 `[fake-doc#0]` 或无关真实标签。
4. **删库幽灵残留与黑盒排障**：下线旧政策时原地修改列表却漏删索引，导致旧条款反复“诈尸”；接口只返回裸字符串，线上无法区分是 ACL 拦截、分块漏召回还是低分拒答。

**Evidence RAG** 是 Stage 1（AI 基础与 RAG 检索基础）的旗舰结课项目。它坚持**零第三方运行时依赖**（纯 Python 3.9+ 标准库），毫秒级确定性复现企业级 RAG 的五道核心工程底座——**先把权限隔离、溯源分块、饱和排序、注入中和与反向核验筑成不可破的不变量，再平滑接入大模型润色**（已内置 `src/llm_adapter.py` 双模适配器，默认确定性 Mock 保障 CI，配环境变量即可切入 OpenAI 兼容实时模型）。

## 2. 系统总体架构

系统采用**“写时 Copy-on-Write 原子快照 + 读时 ACL-First 管线 + 后置 Fail-Closed 引用核验”**三段式架构，所有跨模块对象均冻结（`frozen=True`）：

```mermaid
flowchart LR
    C["corpus.json (四类语料)"] --> R["replace() 全量校验与原子替换"]
    R --> CH["DocumentChunker (段落/句界+滑动重叠)"]
    CH --> IDX["HybridRetriever 索引快照 (TF/IDF)"]
    Q["请求 (user + question)"] --> ACL["Step 1: ACL-First 白名单过滤"]
    IDX --> ACL
    ACL --> SC["Step 2: 饱和BM25 + 词法覆盖 + 标题加权"]
    SC --> DD["Step 3: 单文档上限 + Jaccard去重"]
    DD --> GR["CitationGrounder (注入中和 + 置信度拒答)"]
    GR --> VR["verify_citations (去标签反向核验 -> Fail-Closed)"]
    VR --> OUT["AnswerResult + TraceRecord"]
```

五个核心模块职责清晰：
- **`src/models.py` & `data/corpus.json`**：冻结的 `Document`、`Chunk`、`SearchHit`、`Citation`、`TraceRecord`、`AnswerResult` 六大契约，以及覆盖公开制度、专属退货、财务金丝雀与注入陷阱的 10 篇对抗语料。
- **`src/chunker.py`**：段落边界切分 + 后半窗句界回吸滑动窗口（默认 `max_chars=160, overlap=32`），恒保 `doc.text[start:end] == chunk.text`。
- **`src/retriever.py`**：强制 ACL 前置过滤，中英双发射分词（ASCII + 中文 Bigram/Unigram），绝对饱和 BM25 与单文档/Jaccard 去重。
- **`src/citation.py`**：中和语料中的 Prompt 注入并告警，低于 `min_confidence=0.35` 强制拒答，剥离 `[doc_id#chunk]` 标签反向校验引用存在性与词项支撑。
- **`src/assistant.py` & `verify.py`**：Copy-on-Write 原子替换、Fail-Closed 核验降级、`TraceRecord` 留痕与 Schema 2.0 验收报告。

## 3. 架构设计取舍矩阵（Why This Design）

| 架构决策维度 | 本项目方案（Production-Grade） | 常见朴素方案（Naive Alternative） | 核心取舍与收益 |
| :--- | :--- | :--- | :--- |
| **权限过滤时机** | **ACL-First 前置白名单过滤**（打分前先筛 `allowed_indices`） | 先全局 Top-K 召回再后置过滤或靠 Prompt 隐藏 | 根治机密文档挤占 Top-K 导致的召回塌陷与侧信道泄露 |
| **召回信号组合** | **饱和 BM25 + 中英双发射词法覆盖 + 标题加权** | 纯稠密 Embedding 向量检索或纯单字切词 | 零外部依赖精准命中单号（`SH-RETURN-09`）与中文短语，毫秒级可复现 |
| **BM25 归一化** | **绝对饱和函数** `bm25 / (bm25 + 5.0)` | 组内最大值归一化 `bm25 / max_bm25` | 防止无关提问中单字偶发命中被拉满至 `1.0` 击穿拒答阈值 |
| **知识库热更新** | **Copy-on-Write 原子快照 `replace()`** | 原地 `append/del` 增量修改内存索引 | 任意文档校验失败不伤旧快照，删除文档后零幽灵残留 |
| **防幻觉门禁** | **生成校验解耦 + 去标签词项核验 + Fail-Closed** | 仅在 Prompt 嘱咐“请严格引用原文” | 剥离标签防英文词伪重叠；外接任意 LLM 时仍硬拦截伪造引用 |

## 4. 三步通关路线图（从读懂到交付简历）

1. **第一步：吃透契约与跑通参考基线（1.5 小时）**：通读 `overview.md` 与 Chapter 1，对比 `reference/src/models.py` 与 `corpus.json`，跑通参考测试确立基线。
2. **第二步：逐章改造 `starter/` 并过定向单测（5–8 小时）**：按 Chapter 2 → 5 依次补全 `chunker.py`、`retriever.py`、`citation.py`、`assistant.py` 中的 `# TODO(chapter-N)`，每章用 `pytest -k` 即时验收。
3. **第三步：自动验收与沉淀面试叙事（1.5–2.5 小时）**：在 Chapter 6 运行 `verify.py` 产出 `score=100.0` 的 `verification-report.json`，整理分块调参、ACL 实测与 RRF/LLM 扩展思路写入 README，沉淀为硬核简历项目。

## 5. 本地克隆、运行与自动化验收指南

支持从 **GitHub 公开仓库** 或 **Bootcamp Git Gateway** 拉取：

```bash
# 方式 A：GitHub 公开仓库
git clone https://github.com/moyuan-teach/teach-evidence-rag.git && cd teach-evidence-rag

# 方式 B：Bootcamp Git Gateway（学员高速通道）
git clone https://cs.playoffer.cn/git/evidence-rag.git && cd evidence-rag
```

在项目或 Monorepo 根目录运行全量测试与自动验收：

```bash
# 1. 运行全部 13 项核心单元测试
python3 -m pytest content/projects/evidence-rag/tests/test_evidence_rag.py -v

# 2. 生成平台标准 Schema 2.0 verification-report.json
python3 content/projects/evidence-rag/reference/verify.py
```

验收通过（`passed=true, score=100.0`）后即可提交仓库与 `verification-report.json` 至平台工作台。

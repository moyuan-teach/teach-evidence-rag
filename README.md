# Evidence RAG · 证据优先的企业知识问答引擎（教学项目）

> **墨圆大模型（Moyuan Teach）官方公开教学旗舰项目 · Stage 1 · AI 基础与 RAG 检索基础**
>
> 在线配套分屏源码工作台与逐行精读教程：[https://cs.playoffer.cn/projects/evidence-rag](https://cs.playoffer.cn/projects/evidence-rag)

从零构建带权限前置过滤、混合检索、引用防幻觉核验与链路追踪的确定性 RAG 引擎。本项目零第三方运行时依赖（仅需 Python 3.9+ 与 `pytest`），完全开源供所有 AI 工程师克隆、调试与复现。

## 目录结构

```text
teach-evidence-rag/
├── starter/      # 学员动手实现脚手架（带 TODO 契约与 verify.py）
├── reference/    # 官方参考实现（全部自动化用例 100% 通过）
└── tests/        # 平台同款 pytest 验收测试套件
```

## 快速开始

```bash
# 1. 克隆教学仓库
git clone https://github.com/moyuan-teach/teach-evidence-rag.git
cd teach-evidence-rag

# 2. 先在 reference/ 下运行一次自动化验收，确认环境正常
python3 reference/verify.py

# 3. 切换到 starter/ 按章节完成 TODO 并运行本地验收
cd starter
python3 verify.py
```

---

# Evidence RAG · 项目全景与架构设计

## 1. 业务目标与真实工程痛点

在企业知识库问答（客服政策、研发规范、内部运营手册）场景中，直接把文档塞进大模型或套一层简单向量检索 Demo，上线第一周通常就会撞上四类致命故障：

1. **权限越界泄露（ACL Bypass）**：先做全局 Top-K 召回，再靠系统提示词嘱咐模型“不要回答机密文档”，结果一旦遇到外部投稿中的 Prompt 注入，内部预算底价就会被原样吐出。
2. **分块断章取义与失源**：按固定字数硬切把“7 天内可退款”和“且进度未超过 20%”切进两个块，且丢失了文档版本号与原文偏移，出了错根本无法追责到哪份文档的哪一版。
3. **高置信度幻觉与伪造引用**：用户问一个知识库里根本没有的问题（例如“火星火箭燃料配比”），单纯依靠组内最大值归一化的 BM25 会把仅碰巧命中一个单字的文档强行拉到 1.0 分，模型顺着胡编还贴上看似逼真的引用号。
4. **文档删除后索引幽灵残留**：业务下线旧政策后，增量索引清理不彻底，导致旧条款反复幽灵复现；且线上无结构化 Trace 日志，排查“为什么拒答”只能靠猜。

**Evidence RAG** 是 Stage 1（AI 基础与 RAG 检索基础）的旗舰结课项目。它刻意不依赖任何外部大模型 API 或重型向量数据库，仅用 Python 3.9+ 标准库就能在毫秒级确定性复现生产级 RAG 最关键的工程骨架——**先把证据链、权限边界、分块溯源、混合排序和引用核验做扎实，再谈接入 LLM 生成润色**。

## 2. 系统总体架构

整个系统采用“写时原子快照构建 + 读时权限前置管线 + 后置引用门禁”的三段式分层架构：

```mermaid
flowchart LR
    A[corpus.json 原始语料] --> B[EvidenceRAGAssistant.replace 校验与原子替换]
    B --> C[DocumentChunker 段落/句界+滑动重叠分块]
    C --> D[HybridRetriever 预计算 TF/IDF 索引快照]
    Q[用户请求: user + question] --> E[Step 1: ACL 前置过滤]
    D --> E
    E --> F[Step 2: 饱和 BM25 + 词法覆盖 + 标题加权]
    F --> G[Step 3: 单文档上限 & Jaccard 去重]
    G --> H[CitationGrounder: 注入中和 + 置信度门禁]
    H --> I[verify_citations: 伪造标签 & 词项支撑核验]
    I --> J[AnswerResult + TraceRecord 可观测输出]
```

五个核心代码模块职责边界清晰，彼此只通过 `src/models.py` 中冻结的不可变 dataclass 交互：

- **`src/models.py`**：定义 `Document`、`Chunk`、`SearchHit`、`Citation`、`TraceRecord` 与 `AnswerResult`，所有核心对象均设 `frozen=True`，避免链路中途被意外原地篡改。
- **`src/chunker.py`**：实现 `DocumentChunker`，优先识别段落与中英文句末标点，在超长段落采用滑动窗口与可控重叠（默认 `max_chars=160, overlap=32`），保证任意时刻 `doc.text[chunk.start_offset:chunk.end_offset] == chunk.text`。
- **`src/retriever.py`**：实现 `HybridRetriever`，强制将 `user` 的 `readers` 权限过滤作为第一步；中文分词同时发射二元组（bigram）和单字（unigram）以兼顾精确短语与召回；采用绝对饱和函数 `bm25 / (bm25 + 5.0)` 防止低重合垃圾命中被归一化放大。
- **`src/citation.py`**：实现 `sanitize_untrusted_text` 与 `CitationGrounder`，在拼接证据前屏蔽常见 Prompt 注入指令，对低于 `min_confidence` 的结果强制拒答，并在最后对答案正文做反向引用核验（剥离 `[doc_id#chunk]` 标签后核对词项支撑）。
- **`src/assistant.py` & `verify.py`**：串联全流程、提供无残留的 `replace()` 原子快照切换、记录单次请求的 `TraceRecord`（耗时、过滤文档数、最高分、注入拦截标记等），并由 `verify.py` 自动产出平台标准的 `verification-report.json`。

## 3. 与 Stage 1 课程模块的对应关系

本实战项目将 Stage 1 全部四个理论与微实验模块收敛为同一套可运行工程：

- **M1 LLM 原理与提示工程** → 对应 Chapter 4 的不可信文本边界与 Prompt 注入中和，理解为何安全边界必须用代码而不是提示词兜底。
- **M2 文档处理与分块策略** → 对应 Chapter 1–2 的不可变语料建模与段落/句界滑动窗口分块。
- **M3 向量检索与混合排序** → 对应 Chapter 3 的中英文分词、BM25 饱和打分、标题加权与去重策略。
- **M4 RAG 接地与离线评测** → 对应 Chapter 4–6 的引用防幻觉核验、低置信度拒答、链路追踪与自动化回归门禁。

## 4. 本地运行与自动化验收指南

推荐先阅读 `reference/` 对照设计，再切换到 `starter/` 逐章完成所有 `# TODO(chapter-N)` 任务。运行测试与生成平台验收报告的命令如下：

```bash
# 1. 运行完整单元测试（共 13 个核心工程用例）
python3 -m pytest content/projects/evidence-rag/tests/test_evidence_rag.py -v

# 2. 运行自动验收脚本，生成平台标准 auto_check_report
python3 content/projects/evidence-rag/reference/verify.py
```

执行完成后，将在当前目录产出 `verification-report.json`，包含 `project_slug`、`passed`、`score`、`total_tests`、`passed_tests`、`rubric_results` 等结构化字段，可直接上传至平台「实践提交」页面参与自动化与导师联合审阅。

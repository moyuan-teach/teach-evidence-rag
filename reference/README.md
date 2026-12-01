# Evidence RAG · 证据优先的知识问答引擎

本目录包含 Stage 1 旗舰实战项目 **Evidence RAG** 的参考实现（零外部运行时依赖，仅使用 Python 3.9+ 标准库与 `pytest`）。

## 目录结构

- `data/corpus.json`：包含多权限层级文档与 Prompt 注入陷阱样例的中文工程语料库
- `src/models.py`：不可变领域模型（`Document`、`Chunk`、`SearchHit`、`Citation`、`TraceRecord`、`AnswerResult`）
- `src/chunker.py`：段落/句界感知的滑动窗口分块器，保留精确偏移与版本溯源
- `src/retriever.py`：权限前置（ACL-First）的 BM25 + 词法覆盖 + 标题加权混合检索器与去重逻辑
- `src/citation.py`：证据引用编排、不可信指令清洗、引用防幻觉核验与低置信度拒答
- `src/assistant.py`：端到端问答管线、原子快照替换（`replace`）与结构化链路追踪
- `verify.py`：运行单元测试并输出平台 `auto_check_report` 格式的 `verification-report.json`

## 快速运行

```bash
python3 -m pytest ../tests/test_evidence_rag.py -v
python3 verify.py
```

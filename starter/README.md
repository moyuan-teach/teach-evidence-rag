# Evidence RAG · Starter 工程骨架

按章节顺序完成以下模块中的 `# TODO(chapter-N)` 任务，并用 `pytest` 验证你的实现：

1. Chapter 1：阅读 `data/corpus.json` 与 `src/models.py`，理解不可变文档与权限模型。
2. Chapter 2：完成 `src/chunker.py` 中的结构化分块与来源偏移追踪。
3. Chapter 3：完成 `src/retriever.py` 中的 ACL 前置过滤、BM25 + 词法混合评分与去重。
4. Chapter 4：完成 `src/citation.py` 中的不可信文本清洗、证据编排与引用防幻觉核验。
5. Chapter 5：完成 `src/assistant.py` 中的原子快照替换（`replace`）与结构化 `TraceRecord` 输出。
6. Chapter 6：运行 `python3 verify.py` 生成 `verification-report.json` 并提交作品审阅。

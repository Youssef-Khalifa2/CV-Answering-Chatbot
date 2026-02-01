# Bolt's Journal - Critical Performance Learnings

## 2025-05-14 - Sequential I/O Bottlenecks in RAG Pipelines
**Learning:** In RAG applications, the initial stages often involve multiple independent LLM calls (e.g., query rewriting and filter extraction). When these are executed sequentially, the total latency is the sum of all API response times, which significantly degrades user experience.
**Action:** Always identify independent I/O-bound operations and parallelize them using `ThreadPoolExecutor` or `asyncio` to reduce latency to the time of the slowest single call.

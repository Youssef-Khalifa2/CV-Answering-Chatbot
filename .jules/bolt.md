## 2025-01-30 - [Independent LLM Call Parallelization]
**Learning:** In RAG pipelines, independent LLM calls like query rewriting and filter extraction are common bottlenecks. Parallelizing them using `ThreadPoolExecutor` can reduce pre-search latency by up to 50%.
**Action:** Always check for independent I/O-bound or API-bound operations that can be run concurrently.

## 2025-01-30 - [Singleton Model Initialization]
**Learning:** Initializing models like FlashRank `Ranker` inside functions causes redundant loading on every call, adding significant latency (100ms-1s).
**Action:** Initialize model-based components at the module level or as singletons to ensure they are loaded only once.

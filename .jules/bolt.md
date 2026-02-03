## 2025-05-14 - Parallelizing Independent LLM Calls
**Learning:** In RAG pipelines, independent I/O-bound operations (like metadata extraction and query rewriting) are often performed sequentially by default. Parallelizing these with ThreadPoolExecutor can yield a ~50% reduction in wall-clock time for that stage without adding complex dependencies.
**Action:** Always look for independent LLM calls in the pre-retrieval and post-retrieval stages and consider parallelization as a first-line optimization.

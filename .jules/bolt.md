## 2024-05-20 - Parallelize I/O-Bound Operations

**Learning:** The RAG pipeline in `LLM.py` was making multiple, independent LLM calls sequentially, creating a performance bottleneck. Any time a sequence of independent, I/O-bound operations (like API calls) is identified, they are a prime candidate for parallelization.

**Action:** In the future, I will proactively inspect an application's core logic for sequential, independent I/O calls and parallelize them using `concurrent.futures.ThreadPoolExecutor` to significantly reduce latency.
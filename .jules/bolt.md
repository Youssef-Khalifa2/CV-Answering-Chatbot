## 2025-05-14 - Parallelizing Independent LLM Calls
**Learning:** Independent, I/O-bound operations (like LLM API calls) that are run sequentially are a major source of latency. Parallelizing these using `concurrent.futures.ThreadPoolExecutor` can reduce the latency of the combined operations by up to 50%.
**Action:** Always check if multiple API calls or other I/O operations can be run concurrently.

## 2025-05-14 - Pydantic Interference with Mocking
**Learning:** LangChain `RunnableSequence` objects behave as Pydantic models. Direct attribute patching (e.g., `mock.patch('object.invoke')`) may fail with `ValueError` if the attribute isn't a defined field because Pydantic validates attribute access.
**Action:** Patch the object itself with a `MagicMock` that has the desired method, or use a mock that doesn't trigger Pydantic validation.

## 2025-05-14 - Import-time side effects
**Learning:** Module-level calls that execute complex logic (like `run_rag_pipeline`) on import slow down testing and can cause unexpected behavior in production environments.
**Action:** Always wrap module-level execution code in `if __name__ == "__main__":` blocks.

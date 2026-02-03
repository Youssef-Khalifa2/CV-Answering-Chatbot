import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

# Mock components
def mock_extract_query_filters(query):
    time.sleep(1.0)  # Simulate 1s latency
    return {"min_experience": 0, "job_title_keyword": None}

class MockResponse:
    def __init__(self, content):
        self.content = content

def mock_invoke_rewriter(input_dict):
    time.sleep(1.0)  # Simulate 1s latency
    return MockResponse("rewritten query")

# Original sequential logic (for baseline)
def run_rag_pipeline_sequential(user_query):
    start = time.time()
    filters = mock_extract_query_filters(user_query)
    response_object = mock_invoke_rewriter({"input_query": user_query})
    end = time.time()
    return end - start

# New parallel logic
def run_rag_pipeline_parallel(user_query):
    start = time.time()
    with ThreadPoolExecutor() as executor:
        future_filters = executor.submit(mock_extract_query_filters, user_query)
        future_rewriter = executor.submit(mock_invoke_rewriter, {"input_query": user_query})

        filters = future_filters.result()
        response_object = future_rewriter.result()
    end = time.time()
    return end - start

if __name__ == "__main__":
    print("Benchmarking LLM Parallelization...")
    seq_time = run_rag_pipeline_sequential("test query")
    print(f"Sequential pre-search time: {seq_time:.2f}s")

    par_time = run_rag_pipeline_parallel("test query")
    print(f"Parallel pre-search time: {par_time:.2f}s")

    improvement = (seq_time - par_time) / seq_time * 100
    print(f"Improvement: {improvement:.1f}%")

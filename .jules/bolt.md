## 2025-01-24 - Model Initialization Bottleneck
**Learning:** Initializing large models (like FlashRank's Ranker) inside a request-handling function causes significant latency for every request due to model loading and session initialization overhead.
**Action:** Always initialize model instances at the module level (singleton pattern) so they are loaded once upon import and reused across all requests.

## 2025-01-24 - Module Import Side Effects
**Learning:** Top-level execution of long-running tasks or external API calls in a module (like a RAG pipeline test) blocks other modules from importing it quickly and can cause unintended side effects during app startup.
**Action:** Use `if __name__ == "__main__":` guards to isolate test or debug execution from the module's exportable functionality.

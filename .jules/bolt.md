## 2025-05-15 - FlashRank Ranker Re-initialization
**Learning:** Initializing the FlashRank `Ranker` inside a function causes a significant latency penalty (~700ms) on every call. Moving it to a singleton or module-level variable avoids this overhead for subsequent requests.
**Action:** Use a lazy-loading singleton pattern for heavy model initializations like `Ranker`.

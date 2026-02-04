from flashrank import Ranker, RerankRequest

# Global variable to hold the Ranker instance (singleton)
_ranker = None


def get_ranker():
    """Returns the Ranker instance, initializing it if it hasn't been yet."""
    global _ranker
    if _ranker is None:
        print("Initializing FlashRank Ranker...")
        # Initializing the Ranker model can take ~700ms or more.
        # By making it a singleton, we only pay this cost once.
        _ranker = Ranker()
    return _ranker


def rerank_chunks(query, chunks):
    """
    Reranks the retrieved chunks based on the query using FlashRank.
    """
    # Use the cached Ranker instance
    ranker = get_ranker()

    # 1. Map our custom keys to FlashRank's expected format
    passages = []
    for i, chunk in enumerate(chunks):
        passages.append({
            "id": i,
            "text": chunk.get('text_content', ""),  # Safety here too!
            "meta": chunk
        })
    rerank_request = RerankRequest(query=query, passages=passages)
    results = ranker.rerank(rerank_request)

    if not results:
        return []

    top_score = results[0]['score']

    final_results = []
    counter = 0
    for result in results:
        # 2. Dynamic Cut: Keep if it's within a close range of the winner
        # We can also keep a safety net (e.g., always keep top 3, then filter)
        if (counter < 3) or (result['score'] / top_score >= 0.8):
            final_results.append(result['meta'])
        counter += 1

    return final_results

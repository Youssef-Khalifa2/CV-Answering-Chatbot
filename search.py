from sentence_transformers import SentenceTransformer
import torch
import os
from dotenv import load_dotenv
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi 



model = SentenceTransformer("all-MiniLM-L6-v2")
vector_store = faiss.read_index("index.faiss")
all_chunks = json.load(open("cv_data.json", "r", encoding="utf-8"))

tokenized_corpus = [chunk['text_content'].split(" ") for chunk in all_chunks]
bm25 = BM25Okapi(tokenized_corpus)

def search(query, k=20):
    # 1. Vector Search
    vector_embedding = model.encode([query])
    # faiss.search returns (distances, indices)
    # We get the top k results from vector search
    vec_distances, vec_indices = vector_store.search(vector_embedding, k=k)
    
    # 2. BM25 Search
    tokenized_query = query.split(" ")
    # Get BM25 scores for all documents
    bm25_scores = bm25.get_scores(tokenized_query)
    # Get top k BM25 indices
    # argsort returns indices of sorted array (ascending), so we take last k and reverse
    bm25_indices = np.argsort(bm25_scores)[-k:][::-1]
    
    # 3. Combine Results using Reciprocal Rank Fusion (RRF)
    # RRF Score = 1 / (rank + constant)
    rrf_constant = 60
    combined_scores = {}
    # Process Vector Results
    for rank, idx in enumerate(vec_indices[0]):
        if idx == -1: continue # Faiss padding
        if idx not in combined_scores:
            combined_scores[idx] = 0
        combined_scores[idx] += 1 / (rank + rrf_constant)
    # Process BM25 Results
    for rank, idx in enumerate(bm25_indices):
        if idx not in combined_scores:
            combined_scores[idx] = 0
        combined_scores[idx] += 1 / (rank + rrf_constant)
    # 4. Sort and Format Results
    sorted_indices = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    
    results = []
    # Return top k hybrid results
    for idx, score in sorted_indices[:k]:
        # Add the score to the result for debugging/display if needed
        result_item = all_chunks[idx].copy()
        result_item['hybrid_score'] = score
        results.append(result_item)
        
    return results





    

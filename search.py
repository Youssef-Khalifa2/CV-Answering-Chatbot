from sentence_transformers import SentenceTransformer
import torch
import os
from dotenv import load_dotenv
import json
import numpy as np
import faiss
model = SentenceTransformer("all-MiniLM-L6-v2")
vector_store = faiss.read_index("index.faiss")
all_chunks = json.load(open("cv_data.json", "r", encoding="utf-8"))

def search(query):
    embeddings = model.encode([query])
    distances ,indexs = vector_store.search(embeddings, k=3)
    results = []
    for index in indexs[0]:
        results.append(all_chunks[index])
    return results

print(search("AI Engineer"))





    

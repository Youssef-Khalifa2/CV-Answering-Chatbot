import os
from LLMBasedChunking import run_llm_based_chunking
from embed_cvs import embed_cvs
from store_vectors import store_vectors

path_to_cvs = "CVs"
if not os.path.exists(path_to_cvs):
    os.makedirs(path_to_cvs)
    with open(os.path.join(path_to_cvs, "dummy_cv.pdf"), "w") as f:
        f.write("This is a dummy CV.")

chunks = run_llm_based_chunking(path_to_cvs)
if chunks:
    embeddings = embed_cvs(chunks)
    store_vectors()
else:
    print("No chunks were created, skipping embedding and storing vectors.")

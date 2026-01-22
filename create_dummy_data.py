import json
import numpy as np
import faiss

def create_dummy_data():
    """
    Creates dummy data files (cv_data.json, embeddings.npy, index.faiss)
    to allow the RAG pipeline to run without a real PDF processing pipeline.
    """
    # 1. Create dummy cv_data.json
    dummy_chunks = [
        {
            "source_file": "dummy_cv_1.pdf",
            "section_title": "Experience",
            "text_content": "Led a team of engineers to develop a computer vision model for object detection.",
            "full_name": "Jane Doe",
            "current_job_title": "Senior Software Engineer",
            "years_of_experience": 8,
            "skills_list": ["Python", "Computer Vision", "PyTorch"],
            "education_summary": "M.S. in Computer Science",
            "key_projects": ["Object Detection Pipeline"]
        },
        {
            "source_file": "dummy_cv_2.pdf",
            "section_title": "Skills",
            "text_content": "Experienced with natural language processing and building RAG pipelines.",
            "full_name": "John Smith",
            "current_job_title": "AI Researcher",
            "years_of_experience": 4,
            "skills_list": ["Python", "NLP", "LangChain"],
            "education_summary": "Ph.D. in Artificial Intelligence",
            "key_projects": ["CV Answering Chatbot"]
        }
    ]
    with open("cv_data.json", "w", encoding="utf-8") as f:
        json.dump(dummy_chunks, f, indent=4)
    print("Created dummy cv_data.json")

    # 2. Create dummy embeddings.npy
    # all-MiniLM-L6-v2 model has an embedding dimension of 384
    embedding_dim = 384
    num_chunks = len(dummy_chunks)
    dummy_embeddings = np.random.rand(num_chunks, embedding_dim).astype('float32')
    np.save("embeddings.npy", dummy_embeddings)
    print(f"Created dummy embeddings.npy with shape {dummy_embeddings.shape}")

    # 3. Create dummy index.faiss
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(dummy_embeddings)
    faiss.write_index(index, "index.faiss")
    print("Created dummy index.faiss")

if __name__ == "__main__":
    create_dummy_data()

# CV Answering Chatbot (RAG Pipeline)

A sophisticated RAG (Retrieval Augmented Generation) system designed to help HR professionals and Recruiters query candidate CVs intelligently. It goes beyond simple vector search by implementing **Hybrid Search**, **Metadata Filtering**, and **Reranking** to ensure high precision and relevance.

## 🚀 Key Features

*   **Hybrid Search**: Combines **Vector Search** (Semantic understanding) and **BM25** (Keyword precision) using **Reciprocal Rank Fusion (RRF)**. This ensures that queries for specific certifications (e.g., "CISSP") or tools are not lost in semantic approximation.
*   **Metadata Filtering (Pre-Filtering)**: Uses an LLM to extract structured constraints (e.g., "more than 5 years experience") from natural language queries and filters candidates *before* ranking.
*   **Intelligent Reranking**: Utilizes **FlashRank** to re-score the top retrieved results, ensuring the most relevant candidates are presented to the LLM.
*   **LLM-Based Chunking**: Parses CVs (PDFs) into semantic sections (Skills, Experience, Projects) using an LLM for better context preservation compared to fixed-size chunking.
*   **Streamlit UI**: A clean, chat-based interface for interacting with the system.

## 🛠️ Tech Stack

*   **LLM**: Mistral (via API)
*   **Embeddings**: `all-MiniLM-L6-v2` (Sentence Transformers)
*   **Vector Store**: FAISS
*   **Keyword Search**: `rank_bm25`
*   **Reranking**: `FlashRank`
*   **Framework**: LangChain
*   **UI**: Streamlit
*   **PDF Processing**: `pdfplumber`

## 📦 Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Youssef-Khalifa2/CV-Answering-Chatbot.git
    cd CV-Answering-Chatbot
    ```

2.  **Create and activate a virtual environment**:
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r reqs.txt
    ```

4.  **Set up Environment Variables**:
    Create a `.env` file in the root directory and add your API key:
    ```env
    MISTRAL_API_KEY=your_mistral_api_key_here
    ```

## 🏃‍♂️ Usage

1.  **Prepare Data**:
    Place your candidate CVs (PDF format) in a folder (e.g., `CVs/`).
    Run the chunking script (if you have a separate script for ingestion, otherwise ensure `cv_data.json` and `index.faiss` are generated).

2.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

3.  **Interact**:
    *   Open your browser at `http://localhost:8501`.
    *   Ask questions like:
        *   "Find me a Python developer with 3+ years of experience."
        *   "Who has experience with Computer Vision?"
        *   "List candidates with PMP certification."

## 🧠 How It Works

1.  **Query Processing**: The user's query is analyzed to extract metadata filters (e.g., experience > 5 years).
2.  **Hybrid Retrieval**:
    *   **Vector Search**: Finds semantically similar documents.
    *   **BM25**: Finds exact keyword matches.
    *   **RRF**: Fuses the two lists to get the best of both worlds.
3.  **Filtering**: Candidates not matching the extracted metadata criteria are filtered out.
4.  **Reranking**: The top results are re-scored using a cross-encoder (FlashRank) for fine-grained relevance.
5.  **Generation**: The relevant context is passed to the LLM to generate a natural language answer.

# Multi-CV RAG Pipeline with LLM-Based Chunking — Project Plan

## 1. Overview
Build a Retrieval-Augmented Generation (RAG) system that ingests multiple CVs, extracts structured metadata, intelligently chunks content using an LLM, stores embeddings in a local vector database, and answers questions about candidate skills, experience, and profiles.

**Goals:**
*   **Zero-cost implementation** (where possible)
*   **High-quality retrieval**
*   **LLM-based semantic chunking** (superior to simple character/token splitting)

## 2. System Architecture

### 2.1 Components
*   **Document Loader**: Convert PDF CVs to raw text.
*   **Text Cleaning**: Basic normalization (whitespace, special characters).
*   **LLM-Based Chunking**: Use a local/open LLM to segment text into semantic units.
*   **Metadata Extraction**: Extract global CV info (Name, Skills, Experience) to attach to every chunk.
*   **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (Efficient & Free).
*   **Vector Store**: FAISS (Local & Fast).
*   **RAG Retriever**: Top-k similarity search based on query embeddings.
*   **LLM Answer Generator**: Local LLM (e.g., Llama 3, Mistral) or GPT-4o-mini for final synthesis.

### 2.2 Data Flow
1.  **Load CV** -> Extract raw text.
2.  **Metadata Extraction** -> Identify Candidate Name, Years of Exp, Top Skills.
3.  **LLM Chunking** -> Split text into meaning-preserving sections (Experience blocks, Education, etc.).
4.  **Enrichment** -> Attach metadata to *each* chunk.
5.  **Embedding** -> Vectorize chunks.
6.  **Indexing** -> Insert vectors + metadata into FAISS.
7.  **Query** -> Retrieve relevant chunks -> LLM synthesizes answer.

## 3. LLM-Based Chunking Strategy

### 3.1 Why LLM Chunking?
Standard fixed-size chunkers fail on CVs because:
*   Formats vary wildly (columns, sidebars).
*   Bullet points and paragraphs are mixed.
*   Unrelated sections (e.g., "Interests" vs "Work History") may be adjacent in raw text.

**LLM Chunking ensures:**
*   **Semantic Boundaries**: Chunks end where the topic ends.
*   **Logical Grouping**: Experience sections stay together; Education blocks are isolated.
*   **Context Preservation**: Headers are associated with their content.

### 3.2 Chunking Prompt Template
The LLM will process the CV text and output a JSON list.

**System Prompt:**
> You are a document segmentation assistant.
> Input: Raw CV text.
> Task: Break the CV into clean, meaningful chunks.
>
> Rules:
> - Each chunk must represent one coherent section or topic (e.g., a specific job role, a project, education).
> - Target ~250–350 tokens per chunk, but prioritize semantic completeness.
> - Keep all factual details intact.
> - Maintain the original order of information.
> - Output a JSON list of objects with `chunk_id`, `title`, and `text`.

## 4. Metadata Extraction
Extract global metadata once per CV to enrich retrieval context.

**Fields:**
*   Full Name
*   Current Job Title
*   Total Years of Experience
*   Skills List (Array)
*   Education Summary
*   Key Projects

*Note: This metadata is attached to every chunk from the CV, allowing queries like "Find candidates with > 5 years experience" to filter effectively.*

## 5. Embedding & Vector Store
*   **Model**: `sentence-transformers/all-MiniLM-L6-v2`
    *   *Reason*: Lightweight, fast, and good enough for semantic search on English text.
*   **Store**: FAISS
    *   **Structure**: Store the Embedding Vector alongside the JSON payload (Text Chunk + Metadata).
    *   **Index Type**: `IndexFlatIP` (Inner Product) for cosine similarity (normalized vectors).

## 6. Query Pipeline
**User Query:** "Who has experience with Kubernetes?"

1.  **Embed Query**: Convert question to vector.
2.  **Retrieve**: Fetch top-k chunks from FAISS.
3.  **Synthesize**: Pass chunks to LLM.
    *   *Constraint*: "Answer based ONLY on the provided context."
4.  **Output**:
    *   Candidate Name
    *   Evidence (Specific job or project)
    *   Summary of match

## 7. Evaluation Metrics
*   **Chunk Quality**: Are chunks coherent? Do they cut off mid-sentence?
*   **Retrieval Relevance**: Did we find the right candidate for a specific skill?
*   **Hallucination Rate**: Did the LLM invent skills not in the CV?
*   **Cross-Document Isolation**: Ensure data from Candidate A doesn't bleed into Candidate B's answer.

## 8. Folder Structure
```
project/
├── data/
│   ├── raw_cvs/          # PDF inputs
│   ├── processed/        # JSON intermediate files
├── src/
│   ├── load.py           # PDF -> Text
│   ├── chunk_llm.py      # Text -> Semantic Chunks (LLM)
│   ├── metadata.py       # Text -> Metadata (LLM)
│   ├── embed.py          # Chunks -> Vectors
│   ├── faiss_store.py    # Vector Database Management
│   ├── rag_query.py      # Retrieval & Answer Generation
│   └── utils.py
├── notebooks/
│   └── demo.ipynb        # Prototyping
└── README.md
```

## 9. Stretch Features
*   **CV Ranking Engine**: Score candidates against a job description.
*   **Comparison Agent**: "Compare Candidate A and B on leadership experience."
*   **UI**: Streamlit dashboard for recruiters.

---

# Project Review & Risk Assessment

### Strengths
*   **High Precision**: LLM-based chunking significantly outperforms naive splitting for structured documents like CVs.
*   **Scalable Architecture**: FAISS + Sentence Transformers is a production-grade, scalable foundation.
*   **Rich Context**: Extracting global metadata (Years of Exp, Name) and attaching it to chunks solves the "lost context" problem in RAG (where a chunk says "I led the team" but doesn't know *who* "I" is).

### Risks & Mitigations
1.  **Latency (High Risk)**:
    *   *Issue*: Using an LLM to chunk every CV is slow and expensive compared to regex/recursive splitters.
    *   *Mitigation*: Process CVs asynchronously (batch processing). Cache the processed chunks so re-indexing is fast.
2.  **Context Window Limits**:
    *   *Issue*: Passing a full CV to a local LLM for chunking might exceed context limits if the CV is very long (10+ pages).
    *   *Mitigation*: Implement a sliding window or page-by-page processing for the chunking step if CVs are massive.
3.  **Cost**:
    *   *Issue*: If using GPT-4o-mini, costs scale with the number of CVs.
    *   *Mitigation*: Use a quantized local model (e.g., Llama-3-8B-Instruct) for the chunking and extraction steps to keep it zero-cost.
4.  **Metadata Accuracy**:
    *   *Issue*: LLMs can hallucinate years of experience or misinterpret dates.
    *   *Mitigation*: Add a validation step or use regex-based fallbacks for strict numerical data like dates.

### Recommendations
*   **Start with Local LLMs**: For the "Zero-cost" goal, prioritize getting `Ollama` or `Llama.cpp` running for the chunking/extraction steps.
*   **Hybrid Search**: Consider adding keyword search (BM25) alongside vector search. CVs often contain specific keywords (e.g., "C++", "AWS") where exact match is better than semantic similarity.
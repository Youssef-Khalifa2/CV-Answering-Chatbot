import ragas
import json 
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.testset.generator import TestsetGenerator
from ragas.testset.evolutions import simple, reasoning, multi_context
all_chunks = json.load(open("cv_data.json", "r", encoding="utf-8")) 

def load_documents():
    documents = []
    for chunk in all_chunks:
        documents.append(Document(page_content=chunk['text_content'], metadata=chunk))
    return documents

def generate_testset():
    documents = load_documents()
    testset_generator = TestsetGenerator(
        documents=documents,
        llm=llm,
        embeddings=HuggingFaceEmbeddings(),
        testset_size=10,
        testset_type="simple",
        testset_evolution=simple,
    )
    testset = testset_generator.generate_testset()
    return testset

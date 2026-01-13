from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import os
from openai import OpenAI
from dotenv import load_dotenv
from search import search
from rerank import rerank_chunks
import json
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field, conint
load_dotenv()

# ⚡ Bolt Optimization: Combine query rewriting and filter extraction into a single LLM call.
# This reduces the number of network requests from two to one at the start of the pipeline.
class RewrittenQueryAndFilters(BaseModel):
    rewritten_query: str = Field(description="A rewritten, more specific query suitable for semantic search.")
    min_experience: conint(ge=0) = Field(description="Minimum years of experience required. 0 if not specified.")
    job_title_keyword: str = Field(None, description="Specific job title keyword if mentioned (e.g. 'Manager', 'Intern').")

# Initialize the LLM
llm = ChatOpenAI(
    model="mistral-small-latest",
    temperature=0,
    api_key=os.environ["MISTRAL_API_KEY"],
    base_url="https://api.mistral.ai/v1"
)

system_template = """You are a helpful HR assistant capable of answering questions about candidate CVs.
Use the following pieces of retrieved context to answer the question.
If the answer is not in the context, say "I do not have that information." 
Do not try to make up an answer.

Context:
{context}

Question:
{question}
"""

# ⚡ Bolt Optimization: This new template combines query rewriting and filter extraction.
query_analysis_template = """
You are an expert CV screening assistant. Your goal is to analyze a user's query and prepare it for a semantic search system.

You must perform two tasks:
1.  **Rewrite the query**: Make it more specific and descriptive for a vector database search. For example, "who knows python" should become "candidates with python experience".
2.  **Extract filters**: Pull out structured search criteria from the query.

Return a JSON object with the following keys:
- "rewritten_query": A string with the optimized query.
- "min_experience": An integer for the minimum years of experience (e.g., 5 for "more than 5 years", 0 if not mentioned).
- "job_title_keyword": A string for any specific job title mentioned (e.g., "Manager", null if not mentioned).

User Query: {input_query}
"""


sys_prompt_template = PromptTemplate.from_template(system_template)
query_analysis_prompt_template = PromptTemplate.from_template(query_analysis_template)

sys_prompt_chain = sys_prompt_template | llm
# ⚡ Bolt Optimization: This single chain now handles both query rewriting and filter extraction.
query_analysis_chain = query_analysis_prompt_template | llm | JsonOutputParser(pydantic_object=RewrittenQueryAndFilters)

def format_chunk(chunk):
    return (
        f"Name: {chunk.get('full_name', 'Unknown')}\n"
        f"Job Title: {chunk.get('current_job_title', 'Unknown')}\n"
        f"Experience: {chunk.get('years_of_experience', 'Unknown')}\n"
        f"Content: {chunk.get('text_content', '')}\n"
    )


def generate_answer(context, question):
    # Join the formatted strings
    clean_context = "\n---\n".join([format_chunk(c) for c in context])
    return sys_prompt_chain.invoke({"context": clean_context, "question": question})

def run_rag_pipeline(user_query):
    # ⚡ Bolt Optimization: A single LLM call now rewrites the query and extracts filters.
    # This is faster than the previous two-call approach.
    try:
        query_analysis_result = query_analysis_chain.invoke({"input_query": user_query})
        rewritten_query = query_analysis_result['rewritten_query']
        filters = {
            "min_experience": query_analysis_result['min_experience'],
            "job_title_keyword": query_analysis_result['job_title_keyword']
        }
    except Exception as e:
        # Fallback to defaults if the LLM call fails or returns an unexpected format
        print(f"Query analysis failed, falling back to defaults. Error: {e}")
        rewritten_query = user_query
        filters = {"min_experience": 0, "job_title_keyword": None}

    print(f"Rewritten Query: {rewritten_query}")  # Debugging
    print(f"Extracted Filters: {filters}")      # Debugging

    results = search(rewritten_query, filters=filters)

    results = rerank_chunks(rewritten_query, results)

    answer = generate_answer(results, rewritten_query)
    
    return {
        "answer": answer.content,
        "contexts": [format_chunk(c) for c in results] 
    }

print(run_rag_pipeline("Give me names , current years of experience and job title of candidates that has experience with Computer Vision?"))
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import os
from openai import OpenAI
from dotenv import load_dotenv
from search import search
load_dotenv()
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

input_query_rewriter_template = """You are a Rag Query Rewriter that rewrites the input query to be more specific and relevant to the context.
the context is CVs of candidates that have different skills and experiences and are even sometimes in different fields , 
the chunks are set up to be of different sections of each candidate email and all chunks has the metadata like the name and experience of the user,

Input Query:
{input_query}

Rewritten Query:
"""

sys_prompt_template = PromptTemplate.from_template(system_template)
input_query_rewriter_template = PromptTemplate.from_template(input_query_rewriter_template)

sys_prompt_chain = sys_prompt_template | llm
input_query_rewriter_chain = input_query_rewriter_template | llm

def generate_answer(context, question):
    clean_context = "\n".join(chunk['text_content'] for chunk in context)
    
    return sys_prompt_chain.invoke({"context": clean_context, "question": question})

def run_rag_pipeline(user_query):
    rewritten_query = input_query_rewriter_chain.invoke({"input_query": user_query})
    results = search(rewritten_query)
    answer = generate_answer(results, rewritten_query)
    return answer

user_query = input("Enter your query: ")
print(run_rag_pipeline(user_query))

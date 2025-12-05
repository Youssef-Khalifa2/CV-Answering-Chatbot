from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationSummaryBufferMemory
import os
from dotenv import load_dotenv
from search import search
from rerank import rerank_chunks

load_dotenv()

class RAGChatbot:
    def __init__(self):
        # 1. Initialize the Brain (Mistral)
        self.llm = ChatOpenAI(
            model="mistral-small-latest",
            temperature=0,
            api_key=os.environ["MISTRAL_API_KEY"],
            base_url="https://api.mistral.ai/v1"
        )
        
        # 2. Initialize Memory (Auto-Compacting)
        # It keeps recent messages but summarizes old ones to save tokens.
        self.memory = ConversationSummaryBufferMemory(
            llm=self.llm,
            max_token_limit=250, # Summarize after 1000 tokens
            return_messages=False # Return as string for our simple prompts
        )
        
        # 3. Define the Chains
        self.setup_chains()

    def setup_chains(self):
        # --- Chain A: The Rewriter (Now with History!) ---
        rewriter_template = """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.
        
        Chat History:
        {chat_history}
        
        Follow Up Input: {input_query}
        Standalone Question:"""
        
        rewriter_prompt = PromptTemplate.from_template(rewriter_template)
        self.rewriter_chain = rewriter_prompt | self.llm

        # --- Chain B: The Answerer ---
        answer_template = """You are a helpful HR assistant capable of answering questions about candidate CVs.
        Use the following pieces of retrieved context to answer the question.
        If the answer is not in the context, say "I do not have that information."
        
        Context:
        {context}
        
        Question:
        {question}
        """
        answer_prompt = PromptTemplate.from_template(answer_template)
        self.answer_chain = answer_prompt | self.llm

    def format_chunk(self, chunk):
        return (
            f"Name: {chunk.get('full_name', 'Unknown')}\n"
            f"Job Title: {chunk.get('current_job_title', 'Unknown')}\n"
            f"Experience: {chunk.get('years_of_experience', 'Unknown')}\n"
            f"Content: {chunk.get('text_content', '')}\n"
        )

    def chat(self, user_query):
        # 1. Load History
        # We get the summary of the past conversation
        history = self.memory.load_memory_variables({})['history']
        
        # 2. Rewrite Query (Using History)
        # If user says "his email", history tells us "he" is Youssef.
        rewritten_response = self.rewriter_chain.invoke({
            "chat_history": history, 
            "input_query": user_query
        })
        rewritten_query = rewritten_response.content
        print(f"DEBUG: Rewritten Query: {rewritten_query}")

        # 3. Search & Rerank (The usual pipeline)
        results = search(rewritten_query)
        results = rerank_chunks(rewritten_query, results)
        
        # 4. Generate Answer
        clean_context = "\n---\n".join([self.format_chunk(c) for c in results])
        answer_response = self.answer_chain.invoke({
            "context": clean_context, 
            "question": rewritten_query
        })
        answer_text = answer_response.content
        
        # 5. Save to Memory (The critical step!)
        self.memory.save_context({"input": user_query}, {"output": answer_text})
        
        return {
            "answer": answer_text,
            "contexts": [self.format_chunk(c) for c in results]
        }
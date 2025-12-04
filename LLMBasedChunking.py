from pydantic import BaseModel, Field
from typing import List
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.environ["MISTRAL_API_KEY"],
    base_url="https://api.mistral.ai/v1"
)

client.chat.completions.create(
    model="mistral-small-latest",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ]
)

class CVChunk(BaseModel):
    """Represents a single semantic section of a CV."""
    
    section_title: str = Field(..., description="The topic or header of this section (e.g., 'Work Experience', 'Skills').")
    text_content : str = Field(..., description="The text content of this section.")

   
class CVChunkList(BaseModel):
    """Container for the list of CV chunks."""
    
    chunks: List[CVChunk] = Field(..., description="A list of all the semantic sections extracted from the CV.")


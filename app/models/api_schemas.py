from pydantic import BaseModel, Field
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=5, description="The compliance question to ask.")
    
class Source(BaseModel):
    text: str
    source_id: Optional[str] = "unknown"

class QueryResponse(BaseModel):
    answer: str
    sources: List[str] = Field(description="The exact context chunks used to generate the answer.")
    latency_seconds: float = 0.0
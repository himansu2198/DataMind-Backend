from pydantic import BaseModel
from typing import Any, Optional, List

class QueryRequest(BaseModel):
    query: str  # Natural language query from user

class InsightRequest(BaseModel):
    query: str          # Original user question
    result: Any         # DataFrame result as JSON

class QueryResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    columns: Optional[List[str]] = None
    chart_type: Optional[str] = None  # bar, line, pie
    error: Optional[str] = None

class InsightResponse(BaseModel):
    success: bool
    insight: Optional[str] = None
    error: Optional[str] = None
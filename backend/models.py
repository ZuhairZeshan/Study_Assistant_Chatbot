from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    """Client -> API payload"""
    session_id: str
    message: str

class StudyAssistantOutput(BaseModel):
    """Structured answer schema the LLM should follow."""
    answer: str = Field(..., description="Helpful, concise explanation or guidance.")
    key_points: List[str] = Field(default_factory=list, description="Main ideas as bullets.")
    todos: List[str] = Field(default_factory=list, description="Actionable study tasks.")
    sources: List[str] = Field(default_factory=list, description="Links or citations if any.")

class ChatResponse(BaseModel):
    """API -> Client payload"""
    message: str
    structured: StudyAssistantOutput

# ----- History models -----
class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str

class HistoryResponse(BaseModel):
    session_id: str
    messages: List[ChatMessage]

# ----- Session list/CRUD -----
class SessionMeta(BaseModel):
    id: str
    title: str
    updated_at: str

class SessionCreate(BaseModel):
    title: Optional[str] = None

class SessionUpdate(BaseModel):
    title: str

class SessionsResponse(BaseModel):
    sessions: List[SessionMeta]

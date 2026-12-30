import uuid

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    effective_date: str | None = None
    audience: str = "customer"
    source_url: str | None = None


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    snippet: str


class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    message: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)
    needs_human: bool = False
    pending_action: dict | None = None
    trace_id: str
    insufficient_evidence: bool = False
    state: str = "idle"


class PendingAction(BaseModel):
    action_id: str
    tool_name: str
    arguments: dict
    summary: str
    created_at: str


class ConfirmRequest(BaseModel):
    session_id: str
    action_id: str
    approve: bool = True

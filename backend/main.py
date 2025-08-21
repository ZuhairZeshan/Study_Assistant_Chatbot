import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from dotenv import load_dotenv

from .models import (
    ChatRequest, ChatResponse, StudyAssistantOutput,
    HistoryResponse, ChatMessage,
    SessionMeta, SessionsResponse, SessionCreate, SessionUpdate,
)
from .chain import run_chain, _SESSIONS
from .memory_store import (
    load_session, clear_session,
    list_sessions, create_session, rename_session, delete_session,
    ensure_session_meta,
)

load_dotenv()

app = FastAPI(title="Study Assistant (LangChain + Ollama)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health():
    return {"ok": True}

# ---- sessions list/CRUD ----
@app.get("/api/sessions", response_model=SessionsResponse)
def get_sessions():
    return SessionsResponse(sessions=[SessionMeta(**r) for r in list_sessions()])

@app.post("/api/sessions", response_model=SessionMeta)
def new_session(payload: SessionCreate):
    meta = create_session(payload.title)
    return SessionMeta(**meta)

@app.patch("/api/sessions/{session_id}", response_model=SessionMeta)
def update_session(session_id: str, payload: SessionUpdate):
    meta = rename_session(session_id, payload.title)
    return SessionMeta(**meta)

@app.delete("/api/sessions/{session_id}")
def remove_session(session_id: str):
    delete_session(session_id)
    if session_id in _SESSIONS:
        del _SESSIONS[session_id]
    return {"ok": True}

# ---- history (per session) ----
@app.get("/api/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str):
    recs = load_session(session_id)
    msgs = [ChatMessage(role=r.get("role","user"), content=r.get("content","")) for r in recs]
    return HistoryResponse(session_id=session_id, messages=msgs)

@app.delete("/api/history/{session_id}")
def delete_history(session_id: str):
    clear_session(session_id)
    if session_id in _SESSIONS:
        del _SESSIONS[session_id]
    return {"ok": True}

# ---- chat ----
@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        result: StudyAssistantOutput = run_chain(req.session_id, req.message)
        # Ensure the session is in the index (use first user message as title if new)
        ensure_session_meta(req.session_id, first_user_message=req.message)
        return ChatResponse(message=result.answer, structured=result)
    except ValidationError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

# ---- mount static LAST ----
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

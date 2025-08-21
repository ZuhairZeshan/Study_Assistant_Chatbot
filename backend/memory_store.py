# backend/memory_store.py
import os, json, uuid
from datetime import datetime, timezone
from typing import List, Dict, Optional

BASE_DIR = os.path.dirname(__file__)
SESSIONS_DIR = os.path.join(BASE_DIR, "..", "data", "sessions")
os.makedirs(SESSIONS_DIR, exist_ok=True)

INDEX_PATH = os.path.join(SESSIONS_DIR, "_index.json")

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _read_json(path: str, default):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default

def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _session_path(session_id: str) -> str:
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
    return os.path.join(SESSIONS_DIR, f"{safe}.json")

# ---------- per-session messages ----------
def load_session(session_id: str) -> List[Dict]:
    """Return a list of dicts: [{role, content}, ...]."""
    return _read_json(_session_path(session_id), default=[])

def save_session(session_id: str, messages: List[Dict]) -> None:
    _write_json(_session_path(session_id), messages)

def clear_session(session_id: str) -> None:
    p = _session_path(session_id)
    try:
        if os.path.exists(p):
            os.remove(p)
    except Exception:
        pass

# ---------- session index (metadata) ----------
def _load_index() -> List[Dict]:
    return _read_json(INDEX_PATH, default=[])

def _save_index(rows: List[Dict]) -> None:
    _write_json(INDEX_PATH, rows)

def list_sessions() -> List[Dict]:
    """Return [{id, title, updated_at}], sorted by updated_at desc."""
    rows = _load_index()
    rows.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
    return rows

def _find(rows: List[Dict], sid: str) -> Optional[Dict]:
    for r in rows:
        if r.get("id") == sid:
            return r
    return None

def create_session(title: Optional[str] = None) -> Dict:
    sid = uuid.uuid4().hex
    save_session(sid, [])
    rows = _load_index()
    meta = {"id": sid, "title": title or "New chat", "updated_at": _now_iso()}
    rows.append(meta)
    _save_index(rows)
    return meta

def rename_session(session_id: str, title: str) -> Dict:
    rows = _load_index()
    row = _find(rows, session_id)
    if not row:
        # create if missing
        row = {"id": session_id, "title": title or "New chat", "updated_at": _now_iso()}
        rows.append(row)
    else:
        row["title"] = title or "New chat"
        row["updated_at"] = _now_iso()
    _save_index(rows)
    return row

def ensure_session_meta(session_id: str, first_user_message: Optional[str] = None) -> Dict:
    """Add/update session in index. If it's the 1st message, use it as title."""
    rows = _load_index()
    row = _find(rows, session_id)
    if not row:
        title = (first_user_message or "New chat").strip()
        if len(title) > 40:
            title = title[:40] + "…"
        row = {"id": session_id, "title": title, "updated_at": _now_iso()}
        rows.append(row)
    else:
        row["updated_at"] = _now_iso()
    _save_index(rows)
    return row

def delete_session(session_id: str) -> None:
    clear_session(session_id)
    rows = _load_index()
    rows = [r for r in rows if r.get("id") != session_id]
    _save_index(rows)

from __future__ import annotations
import os, json, re
from typing import Dict, Optional, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from langchain.memory import ConversationBufferWindowMemory

from .models import StudyAssistantOutput
from .memory_store import load_session, save_session

# --------- Config ---------
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
# Alternative (a bit larger, still CPU OK): "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.1"))

# cap CPU threads so your laptop stays cool
try:
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "4")))
except Exception:
    pass

# --------- Memory (same API as before) ---------
_SESSIONS: Dict[str, ConversationBufferWindowMemory] = {}
_PRELOADED: Dict[str, bool] = {}

def get_memory(session_id: str) -> ConversationBufferWindowMemory:
    mem = _SESSIONS.get(session_id)
    if not mem:
        mem = ConversationBufferWindowMemory(k=6, memory_key="history", return_messages=True)
        _SESSIONS[session_id] = mem

    if not _PRELOADED.get(session_id):
        for rec in load_session(session_id):
            role = rec.get("role"); content = rec.get("content", "")
            if role == "user":
                mem.chat_memory.add_user_message(content)
            elif role == "assistant":
                mem.chat_memory.add_ai_message(content)
        _PRELOADED[session_id] = True
    return mem

# --------- Load HF model (once) ---------
# Qwen chat template needs trust_remote_code=True
_TOKENIZER = AutoTokenizer.from_pretrained(HF_MODEL_ID, trust_remote_code=True)
_MODEL = AutoModelForCausalLM.from_pretrained(
    HF_MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.float32,   # CPU
    device_map="cpu",
)
_MODEL.eval()

# --------- Prompt pieces ---------
SYSTEM_PROMPT = (
    "You are StudyBuddy, a friendly study assistant. "
    "Explain clearly with simple words, be concise, and avoid hallucinations."
)

# JSON schema we expect back
SCHEMA = {
  "type": "object",
  "properties": {
    "answer":     { "type": "string", "description": "Concise explanation (3–6 sentences)." },
    "key_points": { "type": "array", "items": { "type": "string" } },
    "todos":      { "type": "array", "items": { "type": "string" } },
    "sources":    { "type": "array", "items": { "type": "string" } }
  },
  "required": ["answer", "key_points", "todos", "sources"],
  "additionalProperties": False
}

INSTRUCTIONS = (
  "Return ONLY a JSON object that conforms to the JSON Schema. "
  "No commentary before or after the JSON. "
  "For the 'answer' field, write GitHub-flavored Markdown with short paragraphs "
  "(blank line between paragraphs) and bullet/numbered lists when helpful. "
  "Use '-' for bullets and '1.' for numbered steps. Do not include fenced code blocks. "
  "If you don't know reliable sources, return an empty list for 'sources'. "
  "Provide 3–5 'key_points' and 2–4 'todos'."
)


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]

def _coerce_struct(obj: dict) -> StudyAssistantOutput:
    """Ensure all fields exist and have reasonable defaults."""
    answer = str(obj.get("answer", "")).strip()
    key_points = list(obj.get("key_points") or [])
    todos = list(obj.get("todos") or [])
    sources = list(obj.get("sources") or [])

    if len(key_points) < 3 and answer:
        for s in _sentences(answer):
            if s not in key_points:
                key_points.append(s)
            if len(key_points) >= 3:
                break

    if len(todos) < 2:
        defaults = [
            "Summarize the concept in your own words (3–4 sentences).",
            "Create 5 flashcards for key terms and definitions.",
            "Practice 2 example questions related to this topic."
        ]
        for t in defaults:
            if t not in todos:
                todos.append(t)
            if len(todos) >= 3:
                break

    return StudyAssistantOutput(
        answer=answer or "Here’s a brief explanation.",
        key_points=key_points[:6],
        todos=todos[:6],
        sources=sources[:6],
    )

def _hf_generate_json(messages: List[dict]) -> str:
    """
    Use the model's chat template; return raw generated text (expected JSON).
    messages: list of {"role": "system"/"user"/"assistant", "content": "..."}
    """
    tok = _TOKENIZER
    # Use chat template if available; otherwise make a simple fallback prompt
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # very simple fallback
        parts = []
        for m in messages:
            parts.append(f"{m['role'].upper()}: {m['content']}")
        parts.append("ASSISTANT:")
        prompt = "\n\n".join(parts)

    inputs = tok(prompt, return_tensors="pt")
    inputs = {k: v.to(_MODEL.device) for k, v in inputs.items()}

    with torch.no_grad():
        out = _MODEL.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=bool(TEMPERATURE and TEMPERATURE > 0.0),
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            eos_token_id=tok.eos_token_id,
        )

    # only the newly generated tokens (not the prompt)
    gen_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tok.decode(gen_tokens, skip_special_tokens=True).strip()
    return text

def _fallback_output(message: str) -> StudyAssistantOutput:
    sents = _sentences(message)
    return StudyAssistantOutput(
        answer=message.strip() or "I'm not sure. Try rephrasing your question.",
        key_points=sents[:4] if sents else [],
        todos=[
            "Summarize the concept in your own words (3–4 sentences).",
            "Create 5 flashcards for key terms and definitions.",
            "Practice 2 example questions related to this topic."
        ],
        sources=[]
    )

def run_chain(session_id: str, user_message: str) -> StudyAssistantOutput:
    # 1) hydrate memory (last turns are fed to the model)
    memory = get_memory(session_id)
    history_msgs = memory.load_memory_variables({}).get("history", [])

    # Convert LangChain messages to HF-style messages
    messages: List[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "system", "content": "JSON Schema:\n" + json.dumps(SCHEMA, ensure_ascii=False, indent=2)},
    ]
    for m in history_msgs:
        # m.type can be "human"/"ai"
        role = "user" if getattr(m, "type", "") in ("human", "user") else "assistant"
        messages.append({"role": role, "content": m.content})
    messages.append({"role": "user", "content": user_message})

    # 2) generate (expected JSON)
    try:
        raw = _hf_generate_json(messages)
    except Exception as e:
        # Return a friendly structured answer & persist the turn
        result = _fallback_output(f"I couldn't run the local HF model ({HF_MODEL_ID}): {e}")
        prev = load_session(session_id)
        prev.extend([{"role":"user","content":user_message},{"role":"assistant","content":result.answer}])
        save_session(session_id, prev)
        memory.chat_memory.add_user_message(user_message)
        memory.chat_memory.add_ai_message(result.answer)
        return result

    # 3) strict parse -> coerce to schema
    try:
        obj = json.loads(raw)
        result = _coerce_struct(obj)
    except Exception:
        # if the model still returned text around JSON, try to extract { ... }
        start = raw.find("{"); end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                obj = json.loads(raw[start:end+1])
                result = _coerce_struct(obj)
            except Exception:
                result = _fallback_output(raw)
        else:
            result = _fallback_output(raw)

    # 4) Save to memory & disk
    memory.chat_memory.add_user_message(user_message)
    memory.chat_memory.add_ai_message(result.answer)

    prev = load_session(session_id)
    prev.extend([{"role":"user","content":user_message},
                 {"role":"assistant","content":result.answer}])
    save_session(session_id, prev)

    return result

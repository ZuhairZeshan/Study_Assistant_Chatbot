const API_BASE = ""; // same origin

// DOM
const messagesEl = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("user-input");
const keyPointsEl = document.getElementById("key-points");
const todosEl = document.getElementById("todos");
const sourcesEl = document.getElementById("sources");
const sessionsUl = document.getElementById("sessions");
const newChatBtn = document.getElementById("new-chat");

// ---------- util: API ----------
async function api(path, opts = {}) {
  const res = await fetch(`${API_BASE}${path}`, opts);
  let data = null; try { data = await res.json(); } catch {}
  if (!res.ok) throw new Error((data && (data.detail || data.message)) || res.statusText);
  return data;
}

// ---------- session helpers ----------
function currentSessionId() { return localStorage.getItem("study_session_id"); }
function setCurrentSessionId(sid) { localStorage.setItem("study_session_id", sid); }

// ---------- Markdown renderer (safe, small) ----------
function escapeHtml(s) {
  return s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
}
function linkify(s) {
  const urlRe = /\b(https?:\/\/[^\s<>()]+)\b/g;
  return s.replace(urlRe, (m) => `<a href="${m}" target="_blank" rel="noopener">${m}</a>`);
}
function inlineMarkdown(s) {
  // bold **text** and `code`
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  return s;
}
function mdToHtml(md) {
  // 1) escape everything, then allow our minimal markdown
  const raw = escapeHtml(md || "");
  const lines = raw.split(/\r?\n/);

  let html = "";
  let inUl = false, inOl = false;

  const flushLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };

  for (let line of lines) {
    const trimmed = line.trim();

    // blank line -> new paragraph / close lists
    if (!trimmed) { flushLists(); html += ""; continue; }

    // unordered list: -, * (single level)
    const ulMatch = /^[-*]\s+(.+)$/.exec(trimmed);
    if (ulMatch) {
      if (!inUl) { flushLists(); html += "<ul>"; inUl = true; }
      const item = inlineMarkdown(linkify(ulMatch[1]));
      html += `<li>${item}</li>`;
      continue;
    }

    // ordered list: "1. text"
    const olMatch = /^(\d+)\.\s+(.+)$/.exec(trimmed);
    if (olMatch) {
      if (!inOl) { flushLists(); html += "<ol>"; inOl = true; }
      const item = inlineMarkdown(linkify(olMatch[2]));
      html += `<li>${item}</li>`;
      continue;
    }

    // normal paragraph
    flushLists();
    const para = inlineMarkdown(linkify(trimmed));
    html += `<p>${para}</p>`;
  }

  flushLists();
  return html;
}

// ---------- chat UI helpers ----------
function addMessage(text, who = "bot", opts = { markdown: false }) {
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  if (who === "bot" && opts.markdown) div.innerHTML = mdToHtml(text);
  else div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}
function clearMessages() { messagesEl.innerHTML = ""; }
function clearStructured() { keyPointsEl.innerHTML = ""; todosEl.innerHTML = ""; sourcesEl.innerHTML = ""; }

function renderStructured(s) {
  clearStructured();
  (s.key_points || []).forEach(x => { const li = document.createElement("li"); li.textContent = x; keyPointsEl.appendChild(li); });
  (s.todos || []).forEach(x => { const li = document.createElement("li"); li.textContent = x; todosEl.appendChild(li); });
  (s.sources || []).forEach(x => {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = x; a.textContent = x; a.target = "_blank"; a.rel = "noopener";
    li.appendChild(a);
    sourcesEl.appendChild(li);
  });
}

// ---------- history loading ----------
async function loadHistory() {
  clearMessages(); clearStructured();
  const sid = currentSessionId();
  if (!sid) return;
  try {
    const data = await api(`/api/history/${sid}`);
    (data.messages || []).forEach(m => {
      if (m.role === "assistant") addMessage(m.content, "bot", { markdown: true });
      else addMessage(m.content, "user");
    });
  } catch (e) {
    addMessage(`Couldn't load history: ${e.message}`, "bot");
  }
}

// ---------- sessions sidebar ----------
function renderSessionsList(sessions) {
  sessionsUl.innerHTML = "";
  const active = currentSessionId();
  sessions.forEach(s => {
    const li = document.createElement("li");
    if (s.id === active) li.classList.add("active");

    const title = document.createElement("div");
    title.className = "title";
    title.textContent = s.title;

    const actions = document.createElement("div");
    actions.className = "actions";

    const renameBtn = document.createElement("button");
    renameBtn.className = "small";
    renameBtn.textContent = "Rename";
    renameBtn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const newTitle = prompt("Rename chat:", s.title);
      if (!newTitle) return;
      try {
        await api(`/api/sessions/${s.id}`, {
          method: "PATCH",
          headers: {"Content-Type":"application/json"},
          body: JSON.stringify({ title: newTitle })
        });
        await refreshSessions(s.id);
      } catch (e) { alert(e.message); }
    });

    const delBtn = document.createElement("button");
    delBtn.className = "small";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!confirm("Delete this chat?")) return;
      try {
        await api(`/api/sessions/${s.id}`, { method: "DELETE" });
        if (s.id === currentSessionId()) {
          const list = await api("/api/sessions");
          if (list.sessions.length) {
            setCurrentSessionId(list.sessions[0].id);
          } else {
            const meta = await api("/api/sessions", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({}) });
            setCurrentSessionId(meta.id);
          }
          await loadHistory();
        }
        await refreshSessions();
      } catch (e) { alert(e.message); }
    });

    actions.appendChild(renameBtn);
    actions.appendChild(delBtn);
    li.appendChild(title);
    li.appendChild(actions);
    li.addEventListener("click", async () => {
      setCurrentSessionId(s.id);
      await loadHistory();
      await refreshSessions(s.id);
    });
    sessionsUl.appendChild(li);
  });
}

async function refreshSessions(preferSelectId = null) {
  try {
    const data = await api("/api/sessions");
    if (!data.sessions.length) {
      const meta = await api("/api/sessions", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({}) });
      setCurrentSessionId(meta.id);
      await loadHistory();
      return refreshSessions(meta.id);
    }
    const active = currentSessionId();
    const exists = data.sessions.some(s => s.id === active);
    if (!active || !exists) {
      const pick = preferSelectId && data.sessions.some(s => s.id === preferSelectId)
        ? preferSelectId : data.sessions[0].id;
      setCurrentSessionId(pick);
      await loadHistory();
    }
    renderSessionsList(data.sessions);
  } catch (e) {
    sessionsUl.innerHTML = `<li>Error: ${e.message}</li>`;
  }
}

// ---------- New chat ----------
newChatBtn.addEventListener("click", async () => {
  try {
    const meta = await api("/api/sessions", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({})
    });
    setCurrentSessionId(meta.id);
    await refreshSessions(meta.id);
    await loadHistory();
  } catch (e) { alert(e.message); }
});

// ---------- Send message ----------
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = (input.value || "").trim();
  if (!text) return;

  addMessage(text, "user");
  input.value = "";
  addMessage("Thinking…", "bot");

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId(), message: text })
    });
    const last = messagesEl.lastElementChild;
    let payload = null; try { payload = await res.json(); } catch {}

    if (!res.ok) {
      last.textContent = `Error ${res.status}: ${(payload && (payload.detail || payload.message)) || res.statusText}`;
      return;
    }

    // Render as Markdown
    last.innerHTML = mdToHtml(payload.message);
    renderStructured(payload.structured);

    // sessions list may change (title/updated_at), refresh
    refreshSessions(currentSessionId());
  } catch (err) {
    messagesEl.lastElementChild.textContent = `Network error: ${err}`;
  }
});

// ---------- boot ----------
(async function boot() {
  await refreshSessions();
  await loadHistory();
})();

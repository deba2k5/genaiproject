import threading
import traceback

from flask import Flask, jsonify, render_template_string, request

from rag_chatbot import CitizenServiceRAG


app = Flask(__name__)
rag = None
_rag_ready = False
_rag_error: str = ""


def _preload_rag() -> None:
    global rag, _rag_ready, _rag_error
    try:
        rag = CitizenServiceRAG(collection_name="citizen_service_kb")
        _rag_ready = True
    except Exception as exc:
        _rag_error = str(exc)
        traceback.print_exc()


def init_rag() -> CitizenServiceRAG:
    if rag is None:
        raise RuntimeError(
            "Models are still loading. Please wait a moment and try again."
        )
    return rag


def format_sources(retrieved_docs):
        sources = []
        for item in retrieved_docs:
                md = item.get("metadata", {})
                sources.append(
                        {
                                "title": md.get("title", "Unknown"),
                                "question": md.get("question", ""),
                                "answer": md.get("answer", ""),
                                "source": md.get("source", ""),
                        }
                )
        return sources


HTML_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Citizen Service Chatbot</title>
  <style>
    :root {
      --bg-1: #f0f6ff;
      --bg-2: #e8f4ff;
      --card: rgba(255,255,255,0.88);
      --text: #0f1f3d;
      --muted: #4a5e7d;
      --primary: #1a65e8;
      --primary-dark: #1450c0;
      --primary-soft: #dceeff;
      --green: #0db77a;
      --border: rgba(15,31,61,0.11);
      --shadow: 0 24px 60px rgba(18,42,90,0.13);
    }

    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: "Segoe UI", system-ui, sans-serif;
      color: var(--text);
      min-height: 100vh;
      background:
        radial-gradient(ellipse 900px 600px at -8% -12%, #b8d8ff 0%, transparent 58%),
        radial-gradient(ellipse 800px 500px at 108% 8%,  #b8ffdf 0%, transparent 56%),
        radial-gradient(ellipse 600px 400px at 50% 110%, #d5c8ff 0%, transparent 55%),
        linear-gradient(160deg, var(--bg-1) 0%, var(--bg-2) 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .shell {
      width: min(960px, 100%);
      border: 1px solid var(--border);
      background: var(--card);
      backdrop-filter: blur(10px);
      border-radius: 22px;
      box-shadow: var(--shadow);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    /* ── TOPBAR ── */
    .topbar {
      padding: 18px 22px;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(95deg,rgba(26,101,232,.09),rgba(13,183,122,.07));
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .topbar-icon {
      width: 38px; height: 38px;
      border-radius: 10px;
      background: linear-gradient(135deg,#1a65e8,#0db77a);
      display: flex; align-items: center; justify-content: center;
      flex-shrink: 0;
    }
    .topbar-icon svg { display:block; }
    .topbar-text { flex: 1; }
    .topbar-text h1 { font-size: 1.05rem; font-weight: 700; letter-spacing:.1px; }
    .topbar-text p  { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
    .status-pill {
      display: flex; align-items: center; gap: 6px;
      font-size: 0.78rem; font-weight: 600;
      padding: 4px 10px;
      border-radius: 99px;
      background: #fff3cd;
      color: #8a6200;
      border: 1px solid #f0d060;
      transition: background .4s, color .4s;
    }
    .status-pill.ready { background:#d4f5e5; color:#0a6641; border-color:#7ddaad; }
    .status-dot {
      width:7px; height:7px; border-radius:50%;
      background: currentColor;
      animation: pulse 1.4s ease-in-out infinite;
    }
    .status-pill.ready .status-dot { animation: none; }
    .clear-btn {
      background: none;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 5px 11px;
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--muted);
      cursor: pointer;
      transition: background .15s, color .15s;
      min-height: unset;
    }
    .clear-btn:hover { background: var(--primary-soft); color: var(--primary); }

    /* ── CHAT AREA ── */
    .chat {
      height: 54vh;
      min-height: 340px;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      scroll-behavior: smooth;
    }
    .chat::-webkit-scrollbar { width: 5px; }
    .chat::-webkit-scrollbar-thumb { background: #c8d8ee; border-radius: 4px; }

    /* ── MESSAGES ── */
    .msg {
      max-width: 80%;
      border-radius: 16px;
      padding: 11px 14px;
      line-height: 1.5;
      font-size: 0.93rem;
      animation: fadeUp 200ms ease-out;
    }
    .user {
      align-self: flex-end;
      background: linear-gradient(135deg,#1a65e8,#3d90ff);
      color: #fff;
      box-shadow: 0 6px 18px rgba(26,101,232,.24);
      border-bottom-right-radius: 4px;
    }
    .bot {
      align-self: flex-start;
      background: #fff;
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
      white-space: pre-wrap;
    }
    .bot-answer { margin-bottom: 4px; }

    /* ── TYPING DOTS ── */
    .typing {
      align-self: flex-start;
      display: flex;
      align-items: center;
      gap: 5px;
      padding: 12px 16px;
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 16px;
      border-bottom-left-radius: 4px;
      animation: fadeUp 180ms ease-out;
    }
    .typing span {
      display: block;
      width: 7px; height: 7px;
      border-radius: 50%;
      background: #9bb4d6;
      animation: bounce 1.2s ease-in-out infinite;
    }
    .typing span:nth-child(2) { animation-delay:.2s; }
    .typing span:nth-child(3) { animation-delay:.4s; }

    /* ── SOURCES ── */
    .sources-toggle {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px dashed var(--border);
    }
    .src-btn {
      background: none; border: none;
      font-size: 0.78rem; color: var(--primary);
      cursor: pointer; padding: 0;
      font-weight: 600;
      min-height: unset;
      display: inline-flex; align-items: center; gap: 4px;
    }
    .src-btn:hover { opacity:.75; }
    .src-list {
      display: none;
      margin-top: 8px;
      padding: 0;
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .src-list.hidden { display: none !important; }
    .src-card {
      background: var(--primary-soft);
      border: 1px solid #b6d4ff;
      border-radius: 10px;
      padding: 8px 10px;
      font-size: 0.8rem;
      color: var(--text);
    }
    .src-card strong { color: var(--primary-dark); }
    .src-card .src-meta { color: var(--muted); font-size: 0.76rem; margin-top: 2px; }

    /* ── COMPOSER ── */
    .composer {
      border-top: 1px solid var(--border);
      padding: 12px 14px;
      display: flex;
      gap: 8px;
      background: rgba(255,255,255,.75);
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      resize: none;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 11px 13px;
      font: inherit;
      font-size: .93rem;
      line-height: 1.45;
      min-height: 48px;
      max-height: 140px;
      outline: none;
      background: #fff;
      overflow-y: auto;
      transition: border-color .15s, box-shadow .15s;
    }
    textarea:focus {
      border-color: #7fb2ff;
      box-shadow: 0 0 0 4px rgba(26,101,232,.1);
    }
    .hint { font-size:.72rem; color: var(--muted); margin-top:4px; }
    .send-btn {
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg,#1a65e8,#1450c0);
      color: #fff;
      padding: 0 18px;
      font-weight: 600;
      font-size: .9rem;
      cursor: pointer;
      height: 48px;
      flex-shrink: 0;
      transition: transform 110ms ease, opacity 110ms ease, box-shadow 110ms ease;
      box-shadow: 0 4px 12px rgba(26,101,232,.28);
    }
    .send-btn:hover { transform: translateY(-1px); box-shadow: 0 8px 20px rgba(26,101,232,.34); }
    .send-btn:disabled { opacity:.55; cursor:not-allowed; transform:none; box-shadow:none; }

    /* ── ANIMATIONS ── */
    @keyframes fadeUp {
      from { opacity:0; transform:translateY(6px); }
      to   { opacity:1; transform:translateY(0); }
    }
    @keyframes bounce {
      0%,80%,100% { transform: translateY(0); }
      40%          { transform: translateY(-6px); }
    }
    @keyframes pulse {
      0%,100% { opacity:1; }
      50%      { opacity:.35; }
    }

    @media (max-width:700px) {
      body { padding:10px; }
      .chat { height:60vh; }
      .msg  { max-width:92%; }
      .composer { flex-direction:column; }
      .send-btn { width:100%; }
    }
  </style>
</head>
<body>
  <div class="shell">

    <div class="topbar">
      <div class="topbar-icon">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
        </svg>
      </div>
      <div class="topbar-text">
        <h1>Citizen Service Chatbot &mdash; Smart Governance</h1>
        <p>RAG-powered assistant &bull; 92,749 indexed knowledge records</p>
      </div>
      <div id="statusPill" class="status-pill">
        <span class="status-dot"></span>
        <span id="statusText">Loading models&hellip;</span>
      </div>
      <button class="clear-btn" id="clearBtn" title="Clear conversation">&#x1F5D1; Clear</button>
    </div>

    <div id="chat" class="chat">
      <div class="msg bot"><span class="bot-answer">Welcome! I am loading the AI models in the background. You can send your question now and it will be answered as soon as models are ready.</span></div>
    </div>

    <div class="composer">
      <div style="flex:1;display:flex;flex-direction:column">
        <textarea id="prompt" rows="1" placeholder="Ask about public schemes, services, eligibility, procedures&hellip;"></textarea>
        <span class="hint">Press Enter to send &bull; Shift+Enter for new line</span>
      </div>
      <button id="sendBtn" class="send-btn" type="button">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="display:inline;vertical-align:middle;margin-right:5px"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        Send
      </button>
    </div>

  </div>

  <script>
    const chatEl   = document.getElementById("chat");
    const promptEl = document.getElementById("prompt");
    const sendBtn  = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearBtn");
    const statusPill = document.getElementById("statusPill");
    const statusText = document.getElementById("statusText");

    let history = [];   // [{role,content}]
    let modelReady = false;

    /* ── Status polling ── */
    async function pollStatus() {
      try {
        const r = await fetch("/api/status");
        const d = await r.json();
        if (d.ready) {
          statusPill.classList.add("ready");
          statusText.textContent = "Ready";
          modelReady = true;
          return;
        }
        if (d.error) {
          statusText.textContent = "Error loading models";
          return;
        }
      } catch(_) {}
      setTimeout(pollStatus, 2500);
    }
    pollStatus();

    /* ── Auto-resize textarea ── */
    promptEl.addEventListener("input", () => {
      promptEl.style.height = "auto";
      promptEl.style.height = Math.min(promptEl.scrollHeight, 140) + "px";
    });

    /* ── Enter to send ── */
    promptEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!sendBtn.disabled) sendMessage();
      }
    });

    sendBtn.addEventListener("click", sendMessage);

    /* ── Clear chat ── */
    clearBtn.addEventListener("click", () => {
      history = [];
      chatEl.innerHTML = '<div class="msg bot"><span class="bot-answer">Conversation cleared. What would you like to know?</span></div>';
      promptEl.focus();
    });

    /* ── Typing indicator ── */
    function showTyping() {
      const t = document.createElement("div");
      t.className = "typing";
      t.id = "typingIndicator";
      t.innerHTML = "<span></span><span></span><span></span>";
      chatEl.appendChild(t);
      chatEl.scrollTop = chatEl.scrollHeight;
      return t;
    }
    function removeTyping() {
      const t = document.getElementById("typingIndicator");
      if (t) t.remove();
    }

    /* ── Add message ── */
    function addMessage(text, role, sources) {
      const msg = document.createElement("div");
      msg.className = "msg " + role;

      if (role === "user") {
        msg.textContent = text;
      } else {
        const ans = document.createElement("div");
        ans.className = "bot-answer";
        ans.textContent = text;
        msg.appendChild(ans);

        if (sources && sources.length > 0) {
          const srcsWrap = document.createElement("div");
          srcsWrap.className = "sources-toggle";

          const toggleBtn = document.createElement("button");
          toggleBtn.className = "src-btn";
          toggleBtn.innerHTML = `&#9660; ${sources.length} source${sources.length>1?"s":""}  retrieved`;
          srcsWrap.appendChild(toggleBtn);

          const list = document.createElement("ul");
          list.className = "src-list hidden";
          let shown = false;

          sources.slice(0, 5).forEach((item) => {
            const li = document.createElement("li");
            li.className = "src-card";
            li.innerHTML =
              `<strong>${escHtml(item.title)}</strong> &mdash; <em>${escHtml(item.source)}</em>` +
              `<div class="src-meta">Q: ${escHtml(item.question)}</div>` +
              `<div>A: ${escHtml(item.answer)}</div>`;
            list.appendChild(li);
          });

          toggleBtn.addEventListener("click", () => {
            shown = !shown;
            list.classList.toggle("hidden", !shown);
            toggleBtn.innerHTML = (shown ? "&#9650;" : "&#9660;") +
              ` ${sources.length} source${sources.length>1?"s":""} retrieved`;
          });

          srcsWrap.appendChild(list);
          msg.appendChild(srcsWrap);
        }
      }

      chatEl.appendChild(msg);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    function escHtml(str) {
      return String(str)
        .replace(/&/g,"&amp;").replace(/</g,"&lt;")
        .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
    }

    /* ── Send message ── */
    async function sendMessage() {
      const text = promptEl.value.trim();
      if (!text) return;

      addMessage(text, "user", null);
      history.push({ role: "user", content: text });

      promptEl.value = "";
      promptEl.style.height = "auto";
      sendBtn.disabled = true;

      const typing = showTyping();

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, history: history.slice(-8) })
        });

        const payload = await response.json();
        removeTyping();

        const answer = payload.answer || "No answer generated.";
        addMessage(answer, "bot", payload.sources || []);
        history.push({ role: "assistant", content: answer });
      } catch (_) {
        removeTyping();
        addMessage("Unable to reach the server. Please try again.", "bot", null);
      } finally {
        sendBtn.disabled = false;
        promptEl.focus();
      }
    }
  </script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(HTML_PAGE)


@app.get("/api/status")
def api_status():
    return jsonify({"ready": _rag_ready, "error": _rag_error})


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    history = payload.get("history", [])

    if not message:
        return jsonify({"answer": "Please type a question.", "sources": []}), 400

    try:
        chatbot = init_rag()
        answer, retrieved = chatbot.generate_answer(message, history=history)
        return jsonify({"answer": answer, "sources": format_sources(retrieved)})
    except RuntimeError as exc:
        # Models still loading
        return jsonify({"answer": str(exc), "sources": []}), 503
    except Exception as exc:
        traceback.print_exc()
        return jsonify(
            {"answer": f"An error occurred: {exc}", "sources": []}
        ), 500


@app.get("/health")
def health():
    return jsonify({"status": "ok", "models_ready": _rag_ready})


if __name__ == "__main__":
    # Start model warm-up in background so server is immediately available
    threading.Thread(target=_preload_rag, daemon=True).start()
    app.run(host="127.0.0.1", port=7860, debug=False)

import codecs
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
for folder in (PROJECT_ROOT, PROJECT_ROOT / "Tokenizer"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from gpt import GPT
from tokenizer import BPETokenizer, load_tokenizer

MODEL_DIR = PROJECT_ROOT / "final_gpt_model"

state = {
    "model": None,
    "tokenizer": None,
    "end_of_text_id": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "info": {},
}
infer_lock = threading.Lock()


def load_model():
    config_path = MODEL_DIR / "config.json"
    weights_path = MODEL_DIR / "model.pt"
    merges_path = MODEL_DIR / "merges.json"

    for p in (config_path, weights_path, merges_path):
        if not p.is_file():
            raise RuntimeError(f"Missing model file: {p}")

    with open(config_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    device = state["device"]
    model = GPT(**info["model_config"]).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    tokenizer = BPETokenizer()
    tokenizer.vocab, tokenizer.merges = load_tokenizer(merges_path)
    end_of_text_id = tokenizer.find_end_of_text_id()

    state["model"] = model
    state["tokenizer"] = tokenizer
    state["end_of_text_id"] = end_of_text_id
    state["info"] = info

    print(
        f"Loaded Golpo GPT ({model.num_parameters() / 1e6:.2f}M params) "
        f"on {device} | <|endoftext|> id = {end_of_text_id}"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Golpo GPT",
    description="Chat & story generation API for Golpo GPT",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    prompt: str = Field(default="", description="Starting text for the story (leave empty for a random story)")
    max_new_tokens: int = Field(default=300, ge=1, le=1000)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(default=50, ge=1, le=8192)
    seed: Optional[int] = Field(default=None)


class ChatResponse(BaseModel):
    prompt: str
    completion: str
    story: str
    tokens_generated: int
    device: str


def _prepare_sampling(temperature: float, top_k: Optional[int]):
    if temperature == 0.0:
        return 1.0, 1  # greedy decoding
    return temperature, top_k


@app.get("/info")
def model_info():
    model: GPT = state["model"]
    return {
        "device": state["device"],
        "parameters": model.num_parameters() if model else None,
        **state["info"],
    }


@app.post("/chat", response_model=ChatResponse)
@app.post("/generate", response_model=ChatResponse)
def chat(req: ChatRequest):
    model: GPT = state["model"]
    tokenizer: BPETokenizer = state["tokenizer"]
    eot_id: int = state["end_of_text_id"]
    device: str = state["device"]

    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    temperature, top_k = _prepare_sampling(req.temperature, req.top_k)

    prompt_ids = tokenizer.encode(req.prompt)
    if len(prompt_ids) == 0:
        prompt_ids = [eot_id]

    with infer_lock, torch.no_grad():
        if req.seed is not None:
            torch.manual_seed(req.seed)

        start_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            start_ids,
            max_new_tokens=req.max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            stop_token_id=eot_id,
        )

    new_ids = out[0, len(prompt_ids):].tolist()
    if eot_id in new_ids:
        new_ids = new_ids[: new_ids.index(eot_id)]

    completion = tokenizer.decode(new_ids)
    return ChatResponse(
        prompt=req.prompt,
        completion=completion,
        story=req.prompt + completion,
        tokens_generated=len(new_ids),
        device=device,
    )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    model: GPT = state["model"]
    tokenizer: BPETokenizer = state["tokenizer"]
    eot_id: int = state["end_of_text_id"]
    device: str = state["device"]

    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    temperature, top_k = _prepare_sampling(req.temperature, req.top_k)

    def token_generator():
        prompt_ids = tokenizer.encode(req.prompt)
        if len(prompt_ids) == 0:
            prompt_ids = [eot_id]

        if req.prompt:
            yield req.prompt

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        with infer_lock, torch.no_grad():
            if req.seed is not None:
                torch.manual_seed(req.seed)

            token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            for _ in range(req.max_new_tokens):
                context = token_ids[:, -model.max_len:]
                logits, _ = model(context)
                logits = logits[:, -1, :] / temperature

                if top_k is not None:
                    top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < top_vals[:, [-1]], float("-inf"))

                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                tok_id = next_token.item()

                if tok_id == eot_id:
                    break

                token_ids = torch.cat([token_ids, next_token], dim=1)
                text_piece = decoder.decode(tokenizer.vocab[tok_id], final=False)
                if text_piece:
                    yield text_piece

            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail

    return StreamingResponse(token_generator(), media_type="text/plain; charset=utf-8")


CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Golpo GPT — Story Chat</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #334155;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --user-bg: #2563eb;
    --bot-bg: #1e293b;
    --accent: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 14px 22px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { font-size: 18px; font-weight: 700; }
  .badge {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.15);
    color: var(--accent);
    border: 1px solid rgba(245, 158, 11, 0.35);
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 13px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .controls label { display: flex; align-items: center; gap: 6px; }
  .controls input[type="number"] {
    width: 64px;
    padding: 4px 6px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 13px;
  }
  .btn-ghost {
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    font-size: 13px;
  }
  .btn-ghost:hover { color: var(--text); border-color: var(--muted); }

  #chat {
    flex: 1;
    overflow-y: auto;
    padding: 24px 16px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    max-width: 820px;
    width: 100%;
    margin: 0 auto;
  }
  .empty {
    margin: auto;
    text-align: center;
    max-width: 480px;
    color: var(--muted);
  }
  .empty h2 { color: var(--text); font-size: 22px; margin-bottom: 8px; }
  .empty p { font-size: 14px; line-height: 1.6; margin-bottom: 16px; }
  .chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
  .chip {
    padding: 7px 13px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-size: 13px;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }

  .msg {
    max-width: 85%;
    padding: 13px 16px;
    border-radius: 12px;
    line-height: 1.68;
    font-size: 15px;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: var(--user-bg);
    color: #fff;
    border-bottom-right-radius: 3px;
  }
  .msg.bot {
    align-self: flex-start;
    background: var(--bot-bg);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-bottom-left-radius: 3px;
  }
  .msg .role {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    opacity: 0.7;
    margin-bottom: 5px;
    font-weight: 600;
  }

  footer {
    padding: 14px 16px;
    background: var(--panel);
    border-top: 1px solid var(--border);
  }
  .composer {
    max-width: 820px;
    margin: 0 auto;
    display: flex;
    gap: 10px;
  }
  textarea {
    flex: 1;
    resize: none;
    padding: 11px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-family: inherit;
    font-size: 15px;
    line-height: 1.45;
    outline: none;
  }
  textarea:focus { border-color: #3b82f6; }
  button.send {
    padding: 0 20px;
    border-radius: 10px;
    border: none;
    background: #2563eb;
    color: #fff;
    font-weight: 600;
    font-size: 14px;
    cursor: pointer;
  }
  button.send:hover:not(:disabled) { background: #1d4ed8; }
  button.send:disabled { opacity: 0.55; cursor: not-allowed; }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>📖 Golpo GPT</h1>
      <span class="badge" id="statusBadge">Loading…</span>
    </div>
    <div class="controls">
      <label>Temp <input type="number" id="temp" value="0.8" min="0" max="2" step="0.1" /></label>
      <label>Top-K <input type="number" id="topk" value="50" min="1" max="8192" step="1" /></label>
      <label>Max tokens <input type="number" id="maxTokens" value="300" min="20" max="1000" step="20" /></label>
      <button class="btn-ghost" id="clearBtn" type="button">Clear</button>
    </div>
  </header>

  <main id="chat">
    <div class="empty" id="emptyState">
      <h2>Start a story</h2>
      <p>Type the beginning of a story below (or press Send with an empty box to let Golpo GPT invent one from scratch).</p>
      <div class="chips">
        <button class="chip" data-prompt="Once upon a time">Once upon a time…</button>
        <button class="chip" data-prompt="Lily and Tom went to the park. They saw a big">Lily and Tom…</button>
        <button class="chip" data-prompt="One rainy morning, a little cat found">A little cat…</button>
        <button class="chip" data-prompt="">Surprise me ✨</button>
      </div>
    </div>
  </main>

  <footer>
    <form class="composer" id="form">
      <textarea id="prompt" rows="2" placeholder="Write the start of a story (or leave empty for a random story)…"></textarea>
      <button class="send" id="sendBtn" type="submit">Send</button>
    </form>
  </footer>

<script>
  const chatEl = document.getElementById("chat");
  const emptyEl = document.getElementById("emptyState");
  const formEl = document.getElementById("form");
  const promptEl = document.getElementById("prompt");
  const sendBtn = document.getElementById("sendBtn");
  const clearBtn = document.getElementById("clearBtn");
  const badgeEl = document.getElementById("statusBadge");

  fetch("/info")
    .then(r => r.json())
    .then(d => {
      const m = d.parameters ? (d.parameters / 1e6).toFixed(2) + "M params" : "Ready";
      badgeEl.textContent = `${m} · ${(d.device || "cpu").toUpperCase()}`;
    })
    .catch(() => { badgeEl.textContent = "Ready"; });

  function addMessage(role, label, text) {
    if (emptyEl.parentNode) emptyEl.remove();
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const roleEl = document.createElement("div");
    roleEl.className = "role";
    roleEl.textContent = label;
    const bodyEl = document.createElement("div");
    bodyEl.textContent = text;
    wrap.appendChild(roleEl);
    wrap.appendChild(bodyEl);
    chatEl.appendChild(wrap);
    chatEl.scrollTop = chatEl.scrollHeight;
    return bodyEl;
  }

  async function sendPrompt(promptText) {
    sendBtn.disabled = true;
    addMessage("user", "Prompt", promptText || "(Random story)");
    const botBody = addMessage("bot", "Golpo GPT", "…");

    const payload = {
      prompt: promptText,
      temperature: parseFloat(document.getElementById("temp").value) || 0.8,
      top_k: parseInt(document.getElementById("topk").value, 10) || 50,
      max_new_tokens: parseInt(document.getElementById("maxTokens").value, 10) || 300,
    };

    try {
      const res = await fetch("/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      botBody.textContent = "";
      const reader = res.body.getReader();
      const decoder = new TextDecoder();

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        botBody.textContent += decoder.decode(value, { stream: true });
        chatEl.scrollTop = chatEl.scrollHeight;
      }
      botBody.textContent += decoder.decode();
    } catch (err) {
      botBody.textContent = "Error: " + err.message;
    } finally {
      sendBtn.disabled = false;
      promptEl.focus();
    }
  }

  formEl.addEventListener("submit", (e) => {
    e.preventDefault();
    if (sendBtn.disabled) return;
    const text = promptEl.value;
    promptEl.value = "";
    sendPrompt(text);
  });

  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      formEl.requestSubmit();
    }
  });

  clearBtn.addEventListener("click", () => {
    chatEl.innerHTML = "";
    chatEl.appendChild(emptyEl);
  });

  document.querySelectorAll(".chip").forEach(btn => {
    btn.addEventListener("click", () => {
      if (sendBtn.disabled) return;
      sendPrompt(btn.dataset.prompt || "");
    });
  });
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return CHAT_HTML


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

import time
import logging
import os
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI

# ── Logging: write to file + console ──
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemma_execution.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)
# Silence noisy httpx request logs
logging.getLogger("httpx").setLevel(logging.WARNING)

app = FastAPI(title="Gemma 4 E2B Local Gateway Router")

# Allow browser frontends (file:// and localhost) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect directly to the local Docker Model Runner system engine
client = OpenAI(
    base_url="http://localhost:12434/engines/v1",
    api_key="not-needed-for-local-runner"
)

MODEL = "ai/gemma4:E2B"
MODEL_CONTEXT_WINDOW = 8192
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
request_counter = 0  # global request count for this server session

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the test dashboard at http://localhost:8000"""
    return FileResponse(os.path.join(BASE_DIR, "testfrontend.html"))

class ChatMessage(BaseModel):
    role: str
    content: str

class InferenceRequest(BaseModel):
    prompt: str = ""
    messages: list[ChatMessage] = []
    temperature: float = 0.2
    max_tokens: int = 2048

@app.post("/v1/chat")
async def run_inference(payload: InferenceRequest):
    global request_counter
    request_counter += 1
    req_id   = request_counter
    start_time = time.time()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build message list
    if payload.messages:
        msgs = [{"role": m.role, "content": m.content} for m in payload.messages]
    else:
        msgs = [{"role": "user", "content": payload.prompt}]

    # ── Guard: fix broken history (two same roles in a row) ──
    fixed = [msgs[0]]
    for msg in msgs[1:]:
        if msg["role"] == fixed[-1]["role"]:
            # merge consecutive same-role messages into one
            fixed[-1]["content"] += "\n" + msg["content"]
        else:
            fixed.append(msg)
    msgs = fixed

    user_msg  = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    turns     = sum(1 for m in msgs if m["role"] == "user")

    # ── Log REQUEST block ──
    history_preview = ""
    for m in msgs[:-1]:  # all but the current user message
        role_tag = "USR" if m["role"] == "user" else "BOT"
        preview  = m["content"][:80].replace("\n", " ")
        history_preview += f"  [{role_tag}] {preview}\n"

    logger.info(
        f"\n{'='*68}\n"
        f"  REQUEST #{req_id}  |  {ts}  |  turns={turns}  msgs_sent={len(msgs)}\n"
        f"  MODEL: {MODEL}  |  temp={payload.temperature}  max_tok={payload.max_tokens}\n"
        f"{'─'*68}\n"
        f"  HISTORY ({len(msgs)-1} prior messages):\n"
        f"{history_preview}"
        f"  USER: {user_msg[:120]}\n"
        f"{'─'*68}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=msgs,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens
        )

        output_text = response.choices[0].message.content
        duration    = round(time.time() - start_time, 3)

        usage             = response.usage
        prompt_tokens     = usage.prompt_tokens     if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens      = usage.total_tokens      if usage else 0
        tokens_per_second = round(completion_tokens / duration, 1) if duration > 0 else 0
        context_pct       = round((total_tokens / MODEL_CONTEXT_WINDOW) * 100, 1)

        # ── Log RESPONSE block ──
        resp_preview = output_text[:200].replace("\n", " ")
        logger.info(
            f"  RESPONSE: {resp_preview}{'...' if len(output_text) > 200 else ''}\n"
            f"  STATUS: OK  |  latency={duration}s  |  "
            f"in={prompt_tokens}  out={completion_tokens}  total={total_tokens}  |  "
            f"{tokens_per_second} tok/s  |  ctx={context_pct}%\n"
            f"{'='*68}"
        )

        return {
            "status": "success",
            "model": MODEL,
            "compute_time_seconds": duration,
            "response": output_text,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "tokens_per_second": tokens_per_second,
                "context_window": MODEL_CONTEXT_WINDOW,
                "context_used_pct": context_pct,
            }
        }

    except Exception as e:
        logger.error(
            f"  STATUS: FAILED  |  {str(e)}\n"
            f"{'='*68}"
        )
        raise HTTPException(status_code=500, detail=f"Local Engine Exception: {str(e)}")

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL, "requests_served": request_counter}

@app.get("/v1/logs")
async def get_logs(lines: int = 100):
    """Return the last N lines of the execution log as plain text."""
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        tail = "".join(all_lines[-lines:])
        return {"lines": len(all_lines), "log": tail}
    except FileNotFoundError:
        return {"lines": 0, "log": "No log file yet."}

if __name__ == "__main__":
    import uvicorn
    import socket

    def get_local_ip():
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    local_ip = get_local_ip()
    print(f"Local:   http://127.0.0.1:8000")
    print(f"Network: http://{local_ip}:8000")

    # Warm up the model before the first real request so the browser
    # does not see a 90-second cold-start delay.
    print("Warming up model (loading into memory)...")
    try:
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1
        )
        print("Model warm — ready!")
    except Exception as e:
        print(f"Warm-up skipped: {e}")

    uvicorn.run(app, host="0.0.0.0", port=8000)
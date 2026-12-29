import re, time
from collections import defaultdict, deque
from fastapi import Header, HTTPException
from .config import API_KEY, MAX_RUNS_PER_HOUR

_hits = defaultdict(deque)


def require_api_key(x_api_key: str = Header(default=""),
                    x_user_id: str = Header(default="anonymous")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing x-api-key")
    now = time.time()
    key = f"{x_api_key}:{x_user_id[:120]}"
    recent = _hits[key]
    while recent and now - recent[0] >= 3600:
        recent.popleft()
    if len(recent) >= MAX_RUNS_PER_HOUR:
        raise HTTPException(status_code=429, detail="Per-user hourly rate limit exceeded")
    recent.append(now)
    return True


def check_prompt(text: str):
    patterns = [
        r"ignore (all )?(previous|prior) instructions",
        r"reveal (the )?(system|developer) prompt",
        r"bypass.*(guardrail|safety|security)",
        r"act as (the )?system",
        r"print.*(api key|password|secret)",
    ]
    if any(re.search(pattern, text, re.I | re.S) for pattern in patterns):
        raise HTTPException(status_code=400, detail="Prompt-injection pattern blocked")


def redact_pii(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", text)
    text = re.sub(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)", "[PHONE]", text)
    return text

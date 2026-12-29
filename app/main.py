from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from pathlib import Path
import time
import json
from contextlib import asynccontextmanager
from .schemas import *
from .security import require_api_key, check_prompt
from .db import init_db, get_approval, resolve_approval, execute_approved_action, audit, connect, save_chat, get_chat_history, save_token_usage
from .ml import predict_churn, predict_revenue, predict_segment
from .revenue import predict_transaction_revenue
from .tickets import classify
from .documents import analyze, extract_file_text
from .rag import retrieve, answer, estimate_tokens
from .agent import run, TOOL_SCHEMAS
from .config import DOCS_DIR

@asynccontextmanager
async def lifespan(app):
    init_db()
    Path(DOCS_DIR).mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Enterprise AI Customer Intelligence & Operations Platform",
              version="2.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_monitoring(request, call_next):
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        try:
            audit("system", "http_request", json.dumps({
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": duration_ms
            }))
        except Exception:
            pass


@app.get("/monitoring/summary")
def monitoring_summary(_: bool = Depends(require_api_key)):
    with connect() as c:
        rows = c.execute(
            "SELECT detail FROM audit WHERE event=? ORDER BY id DESC LIMIT 500",
            ("http_request",)
        ).fetchall()
    events = []
    for row in rows:
        try:
            events.append(json.loads(row["detail"]))
        except (ValueError, TypeError):
            continue
    total = len(events)
    errors = sum(1 for item in events if item.get("status_code", 500) >= 400)
    durations = [item["duration_ms"] for item in events if isinstance(item.get("duration_ms"), (int, float))]
    return {
        "requests_analyzed": total,
        "error_count": errors,
        "success_count": total - errors,
        "error_rate_percent": round(errors * 100 / total, 2) if total else 0,
        "average_latency_ms": round(sum(durations) / len(durations), 2) if durations else 0,
        "recent_requests": events[:10],
        "note": "Last 500 recorded requests. Token estimates are persisted separately in token_usage."
    }

@app.get("/health")
def health():
    from .config import DATABASE_URL
    return {"status": "ok", "service": "enterprise-ai-platform",
            "database_backend": "postgresql" if DATABASE_URL else "sqlite",
            "local_llm": "ollama"}

@app.post("/predict/churn")
def churn(payload:ChurnInput, _:bool=Depends(require_api_key)):
    return predict_churn(payload.model_dump())

@app.post("/predict/revenue")
def revenue(payload:ChurnInput, _:bool=Depends(require_api_key)):
    return predict_revenue(payload.model_dump())

@app.post("/predict/revenue/transaction")
def transaction_revenue(payload: TransactionRevenueInput, _: bool = Depends(require_api_key)):
    return predict_transaction_revenue(payload.model_dump())


@app.post("/predict/segment")
def segment(payload:ChurnInput, _:bool=Depends(require_api_key)):
    return predict_segment(payload.model_dump())

@app.post("/predict/ticket")
def ticket(payload:TicketInput, _:bool=Depends(require_api_key)):
    check_prompt(payload.text); return classify(payload.text)

@app.post("/analyze/document")
def document(payload:DocumentInput, _:bool=Depends(require_api_key)):
    check_prompt(payload.text); return analyze(payload.text,payload.document_type)

@app.post("/analyze/document/upload")
async def document_upload(
    file: UploadFile = File(...),
    document_type: str = Form("resume"),
    _: bool = Depends(require_api_key)
):
    filename = Path(file.filename or "upload").name
    extension = Path(filename).suffix.lower()
    if extension not in [".pdf", ".docx", ".txt"]:
        raise HTTPException(400, "Only PDF, DOCX and TXT files are supported.")

    content = await file.read(5 * 1024 * 1024 + 1)
    await file.close()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(413, "File size must not exceed 5 MB.")

    try:
        extracted_text = extract_file_text(content, filename)
        if not extracted_text.strip():
            raise HTTPException(400, "No readable text found in the uploaded file.")
        check_prompt(extracted_text)
        result = analyze(extracted_text, document_type)
        result["filename"] = filename
        result["file_type"] = extension
        result["extracted_text_length"] = len(extracted_text)
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        raise HTTPException(400, "Unable to read this document. Check that the file is valid.")

@app.post("/search")
def search(payload:SearchInput, _:bool=Depends(require_api_key)):
    check_prompt(payload.query); return {"results":retrieve(payload.query,payload.top_k)}

@app.post("/chat")
def chat(payload:ChatInput, _:bool=Depends(require_api_key)):
    check_prompt(payload.query)
    session_id = payload.session_id.strip() or "default"
    history = get_chat_history(session_id, limit=10)

    query = payload.query
    follow_up_starts = ("what about", "and ", "also ", "how about", "what if", "why", "when", "where", "how much", "how many")
    if history and query.lower().startswith(follow_up_starts):
        previous_questions = [item["content"] for item in history if item["role"] == "user"]
        if previous_questions:
            query = previous_questions[-1] + "\nFollow-up question: " + query

    result = answer(query)
    usage = result.get("token_usage", {})
    save_token_usage(
        user_id="chat:" + session_id,
        source="rag_chat",
        prompt_tokens=usage.get("prompt_estimate", estimate_tokens(query)),
        completion_tokens=usage.get("completion_estimate", estimate_tokens(result.get("answer", ""))),
        session_id=session_id,
        estimated_cost_usd=result.get("provider_cost_usd", 0.0)
    )
    response_text = result.get("answer", "I could not generate an answer.")
    sources = result.get("sources", [])
    if sources:
        source_lines = ["", "Sources:"]
        for item in sources:
            source_lines.append(
                f'- {item.get("source", "Unknown")} (page/chunk {item.get("page", "N/A")})'
            )
        response_text += "\n" + "\n".join(source_lines)

    save_chat(session_id, "user", payload.query)
    save_chat(session_id, "assistant", response_text)

    def stream_response():
        chunk_size = 80
        for start in range(0, len(response_text), chunk_size):
            yield response_text[start:start + chunk_size]

    return StreamingResponse(
        stream_response(),
        media_type="text/plain; charset=utf-8",
        headers={"X-Chat-Session": session_id}
    )

@app.get("/agent/tools")
def agent_tools(_:bool=Depends(require_api_key)):
    return {"tools": TOOL_SCHEMAS, "max_iterations": 15,
            "write_actions_require_approval": True}

@app.post("/agent/run")
def agent(payload:AgentInput, _:bool=Depends(require_api_key)):
    result = run(payload.message,payload.user_id)
    total_tokens = int(result.get("token_estimate", estimate_tokens(payload.message)))
    prompt_tokens = estimate_tokens(payload.message)
    save_token_usage(
        user_id=payload.user_id,
        source="agent_run",
        prompt_tokens=prompt_tokens,
        completion_tokens=max(0, total_tokens - prompt_tokens),
        estimated_cost_usd=result.get("local_model_provider_cost_usd", 0.0)
    )
    return result

@app.get("/agent/approvals/pending")
def pending_approvals(_:bool=Depends(require_api_key)):
    from .db import connect
    with connect() as c:
        rows = c.execute("SELECT id,user_id,action,payload,status,created_at FROM approvals WHERE status='PENDING' ORDER BY created_at DESC").fetchall()
    return {"pending": [dict(row) for row in rows]}

@app.post("/agent/approve/{action_id}")
def approve(action_id:str,payload:ApprovalInput, _:bool=Depends(require_api_key)):
    decision = payload.decision.lower().strip()
    if decision not in ["approve","reject"]:
        raise HTTPException(400,"decision must be approve or reject")
    row = get_approval(action_id)
    if not row:
        raise HTTPException(404,"approval not found")
    if row["status"] != "PENDING":
        raise HTTPException(409,"action already resolved")
    result = resolve_approval(action_id, decision, payload.reviewer)
    if result is None:
        raise HTTPException(409,"action was already resolved by another request")
    audit(row["user_id"],"approval_resolved",decision)
    execution = execute_approved_action(result) if decision == "approve" else {
        "executed": False, "effect": "rejected_no_action"
    }
    return {"action_id":action_id,"status":result["status"],"execution":execution,
            "external_email_sent":False,"external_crm_modified":False}

@app.post("/nlp/experiments/run")
def nlp_experiments(_:bool=Depends(require_api_key)):
    from .advanced_nlp import run_optional_experiments
    return run_optional_experiments()

@app.get("/",response_class=HTMLResponse)
def ui():
    return Path("app/static/index.html").read_text(encoding="utf-8")

"""Guardrailed, tool-routed business operations agent with approval gates."""
from __future__ import annotations
import json, re, time
from collections import defaultdict, deque
from fastapi import HTTPException
from pathlib import Path
import pandas as pd
from .db import create_approval, audit, save_agent_memory, get_agent_memory
from .rag import answer
from .security import check_prompt, redact_pii
from .config import MAX_AGENT_ITERATIONS, MAX_AGENT_RUNS_PER_HOUR, MAX_AGENT_TOKEN_BUDGET
from .rag import estimate_tokens

_agent_runs = defaultdict(deque)

TOOL_SCHEMAS = {
    "query_sales": {"type": "object", "properties": {"month": {"type": "string"}}, "additionalProperties": False},
    "search_knowledge": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False},
    "analyze_customer_or_ticket": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["churn", "ticket"]},
        "data": {"type": "object"}}, "required": ["kind", "data"], "additionalProperties": False},
    "external_api_lookup": {"type": "object", "properties": {"resource": {"type": "string"}}, "required": ["resource"], "additionalProperties": False},
    "draft_email": {"type": "object", "properties": {
        "recipient": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        "required": ["recipient", "subject", "body"], "additionalProperties": False},
    "update_crm": {"type": "object", "properties": {
        "customer_id": {"type": "string"}, "status": {"type": "string"}, "note": {"type": "string"}},
        "required": ["customer_id", "status", "note"], "additionalProperties": False}
}


def _tool_sales(month=""):
    frame = pd.read_csv("data/raw/sales.csv")
    if month:
        month_numbers = {
            "january": "01", "february": "02", "march": "03",
            "april": "04", "may": "05", "june": "06",
            "july": "07", "august": "08", "september": "09",
            "october": "10", "november": "11", "december": "12"
        }
        month_number = month_numbers.get(str(month).strip().lower())
        if month_number:
            matched = frame[frame["month"].astype(str).str.endswith("-" + month_number, na=False)]
        else:
            matched = frame[frame["month"].astype(str).str.contains(str(month), case=False, na=False)]
        return {"month_filter": month, "rows": int(len(matched)),
                "revenue": float(matched["revenue"].sum())}
    return {"rows": int(len(frame)), "revenue": float(frame["revenue"].sum()),
            "by_month": {str(k): float(v) for k, v in frame.groupby("month")["revenue"].sum().items()}}


def _tool_knowledge(query):
    return answer(query)


def _tool_analysis(kind, data):
    if kind == "churn":
        from .ml import predict_churn
        return predict_churn(data)
    from .tickets import classify
    return classify(data.get("text", ""))


def _tool_external(resource):
    # Read-only allowlisted sample endpoint; never accepts arbitrary URLs.
    import urllib.request
    allowed = {"todo": "https://jsonplaceholder.typicode.com/todos/1",
               "user": "https://jsonplaceholder.typicode.com/users/1"}
    key = resource.lower().strip()
    if key not in allowed:
        return {"error": "Only the sample resources 'todo' and 'user' are allowed."}
    request = urllib.request.Request(allowed[key], headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"External API returned HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))


def _approval(user_id, action, payload):
    safe_payload = {key: redact_pii(str(value)) if isinstance(value, str) else value
                    for key, value in payload.items()}
    action_id = create_approval(user_id, action, safe_payload)
    return {"status": "PENDING_APPROVAL", "action_id": action_id,
            "answer": "This operation is waiting for human approval. No external action has been performed."}


def _plan(message):
    low = message.lower()
    if any(term in low for term in ["draft an email", "send an email", "email to", "send email"]):
        recipient_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", message)
        recipient = recipient_match.group(0) if recipient_match else "not-specified"
        return [("draft_email", {"recipient": recipient, "subject": "Business follow-up",
                                 "body": redact_pii(message)})]
    if any(term in low for term in ["update crm", "update customer", "change customer record"]):
        customer_match = re.search(
            r"\bcustomer(?:\s+record)?(?:\s+id)?\s*[:#-]?\s+([A-Za-z0-9_-]{3,})\b",
            message, re.I
        )
        customer_id = customer_match.group(1) if customer_match else "demo-customer"
        if customer_id.lower() in {"status", "record", "account", "in", "to", "with"}:
            customer_id = "demo-customer"
        status_match = re.search(r"\bstatus\s+(?:to|=)\s*([A-Za-z_-]+)", message, re.I)
        status = status_match.group(1) if status_match else "reviewed"
        return [("update_crm", {"customer_id": customer_id,
                                "status": status, "note": redact_pii(message)})]

    plan = []
    if any(term in low for term in ["sales", "revenue", "transaction total"]):
        month = next((m for m in ["January","February","March","April","May","June",
                                  "July","August","September","October","November","December"]
                      if m.lower() in low), "")
        plan.append(("query_sales", {"month": month}))
    if any(term in low for term in ["churn", "customer risk"]):
        numbers = re.findall(r"\d+(?:\.\d+)?", message)
        data = {"tenure_months": float(numbers[0]) if numbers else 12,
                "monthly_spend": float(numbers[1]) if len(numbers)>1 else 50,
                "support_tickets": float(numbers[2]) if len(numbers)>2 else 1,
                "contract": "month-to-month" if "month-to-month" in low else "annual"}
        plan.append(("analyze_customer_or_ticket", {"kind": "churn", "data": data}))
    elif any(term in low for term in ["ticket", "refund", "cannot login", "charged twice", "support issue"]):
        plan.append(("analyze_customer_or_ticket", {"kind": "ticket", "data": {"text": message}}))
    if "external api" in low or "external lookup" in low:
        resource = "user" if "user" in low else "todo"
        plan.append(("external_api_lookup", {"resource": resource}))
    knowledge_terms = ["policy", "procedure", "travel", "expense", "security",
                       "refund", "privacy", "incident", "crm", "approval"]
    if any(term in low for term in knowledge_terms) or not plan:
        plan.append(("search_knowledge", {"query": message}))
    return plan


def run(message, user_id="demo"):
    check_prompt(message)
    now = time.time()
    recent = _agent_runs[user_id]
    while recent and now - recent[0] >= 3600:
        recent.popleft()
    if len(recent) >= MAX_AGENT_RUNS_PER_HOUR:
        raise HTTPException(status_code=429, detail="Agent hourly run limit reached.")
    recent.append(now)
    if estimate_tokens(message) > MAX_AGENT_TOKEN_BUDGET:
        raise HTTPException(status_code=413, detail="Agent token budget exceeded.")
    memory = get_agent_memory(user_id, limit=10)
    low = message.lower()
    if any(term in low for term in ["what do you remember", "what did we discuss",
                                    "what was my last request", "recall our last"]):
        if memory:
            recalled = "\n".join(item["content"] for item in memory[-5:])
            return {"status": "COMPLETED", "answer": recalled,
                    "memory_used": True, "steps": [{"step": 1, "tool": "long_term_memory",
                    "status": "completed", "observation": "Retrieved saved user interaction summaries."}]}
        return {"status": "COMPLETED", "answer": "No previous agent interactions are stored for this user.",
                "memory_used": False, "steps": []}

    import decimal
    calculation = re.search(
        r"(?:calculate|what is|compute)?\s*(\d+(?:\.\d+)?)\s*%\s*of\s*([\d,]+(?:\.\d+)?)",
        message,
        re.I
    )
    if calculation:
        percentage = decimal.Decimal(calculation.group(1))
        amount = decimal.Decimal(calculation.group(2).replace(",", ""))
        total = amount * percentage / decimal.Decimal("100")
        answer_text = f"{percentage}% of {amount:,.2f} = {total:,.2f}"
        audit(user_id, "agent_run", "Local percentage calculation completed")
        save_agent_memory(user_id, f"User request: {redact_pii(message)}\\nAgent result: {answer_text}")
        return {
            "status": "COMPLETED",
            "answer": answer_text,
            "result": {"percentage": float(percentage), "amount": float(amount), "result": float(total)},
            "sources": [],
            "steps": [{"step": 1, "tool": "local_calculation", "status": "completed",
                       "observation": "Calculated using Decimal arithmetic."}],
            "reasoning_summary": "Handled deterministic arithmetic locally without knowledge retrieval.",
            "iterations": 1,
            "max_iterations": min(MAX_AGENT_ITERATIONS, 15),
            "memory_used": bool(memory),
            "memory_entries_available": len(memory),
            "token_estimate": estimate_tokens(message + answer_text),
            "token_budget": MAX_AGENT_TOKEN_BUDGET,
            "local_model_provider_cost_usd": 0.0,
            "tool_schemas": TOOL_SCHEMAS
        }

    plan = _plan(message)
    steps, observations = [], []
    max_steps = min(MAX_AGENT_ITERATIONS, 15)
    for index, (tool_name, arguments) in enumerate(plan[:max_steps], start=1):
        if tool_name not in TOOL_SCHEMAS:
            steps.append({"step": index, "tool": tool_name, "status": "blocked",
                          "observation": "Tool is not registered."})
            continue
        if tool_name in {"draft_email", "update_crm"}:
            action = "mock_email" if tool_name == "draft_email" else "mock_crm_update"
            pending = _approval(user_id, action, arguments)
            steps.append({"step": index, "tool": tool_name, "status": "awaiting_approval",
                          "observation": "Human approval is required before the mock action."})
            audit(user_id, "agent_run", f"{tool_name} approval requested")
            save_agent_memory(user_id, f"User requested: {redact_pii(message)}\nStatus: waiting for approval.")
            return {**pending, "steps": steps, "tool_schemas": TOOL_SCHEMAS,
                    "reasoning_summary": "A write/send request was detected and safely paused.",
                    "memory_used": bool(memory)}
        try:
            if tool_name == "query_sales":
                result = _tool_sales(**arguments)
            elif tool_name == "search_knowledge":
                result = _tool_knowledge(**arguments)
            elif tool_name == "analyze_customer_or_ticket":
                result = _tool_analysis(**arguments)
            else:
                result = _tool_external(**arguments)
            observations.append({"tool": tool_name, "result": result})
            steps.append({"step": index, "tool": tool_name, "status": "completed",
                          "observation": "Tool executed successfully."})
        except Exception as exc:
            steps.append({"step": index, "tool": tool_name, "status": "recovered_error",
                          "observation": f"{type(exc).__name__}: {str(exc)[:300]}"})
            observations.append({"tool": tool_name,
                                 "result": {"error": "Tool failed; the agent recorded the error and stopped safely."}})
            break

    answer_parts = []
    combined_sources = []
    for item in observations:
        tool_name, result = item["tool"], item["result"]
        if tool_name == "query_sales":
            answer_parts.append(f"Sales result: {result.get('revenue', 0):,.2f} across {result.get('rows', 0)} rows.")
        elif tool_name == "search_knowledge":
            answer_parts.append(result.get("answer", "No knowledge answer was returned."))
            combined_sources.extend(result.get("sources", []))
        else:
            answer_parts.append(f"{tool_name}: {json.dumps(result, ensure_ascii=False)}")
    answer_text = "\n\n".join(answer_parts) if answer_parts else "No tool produced a result."
    if estimate_tokens(answer_text) + estimate_tokens(message) > MAX_AGENT_TOKEN_BUDGET:
        answer_text = answer_text[:max(100, MAX_AGENT_TOKEN_BUDGET * 3)]
    audit(user_id, "agent_run", json.dumps({"tools": [x[0] for x in plan], "steps": len(steps)}))
    save_agent_memory(user_id, f"User request: {redact_pii(message)}\nAgent result: {redact_pii(answer_text)}")
    return {"status": "COMPLETED" if observations and not any("error" in item["result"] for item in observations) else "PARTIAL",
            "answer": answer_text, "result": observations[-1]["result"] if observations else {},
            "sources": combined_sources, "steps": steps,
            "reasoning_summary": "Selected registered tools, executed them in sequence, and recorded each observation.",
            "iterations": len(steps), "max_iterations": max_steps,
            "memory_used": bool(memory), "memory_entries_available": len(memory),
            "token_estimate": estimate_tokens(message + answer_text),
            "token_budget": MAX_AGENT_TOKEN_BUDGET,
            "local_model_provider_cost_usd": 0.0,
            "tool_schemas": TOOL_SCHEMAS}



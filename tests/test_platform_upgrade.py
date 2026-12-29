import json
from pathlib import Path
import pandas as pd
from app.analytics import DataIngestionPipeline
from app.ml import CustomerFeatureEngineer
from app.rag import chunks
from app.agent import TOOL_SCHEMAS

HEADERS = {"x-api-key": "local-dev-key"}


def test_data_pipeline_supports_all_join_types(client):
    pipeline = DataIngestionPipeline()
    left = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
    right = pd.DataFrame({"id": [2, 3], "name": ["two", "three"]})
    assert len(pipeline.join(left, right, "id", "inner")) == 1
    assert len(pipeline.join(left, right, "id", "left")) == 2
    assert len(pipeline.join(left, right, "id", "outer")) == 3


def test_feature_engineering_creates_interaction_and_log_features(client):
    source = pd.DataFrame([{
        "tenure_months": 10, "monthly_spend": 50,
        "support_tickets": 2, "contract": "annual"
    }])
    result = CustomerFeatureEngineer().fit_transform(source)
    assert result.iloc[0]["tenure_spend_interaction"] == 500
    assert result.iloc[0]["log_monthly_spend"] > 0


def test_rag_indexes_mixed_formats_and_deduplicates_policy_repeats(client):
    docs = chunks(force_reload=True)
    types = {item["document_type"] for item in docs}
    assert {"txt", "pdf", "docx", "json", "csv"}.issubset(types)
    assert len(docs) < 56  # repeated policy bodies are consolidated with source aliases


def test_agent_registers_six_json_schema_tools(client):
    assert len(TOOL_SCHEMAS) == 6
    assert all(schema["type"] == "object" for schema in TOOL_SCHEMAS.values())


def test_agent_tools_endpoint(client):
    response = client.get("/agent/tools", headers=HEADERS)
    assert response.status_code == 200
    assert len(response.json()["tools"]) == 6


def test_approved_email_is_only_queued_in_local_mock_outbox(client):
    run_response = client.post("/agent/run", headers=HEADERS, json={
        "message": "Draft an email to finance@example.com about monthly close",
        "user_id": "upgrade-test"
    })
    assert run_response.status_code == 200
    payload = run_response.json()
    assert payload["status"] == "PENDING_APPROVAL"
    approval_id = payload["action_id"]
    approve_response = client.post(f"/agent/approve/{approval_id}", headers=HEADERS,
        json={"decision": "approve", "reviewer": "test-reviewer"})
    assert approve_response.status_code == 200
    result = approve_response.json()
    assert result["status"] == "APPROVE"
    assert result["execution"]["effect"] == "mock_email_queued"
    assert result["external_email_sent"] is False
    second = client.post(f"/agent/approve/{approval_id}", headers=HEADERS,
        json={"decision": "approve", "reviewer": "test-reviewer"})
    assert second.status_code == 409


def test_agent_sales_tool_returns_aggregated_sales(client):
    response = client.post("/agent/run", headers=HEADERS, json={
        "message": "Show total sales revenue", "user_id": "upgrade-test-sales"
    })
    assert response.status_code == 200
    assert response.json()["status"] == "COMPLETED"
    assert response.json()["result"]["revenue"] > 0


def test_document_output_has_explicit_heuristic_score_type(client):
    response = client.post("/analyze/document", headers=HEADERS, json={
        "text": "Asha Rao\nPython SQL FastAPI\nExperience in data engineering.",
        "document_type": "resume"
    })
    assert response.status_code == 200
    body = response.json()
    assert body["score_type"] == "keyword_coverage_heuristic_not_a_hiring_decision"
    assert body["candidate_name"] == "Asha Rao"


def test_chat_stream_returns_text_and_persists_history(client):
    response = client.post("/chat", headers=HEADERS, json={
        "query": "What is the domestic travel policy?", "session_id": "upgrade-test-chat"
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "Sources:" in response.text


def test_agent_persists_and_recalls_long_term_memory(client):
    first = client.post("/agent/run", headers=HEADERS, json={
        "message": "Show total sales revenue", "user_id": "memory-test-user"
    })
    assert first.status_code == 200
    recall = client.post("/agent/run", headers=HEADERS, json={
        "message": "What do you remember about my last request?",
        "user_id": "memory-test-user"
    })
    assert recall.status_code == 200
    assert recall.json()["memory_used"] is True
    assert "sales revenue" in recall.json()["answer"].lower()


def test_agent_can_run_multiple_read_only_tools_in_one_request(client):
    response = client.post("/agent/run", headers=HEADERS, json={
        "message": "Show sales revenue and explain the travel policy",
        "user_id": "multi-tool-test-user"
    })
    assert response.status_code == 200
    body = response.json()
    assert len(body["steps"]) == 2
    assert {step["tool"] for step in body["steps"]} == {"query_sales", "search_knowledge"}



def test_approved_crm_update_changes_only_local_mock_table(client):
    response = client.post("/agent/run", headers=HEADERS, json={
        "message": "Update CRM customer CUST123 status to active",
        "user_id": "crm-approval-test"
    })
    assert response.status_code == 200
    action_id = response.json()["action_id"]
    approval = client.post(f"/agent/approve/{action_id}", headers=HEADERS,
        json={"decision": "approve", "reviewer": "test-reviewer"})
    assert approval.status_code == 200
    assert approval.json()["execution"]["effect"] == "mock_crm_record_updated"
    from app.db import connect
    with connect() as connection:
        row = connection.execute("SELECT status FROM crm_mock WHERE customer_id=?",
                                 ("CUST123",)).fetchone()
    assert row["status"] == "active"


def test_rejected_email_is_not_queued(client):
    response = client.post("/agent/run", headers=HEADERS, json={
        "message": "Draft an email to operations@example.com",
        "user_id": "reject-approval-test"
    })
    action_id = response.json()["action_id"]
    rejected = client.post(f"/agent/approve/{action_id}", headers=HEADERS,
        json={"decision": "reject", "reviewer": "test-reviewer"})
    assert rejected.status_code == 200
    assert rejected.json()["execution"]["effect"] == "rejected_no_action"

def test_rag_prefers_local_generation(monkeypatch):
    import app.rag as rag

    hits = [{
        "text": "Employees must obtain manager approval before travel.",
        "source": "travel.txt",
        "page": 1,
        "score": 0.9,
        "bm25_score": 2.0,
        "source_aliases": ["travel.txt"]
    }]

    monkeypatch.setattr(rag, "retrieve", lambda query, top_k: hits)
    monkeypatch.setattr(
        rag, "_generate_grounded_answer",
        lambda query, documents: "Manager approval is required before travel. [travel.txt]"
    )
    monkeypatch.setattr(
        rag, "_extractive_grounded_answer",
        lambda query, documents: (_ for _ in ()).throw(
            AssertionError("Extractive answer ran before local generation")
        )
    )

    result = rag.answer("What approval is required before travel?")

    assert result["generation_method"] == "local_ollama_grounded"
    assert "Manager approval" in result["answer"]


def test_rag_uses_extractive_answer_when_local_generation_fails(monkeypatch):
    import app.rag as rag

    hits = [{
        "text": "Employees must obtain manager approval before travel.",
        "source": "travel.txt",
        "page": 1,
        "score": 0.9,
        "bm25_score": 2.0,
        "source_aliases": ["travel.txt"]
    }]

    monkeypatch.setattr(rag, "retrieve", lambda query, top_k: hits)

    def failed_generation(query, documents):
        raise RuntimeError("Ollama unavailable")

    monkeypatch.setattr(rag, "_generate_grounded_answer", failed_generation)

    result = rag.answer("What approval is required before travel?")

    assert result["generation_method"] == "extractive_grounded"
    assert "manager approval" in result["answer"].lower()


def test_rag_normalizes_escaped_newlines_in_text_documents(tmp_path):
    from app.rag import _read_documents

    document = tmp_path / "escaped.txt"
    document.write_text(
        r"Travel Policy\n\nManager approval is required.\n",
        encoding="utf-8"
    )

    records = _read_documents(tmp_path)

    assert records
    assert "\\n" not in records[0]["text"]
    assert "\n" in records[0]["text"]
    assert "Manager approval is required." in records[0]["text"]

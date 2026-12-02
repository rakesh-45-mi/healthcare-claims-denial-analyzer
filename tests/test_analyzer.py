"""Automated verification tests for SQLite analytics, PDF RAG retrieval, and FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import app
from app.database import get_dashboard_analytics, get_historical_patterns, list_claims
from app.rag_pipeline import PolicyRAGPipeline

client = TestClient(app)


def test_sqlite_dataset_loaded() -> None:
    analytics = get_dashboard_analytics()
    assert analytics["total_claims"] >= 200
    assert analytics["denied_claims"] > 0
    assert analytics["approved_claims"] > 0
    assert len(analytics["by_payer"]) == 4


def test_rag_policy_ingestion_and_retrieval() -> None:
    rag = PolicyRAGPipeline(use_chroma=False)
    info = rag.ingest(force_reindex=True)
    assert info["files_indexed"] == 4
    assert info["chunks_indexed"] >= 8

    hits = rag.retrieve(
        query="MRI Lumbar Spine CPT 72148 prior authorization CO-197",
        payer="UnitedHealthcare Commercial",
        top_k=3,
    )
    assert len(hits) == 3
    assert any("uhc_imaging_prior_auth_policy.pdf" in h["source_file"] for h in hits)


def test_historical_patterns_query() -> None:
    denied = list_claims(status="Denied", limit=5)
    assert len(denied) > 0
    sample = denied[0]
    patterns = get_historical_patterns(
        payer=sample["payer"],
        cpt_code=sample["cpt_code"],
        denial_code=sample["denial_code"],
        exclude_claim_id=sample["claim_id"],
    )
    assert patterns["payer_total_claims"] > 0
    assert len(patterns["similar_claims"]) > 0


def test_fastapi_health_and_analytics() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    an = client.get("/analytics")
    assert an.status_code == 200
    assert an.json()["total_claims"] == 250


def test_fastapi_analyze_existing_denied_claim() -> None:
    denied = list_claims(status="Denied", limit=1)
    claim_id = denied[0]["claim_id"]

    resp = client.post("/analyze-denial", json={"claim_id": claim_id, "llm_provider": "offline"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["claim"]["claim_id"] == claim_id
    assert len(body["retrieved_policies"]) >= 1
    assert body["root_cause_analysis"]["primary_cause"]
    assert claim_id in body["appeal_letter"]


def test_fastapi_analyze_custom_denied_claim() -> None:
    payload = {
        "payer": "Aetna Clinical Policy",
        "cpt_code": "99214",
        "cpt_description": "Established Patient Office Visit (Level 4)",
        "icd10_code": "E11.9",
        "denial_code": "CO-29",
        "denial_reason": "The time limit for filing has expired",
        "billed_amount": 260.0,
        "clinical_notes": "Submitted electronically via clearinghouse within 45 days; 277CA report available.",
        "llm_provider": "offline",
    }
    resp = client.post("/analyze-denial", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["claim"]["payer"] == "Aetna Clinical Policy"
    assert any("aetna_timely_filing" in p["source_file"] for p in body["retrieved_policies"])
    assert "CO-29" in body["appeal_letter"]

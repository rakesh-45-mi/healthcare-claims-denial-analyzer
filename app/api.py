"""FastAPI backend for the Healthcare Claims & Denial Analyzer."""

from __future__ import annotations

from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.database import (
    get_claim_by_id,
    get_dashboard_analytics,
    get_historical_patterns,
    list_claims,
)
from app.llm_analyzer import analyze_claim_denial
from app.rag_pipeline import get_rag_pipeline
from app.schemas import (
    AnalyzeDenialRequest,
    AnalyzeDenialResponse,
    ClaimRecord,
    IngestResponse,
    PolicyChunk,
    RootCauseAnalysis,
)

app = FastAPI(
    title="Healthcare Claims & Denial Analyzer API",
    description="RAG + SQL + LLM API for analyzing medical insurance claim denials and drafting policy-grounded appeal letters.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    rag = get_rag_pipeline()
    return {"status": "ok", "vector_backend": rag.backend_name}


@app.get("/claims")
def api_list_claims(
    status: Optional[str] = Query(default=None, description="Filter by Approved or Denied"),
    payer: Optional[str] = Query(default=None),
    denial_code: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict]:
    return list_claims(status=status, payer=payer, denial_code=denial_code, limit=limit)


@app.get("/claims/{claim_id}")
def api_get_claim(claim_id: str) -> dict:
    claim = get_claim_by_id(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found.")
    return claim


@app.get("/analytics")
def api_analytics() -> dict:
    return get_dashboard_analytics()


@app.get("/policies")
def api_list_policies() -> dict:
    rag = get_rag_pipeline()
    return {
        "backend": rag.backend_name,
        "policy_files": rag.list_policy_files(),
    }


@app.post("/ingest-policies", response_model=IngestResponse)
def api_ingest_policies(force_reindex: bool = Query(default=True)) -> IngestResponse:
    rag = get_rag_pipeline()
    result = rag.ingest(force_reindex=force_reindex)
    return IngestResponse(**result)


@app.get("/policies/search")
def api_search_policies(
    q: str = Query(..., min_length=2),
    payer: Optional[str] = Query(default=None),
    top_k: int = Query(default=4, ge=1, le=10),
) -> dict:
    rag = get_rag_pipeline()
    hits = rag.retrieve(query=q, payer=payer, top_k=top_k)
    return {"query": q, "backend": rag.backend_name, "results": hits}


@app.post("/analyze-denial", response_model=AnalyzeDenialResponse)
def api_analyze_denial(req: AnalyzeDenialRequest) -> AnalyzeDenialResponse:
    if req.claim_id:
        record = get_claim_by_id(req.claim_id)
        if not record:
            raise HTTPException(status_code=404, detail=f"Claim '{req.claim_id}' not found in SQLite.")
        if record["status"] != "Denied":
            raise HTTPException(
                status_code=400,
                detail=f"Claim '{req.claim_id}' has status '{record['status']}'. Select a Denied claim.",
            )
    else:
        missing = [
            f
            for f in ("payer", "cpt_code", "icd10_code", "denial_code", "denial_reason")
            if not getattr(req, f)
        ]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Provide either 'claim_id' or all required custom fields: {', '.join(missing)}.",
            )
        record = ClaimRecord(
            claim_id="CLM-CUSTOM-001",
            payer=req.payer or "",
            cpt_code=req.cpt_code or "",
            cpt_description=req.cpt_description or f"Procedure {req.cpt_code}",
            icd10_code=req.icd10_code or "",
            denial_code=req.denial_code or "",
            denial_reason=req.denial_reason or "",
            billed_amount=req.billed_amount if req.billed_amount is not None else 1500.0,
            service_date=req.service_date or "2025-10-15",
            submission_date=req.submission_date or "2025-11-01",
            prior_auth_number=req.prior_auth_number or "MISSING",
            provider_name=req.provider_name or "Attending Physician",
            clinical_notes=req.clinical_notes or "",
        ).model_dump()

    patterns = get_historical_patterns(
        payer=record["payer"],
        cpt_code=record["cpt_code"],
        denial_code=record["denial_code"],
        exclude_claim_id=req.claim_id,
    )

    rag = get_rag_pipeline()
    rag_query = (
        f"{record['payer']} CPT {record['cpt_code']} {record['cpt_description']} "
        f"ICD-10 {record['icd10_code']} {record['denial_code']} {record['denial_reason']} appeal"
    )
    retrieved = rag.retrieve(query=rag_query, payer=record["payer"], top_k=req.top_k_policies)

    analysis_payload, engine_used = analyze_claim_denial(
        claim=record,
        historical_patterns=patterns,
        retrieved_policies=retrieved,
        provider_override=req.llm_provider,
    )

    return AnalyzeDenialResponse(
        claim=ClaimRecord(**record),
        historical_patterns=patterns,
        retrieved_policies=[PolicyChunk(**p) for p in retrieved],
        root_cause_analysis=RootCauseAnalysis(**analysis_payload["root_cause_analysis"]),
        appeal_letter=analysis_payload["appeal_letter"],
        llm_engine_used=engine_used,
        vector_backend_used=rag.backend_name,
    )

"""Pydantic request and response models for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class ClaimRecord(BaseModel):
    claim_id: str
    patient_id: str = "PAT-CUSTOM"
    patient_age: int = 45
    payer: str
    provider_name: str = "Attending Physician"
    provider_specialty: str = "General Medicine"
    provider_npi: str = "1000000000"
    cpt_code: str
    cpt_description: str = ""
    icd10_code: str
    service_date: str = "2025-10-15"
    submission_date: str = "2025-11-01"
    days_to_submit: int = 17
    billed_amount: float = 1500.0
    paid_amount: float = 0.0
    prior_auth_number: str = "MISSING"
    status: str = "Denied"
    denial_code: str
    denial_reason: str
    appeal_outcome: str = "Pending"
    clinical_notes: str = ""


class AnalyzeDenialRequest(BaseModel):
    claim_id: Optional[str] = Field(
        default=None,
        description="Existing Claim ID from SQLite (e.g., CLM-2025-0002). If omitted, custom claim fields are used.",
    )
    payer: Optional[str] = None
    cpt_code: Optional[str] = None
    cpt_description: Optional[str] = None
    icd10_code: Optional[str] = None
    denial_code: Optional[str] = None
    denial_reason: Optional[str] = None
    billed_amount: Optional[float] = None
    service_date: Optional[str] = None
    submission_date: Optional[str] = None
    prior_auth_number: Optional[str] = None
    provider_name: Optional[str] = None
    clinical_notes: Optional[str] = None
    top_k_policies: int = Field(default=4, ge=1, le=10)
    llm_provider: Optional[str] = Field(
        default=None,
        description="Optional override: auto | gemini | openai | offline",
    )


class PolicyChunk(BaseModel):
    chunk_id: str
    source_file: str
    page: int
    score: float
    text: str


class RootCauseAnalysis(BaseModel):
    summary: str
    primary_cause: str
    risk_level: str
    policy_citations: list[str]
    recommended_actions: list[str]
    required_documentation: list[str]


class AnalyzeDenialResponse(BaseModel):
    claim: ClaimRecord
    historical_patterns: dict[str, Any]
    retrieved_policies: list[PolicyChunk]
    root_cause_analysis: RootCauseAnalysis
    appeal_letter: str
    llm_engine_used: str
    vector_backend_used: str


class IngestResponse(BaseModel):
    status: str
    backend: str
    files_indexed: int
    chunks_indexed: int

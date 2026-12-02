"""LLM-powered root-cause analysis and automated appeal letter generator.

Supports:
- Google Gemini API (`google-genai`) when GEMINI_API_KEY is configured
- OpenAI API (`openai`) when OPENAI_API_KEY is configured
- Offline Policy-Grounded Engine (zero-key deterministic fallback)
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Optional

from app.config import GEMINI_API_KEY, GEMINI_MODEL, LLM_PROVIDER, OPENAI_API_KEY, OPENAI_MODEL

POLICY_ID_RE = re.compile(r"\b(?:UHC|BCBS|AET|CIG)-[A-Z]+-\d{4}-\d{3}\b")

DENIAL_PLAYBOOK = {
    "CO-197": {
        "primary_cause": "Missing or unlinked pre-service Prior Authorization (CARC CO-197).",
        "risk_level": "High",
        "actions": [
            "Verify whether an authorization was obtained under a slightly different CPT code or date range in the payer portal.",
            "If urgent clinical circumstances prevented pre-service approval, submit a retroactive authorization request within the payer's retro window.",
            "Attach the radiology/procedure order and physician clinical justification to a formal first-level appeal.",
        ],
        "docs": [
            "Prior Authorization portal submission confirmation or retroactive PA request",
            "Signed physician order and clinical progress notes",
            "Remittance Advice (ERA/835) showing CARC CO-197",
        ],
    },
    "CO-50": {
        "primary_cause": "Insufficient clinical documentation supporting Medical Necessity (CARC CO-50).",
        "risk_level": "High",
        "actions": [
            "Audit progress notes to confirm conservative therapy duration (e.g., 6–12 weeks PT/NSAIDs) or red-flag criteria are explicitly documented.",
            "Request a Peer-to-Peer (P2P) review with the payer's Medical Director if clinical urgency applies.",
            "Submit a clinical appeal package mapping patient findings point-by-point against the cited payer policy.",
        ],
        "docs": [
            "Complete clinical progress notes & conservative therapy log (PT/medication history)",
            "Diagnostic imaging or lab reports supporting severity",
            "Peer-reviewed clinical guidelines or Letter of Medical Necessity",
        ],
    },
    "CO-29": {
        "primary_cause": "Claim received past the payer's contractual Timely Filing Limit (CARC CO-29).",
        "risk_level": "Medium",
        "actions": [
            "Pull the clearinghouse 277CA acceptance report or EDI batch transmission log for the initial submission.",
            "Verify whether coordination of benefits (COB) with a primary payer extends the filing deadline.",
            "Submit a Timely Filing appeal with verifiable Proof of Timely Filing (POTF).",
        ],
        "docs": [
            "Clearinghouse 277CA acceptance report or EDI transmission log",
            "Primary payer EOB (if Coordination of Benefits applies)",
            "Original CMS-1500/UB-04 claim form",
        ],
    },
    "CO-11": {
        "primary_cause": "Submitted ICD-10 diagnosis code does not align with the billed CPT procedure (CARC CO-11).",
        "risk_level": "Medium",
        "actions": [
            "Review the physician's encounter note to confirm the clinically accurate primary and secondary ICD-10 codes.",
            "Validate the corrected ICD-10 to CPT crosswalk against payer LCD/NCD guidelines.",
            "Submit a Corrected Claim (Frequency Code 7) referencing the original claim control number.",
        ],
        "docs": [
            "Updated CMS-1500 Corrected Claim (Frequency Code 7)",
            "Signed encounter/operative note substantiating the corrected ICD-10 code",
            "Original Remittance Advice (RA)",
        ],
    },
    "CO-16": {
        "primary_cause": "Incomplete billing information or missing required CPT modifier (CARC CO-16).",
        "risk_level": "Low",
        "actions": [
            "Check for missing anatomical/laterality modifiers (RT/LT) or distinct procedural modifiers (25/59).",
            "Attach missing operative or clinical documentation requested on the remittance advice.",
            "Resubmit as a Corrected Claim (Frequency Code 7) within the payer's correction window.",
        ],
        "docs": [
            "Corrected claim with required modifier(s) (e.g., 25, 59, RT, LT)",
            "Operative report or distinct E/M clinical documentation",
        ],
    },
    "OA-242": {
        "primary_cause": "Out-of-network rendering provider billed without an approved network exception (CARC OA-242).",
        "risk_level": "High",
        "actions": [
            "Determine if the encounter qualified under emergency / No Surprises Act protections.",
            "Document in-network specialist unavailability (network adequacy gap within 30 miles / 15 business days) or continuity-of-care eligibility.",
            "File a formal network exception appeal citing the payer's out-of-network exception policy.",
        ],
        "docs": [
            "Network gap exception documentation or referral records",
            "Emergency department / urgent clinical triage notes (if applicable)",
            "Provider credentialing / NPI verification details",
        ],
    },
}


def _extract_policy_citations(retrieved_policies: list[dict[str, Any]]) -> list[str]:
    citations: list[str] = []
    seen = set()
    for ch in retrieved_policies:
        ids = POLICY_ID_RE.findall(ch["text"])
        label = (
            f"{ids[0]} ({ch['source_file']}, p.{ch['page']})"
            if ids
            else f"{ch['source_file']} (p.{ch['page']})"
        )
        if label not in seen:
            seen.add(label)
            citations.append(label)
    return citations or ["Payer Clinical Coverage Policy (no matching PDF indexed)"]


def _build_prompt(
    claim: dict[str, Any],
    historical_patterns: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
) -> str:
    policy_block = "\n\n".join(
        f"[Source: {p['source_file']} | Page {p['page']} | Score {p['score']}]\n{p['text']}"
        for p in retrieved_policies
    )
    return f"""You are a Senior Healthcare Revenue Cycle & Denials Management AI Specialist.
Analyze the denied medical insurance claim below using BOTH the SQL historical patterns and the retrieved payer policy rules.

CLAIM DETAILS:
{json.dumps(claim, indent=2)}

HISTORICAL SQL PATTERNS:
{json.dumps(historical_patterns, indent=2)}

RETRIEVED PAYER POLICY EXCERPTS (RAG):
{policy_block}

Return ONLY valid JSON matching this exact schema:
{{
  "root_cause_analysis": {{
    "summary": "2-3 sentence root-cause explanation connecting claim facts, SQL trend, and payer policy.",
    "primary_cause": "Short headline of the primary denial root cause.",
    "risk_level": "High | Medium | Low",
    "policy_citations": ["List of cited policy IDs and filenames"],
    "recommended_actions": ["3-4 concrete remediation steps"],
    "required_documentation": ["3-4 specific documents to attach to the appeal"]
  }},
  "appeal_letter": "Complete, formal, ready-to-send medical claim appeal letter referencing the Claim ID, Patient ID, Service Date, CPT/ICD-10 codes, CARC denial code, cited payer policy ID, clinical rationale, and formal request for claim reprocessing."
}}
"""


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _call_gemini(prompt: str) -> dict[str, Any]:
    from google import genai  # type: ignore

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    return _parse_json_response(response.text)


def _call_openai(prompt: str) -> dict[str, Any]:
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are an expert healthcare revenue cycle denial analyst. Output strict JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return _parse_json_response(response.choices[0].message.content or "{}")


def _offline_generate(
    claim: dict[str, Any],
    historical_patterns: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
) -> dict[str, Any]:
    denial_code = claim.get("denial_code", "CO-50")
    playbook = DENIAL_PLAYBOOK.get(
        denial_code,
        {
            "primary_cause": f"Claim denied under {denial_code}: {claim.get('denial_reason', 'Unspecified denial')}.",
            "risk_level": "Medium",
            "actions": [
                "Review the Remittance Advice and payer clinical policy criteria.",
                "Gather supporting clinical documentation and submit a formal first-level appeal.",
            ],
            "docs": ["Remittance Advice (ERA/835)", "Clinical encounter notes", "Signed physician order"],
        },
    )
    citations = _extract_policy_citations(retrieved_policies)
    top_policy_excerpt = retrieved_policies[0]["text"][:320] if retrieved_policies else "No policy text retrieved."

    summary = (
        f"Claim {claim['claim_id']} for {claim['cpt_description'] or claim['cpt_code']} "
        f"(ICD-10: {claim['icd10_code']}, Billed: ${claim['billed_amount']:,.2f}) was denied by "
        f"{claim['payer']} under {denial_code} ({claim['denial_reason']}). "
        f"Historically in our SQL database, {claim['payer']} has a {historical_patterns['payer_denial_rate_pct']}% "
        f"denial rate and {denial_code} appeals achieve a {historical_patterns['denial_code_overturn_rate_pct']}% "
        f"overturn rate. Grounded in {citations[0]}, this denial is addressable through targeted documentation and appeal."
    )

    today_str = date.today().strftime("%B %d, %Y")
    docs_bullets = "\n".join(f"  - {d}" for d in playbook["docs"])
    appeal_letter = f"""Date: {today_str}

To: Claims Appeals & Reconsideration Department
Payer: {claim['payer']}

Re: Formal First-Level Claim Denial Appeal — Claim ID: {claim['claim_id']}
Patient ID: {claim['patient_id']} (Age: {claim['patient_age']})
Provider: {claim['provider_name']} (NPI: {claim['provider_npi']})
Date of Service: {claim['service_date']} | Submission Date: {claim['submission_date']}
Procedure (CPT): {claim['cpt_code']} — {claim['cpt_description'] or 'Medical Procedure'}
Diagnosis (ICD-10): {claim['icd10_code']}
Billed Amount: ${claim['billed_amount']:,.2f}
Denial Code / Reason: {denial_code} — {claim['denial_reason']}

Dear Appeals Review Committee,

We are formally requesting reconsideration and reversal of the adverse determination issued on Claim {claim['claim_id']} under reason code {denial_code} ({claim['denial_reason']}).

Clinical & Policy Justification:
Per {citations[0]}, we have reviewed the governing coverage guidelines and confirmed that the rendered service ({claim['cpt_code']}) for diagnosis {claim['icd10_code']} satisfies clinical and administrative standards. Relevant policy provision excerpted for review:
"{top_policy_excerpt}..."

Case-Specific Context:
- Prior Authorization Reference: {claim.get('prior_auth_number', 'N/A')}
- Clinical Notes: {claim.get('clinical_notes') or 'Supporting medical record documentation is enclosed.'}

Enclosed Supporting Documentation:
{docs_bullets}

Based on the enclosed documentation and governing policy {citations[0]}, we respectfully request that {claim['payer']} overturn this denial and reprocess Claim {claim['claim_id']} for full contractual reimbursement of ${claim['billed_amount']:,.2f}. Please contact our Revenue Cycle Appeals team if additional information or a Peer-to-Peer clinical review is required.

Sincerely,

{claim['provider_name']}
Revenue Cycle & Denials Management Team
NPI: {claim['provider_npi']}
"""

    return {
        "root_cause_analysis": {
            "summary": summary,
            "primary_cause": playbook["primary_cause"],
            "risk_level": playbook["risk_level"],
            "policy_citations": citations,
            "recommended_actions": playbook["actions"],
            "required_documentation": playbook["docs"],
        },
        "appeal_letter": appeal_letter.strip(),
    }


def analyze_claim_denial(
    claim: dict[str, Any],
    historical_patterns: dict[str, Any],
    retrieved_policies: list[dict[str, Any]],
    provider_override: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    """Run root-cause analysis and appeal drafting via Gemini, OpenAI, or Offline mode."""
    provider = (provider_override or LLM_PROVIDER or "auto").lower()
    prompt = _build_prompt(claim, historical_patterns, retrieved_policies)

    if provider in ("auto", "gemini") and GEMINI_API_KEY:
        try:
            return _call_gemini(prompt), f"gemini ({GEMINI_MODEL})"
        except Exception:
            if provider == "gemini":
                pass

    if provider in ("auto", "openai") and OPENAI_API_KEY:
        try:
            return _call_openai(prompt), f"openai ({OPENAI_MODEL})"
        except Exception:
            if provider == "openai":
                pass

    return _offline_generate(claim, historical_patterns, retrieved_policies), "offline-policy-grounded"

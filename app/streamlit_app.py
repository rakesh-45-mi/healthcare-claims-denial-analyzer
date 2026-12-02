"""Streamlit UI for the Healthcare Claims & Denial Analyzer (RAG + SQL + LLM)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import API_HOST, API_PORT, GEMINI_API_KEY, OPENAI_API_KEY
from app.database import (
    get_claim_by_id,
    get_dashboard_analytics,
    get_historical_patterns,
    list_claims,
)
from app.llm_analyzer import analyze_claim_denial
from app.rag_pipeline import get_rag_pipeline

st.set_page_config(
    page_title="Healthcare Claims & Denial Analyzer",
    page_icon="🏥",
    layout="wide",
)

DEFAULT_API_URL = f"http://{API_HOST}:{API_PORT}"


def _run_analysis_direct(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("claim_id"):
        record = get_claim_by_id(payload["claim_id"])
        if not record:
            raise ValueError(f"Claim {payload['claim_id']} not found.")
    else:
        record = {
            "claim_id": "CLM-CUSTOM-001",
            "patient_id": "PAT-CUSTOM",
            "patient_age": 52,
            "payer": payload["payer"],
            "provider_name": payload.get("provider_name") or "Attending Physician",
            "provider_specialty": "Specialist",
            "provider_npi": "1245678901",
            "cpt_code": payload["cpt_code"],
            "cpt_description": payload.get("cpt_description") or f"Procedure {payload['cpt_code']}",
            "icd10_code": payload["icd10_code"],
            "service_date": payload.get("service_date") or "2025-10-15",
            "submission_date": payload.get("submission_date") or "2025-11-01",
            "days_to_submit": 17,
            "billed_amount": float(payload.get("billed_amount") or 1850.0),
            "paid_amount": 0.0,
            "prior_auth_number": payload.get("prior_auth_number") or "MISSING",
            "status": "Denied",
            "denial_code": payload["denial_code"],
            "denial_reason": payload["denial_reason"],
            "appeal_outcome": "Pending",
            "clinical_notes": payload.get("clinical_notes") or "",
        }

    patterns = get_historical_patterns(
        payer=record["payer"],
        cpt_code=record["cpt_code"],
        denial_code=record["denial_code"],
        exclude_claim_id=payload.get("claim_id"),
    )
    rag = get_rag_pipeline()
    rag_query = (
        f"{record['payer']} CPT {record['cpt_code']} {record['cpt_description']} "
        f"ICD-10 {record['icd10_code']} {record['denial_code']} {record['denial_reason']} appeal"
    )
    retrieved = rag.retrieve(query=rag_query, payer=record["payer"], top_k=payload.get("top_k_policies", 4))
    llm_out, engine_used = analyze_claim_denial(
        claim=record,
        historical_patterns=patterns,
        retrieved_policies=retrieved,
        provider_override=payload.get("llm_provider"),
    )
    return {
        "claim": record,
        "historical_patterns": patterns,
        "retrieved_policies": retrieved,
        "root_cause_analysis": llm_out["root_cause_analysis"],
        "appeal_letter": llm_out["appeal_letter"],
        "llm_engine_used": engine_used,
        "vector_backend_used": rag.backend_name,
    }


def main() -> None:
    st.title("🏥 Healthcare Claims & Denial Analyzer")
    st.caption(
        "AI-powered Revenue Cycle & Denials Intelligence — combining SQLite claim history, "
        "ChromaDB Policy PDF RAG, and Gemini/OpenAI appeal drafting."
    )

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Execution Mode",
            ["Direct Python Engine", "FastAPI Backend"],
            index=0,
            help="Direct mode runs SQLite + RAG locally inside Streamlit. FastAPI mode calls the REST API.",
        )
        api_url = DEFAULT_API_URL
        if mode == "FastAPI Backend":
            api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)

        llm_choice = st.selectbox(
            "LLM Provider",
            ["auto", "gemini", "openai", "offline"],
            index=0,
            help="'auto' uses Gemini if GEMINI_API_KEY is set, else OpenAI, else Offline Policy-Grounded Mode.",
        )

        st.divider()
        st.subheader("Environment Status")
        st.write(f"Gemini API Key: {'✅ Configured' if GEMINI_API_KEY else '⚪ Not set'}")
        st.write(f"OpenAI API Key: {'✅ Configured' if OPENAI_API_KEY else '⚪ Not set'}")

        if st.button("🔄 Re-index Policy PDFs", use_container_width=True):
            if mode == "FastAPI Backend":
                resp = requests.post(f"{api_url}/ingest-policies", params={"force_reindex": True}, timeout=30)
                resp.raise_for_status()
                info = resp.json()
            else:
                info = get_rag_pipeline().ingest(force_reindex=True)
            st.success(f"Indexed {info['files_indexed']} PDFs ({info['chunks_indexed']} chunks) via {info['backend']}.")

    tab_dashboard, tab_analyzer, tab_rag = st.tabs(
        ["📊 Claims & Denials Dashboard", "🤖 Denial Analyzer & Appeal Generator", "📚 Policy RAG Explorer"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Dashboard
    # ------------------------------------------------------------------
    with tab_dashboard:
        if mode == "FastAPI Backend":
            analytics = requests.get(f"{api_url}/analytics", timeout=15).json()
            all_claims = requests.get(f"{api_url}/claims", params={"limit": 250}, timeout=15).json()
        else:
            analytics = get_dashboard_analytics()
            all_claims = list_claims(limit=250)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Claims", f"{analytics['total_claims']:,}")
        c2.metric("Denied Claims", f"{analytics['denied_claims']:,}", f"{analytics['denial_rate_pct']}% denial rate")
        c3.metric("Denied Revenue at Risk", f"${analytics['denied_billed']:,.2f}")
        c4.metric("Total Paid", f"${analytics['total_paid']:,.2f}")

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Denials by Payer")
            payer_df = pd.DataFrame(analytics["by_payer"])
            st.bar_chart(payer_df.set_index("payer")["denied"])
            st.dataframe(payer_df, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("Denials by CARC Reason Code")
            carc_df = pd.DataFrame(analytics["by_denial_code"])
            st.bar_chart(carc_df.set_index("denial_code")["count"])
            st.dataframe(carc_df, use_container_width=True, hide_index=True)

        st.subheader("Claims Explorer")
        claims_df = pd.DataFrame(all_claims)
        status_filter = st.multiselect("Filter by Status", ["Denied", "Approved"], default=["Denied", "Approved"])
        filtered = claims_df[claims_df["status"].isin(status_filter)] if not claims_df.empty else claims_df
        st.dataframe(
            filtered[
                [
                    "claim_id",
                    "payer",
                    "cpt_code",
                    "icd10_code",
                    "billed_amount",
                    "status",
                    "denial_code",
                    "appeal_outcome",
                    "service_date",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 2: AI Denial Analyzer & Appeal Generator
    # ------------------------------------------------------------------
    with tab_analyzer:
        st.subheader("Analyze a Denied Claim (SQL Patterns + Policy PDF RAG + LLM Appeal)")

        input_mode = st.radio(
            "Select Claim Source",
            ["Pick Existing Denied Claim from SQLite", "Enter Custom Denied Claim"],
            horizontal=True,
        )

        payload: dict[str, Any] = {"llm_provider": llm_choice, "top_k_policies": 4}

        if input_mode == "Pick Existing Denied Claim from SQLite":
            denied_claims = list_claims(status="Denied", limit=200)
            options = {
                f"{c['claim_id']} | {c['payer']} | CPT {c['cpt_code']} | {c['denial_code']} (${c['billed_amount']:,.2f})": c[
                    "claim_id"
                ]
                for c in denied_claims
            }
            selected_label = st.selectbox("Choose a Denied Claim", list(options.keys()))
            payload["claim_id"] = options[selected_label]
        else:
            f1, f2, f3 = st.columns(3)
            payload["payer"] = f1.selectbox(
                "Payer",
                [
                    "UnitedHealthcare Commercial",
                    "BlueCross BlueShield PPO",
                    "Aetna Clinical Policy",
                    "Cigna Healthcare",
                ],
            )
            payload["cpt_code"] = f2.text_input("CPT Code", value="72148")
            payload["icd10_code"] = f3.text_input("ICD-10 Code", value="M54.16")

            f4, f5, f6 = st.columns(3)
            payload["denial_code"] = f4.selectbox(
                "CARC Denial Code", ["CO-197", "CO-50", "CO-29", "CO-11", "CO-16", "OA-242"]
            )
            payload["billed_amount"] = f5.number_input("Billed Amount ($)", min_value=50.0, value=1850.0, step=50.0)
            payload["prior_auth_number"] = f6.text_input("Prior Auth Number", value="MISSING")

            payload["cpt_description"] = st.text_input(
                "Procedure Description", value="MRI Lumbar Spine without Contrast"
            )
            payload["denial_reason"] = st.text_input(
                "Denial Reason", value="Precertification/authorization/notification absent"
            )
            payload["clinical_notes"] = st.text_area(
                "Clinical Notes",
                value="Patient had 8 weeks of physical therapy and NSAIDs with persistent lumbar radiculopathy.",
            )

        if st.button("🚀 Analyze Denial & Draft Appeal Letter", type="primary"):
            with st.spinner("Querying SQLite history, retrieving payer policy PDFs, and generating appeal..."):
                if mode == "FastAPI Backend":
                    resp = requests.post(f"{api_url}/analyze-denial", json=payload, timeout=60)
                    resp.raise_for_status()
                    result = resp.json()
                else:
                    result = _run_analysis_direct(payload)

            st.success(
                f"Analysis complete — Engine: `{result['llm_engine_used']}` | Vector Store: `{result['vector_backend_used']}`"
            )

            rca = result["root_cause_analysis"]
            hist = result["historical_patterns"]

            st.markdown("### 1. Root-Cause Analysis")
            st.info(f"**Primary Cause ({rca['risk_level']} Risk):** {rca['primary_cause']}\n\n{rca['summary']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Payer Denial Rate", f"{hist['payer_denial_rate_pct']}%")
            m2.metric("CPT Denial Rate", f"{hist['cpt_denial_rate_pct']}%")
            m3.metric("Historical Appeal Overturn Rate", f"{hist['denial_code_overturn_rate_pct']}%")
            m4.metric("Avg Days to Submit (CARC)", f"{hist['denial_code_avg_days_to_submit']} d")

            a_col, d_col = st.columns(2)
            with a_col:
                st.markdown("**Recommended Remediation Actions**")
                for step in rca["recommended_actions"]:
                    st.markdown(f"- {step}")
            with d_col:
                st.markdown("**Required Appeal Documentation**")
                for doc_item in rca["required_documentation"]:
                    st.markdown(f"- {doc_item}")

            st.markdown("### 2. Retrieved Payer Policy Rules (RAG)")
            for idx, chunk in enumerate(result["retrieved_policies"], start=1):
                with st.expander(
                    f"Policy Match #{idx}: {chunk['source_file']} (Page {chunk['page']} | Score: {chunk['score']})",
                    expanded=(idx == 1),
                ):
                    st.write(chunk["text"])

            st.markdown("### 3. Similar Historical Denied Claims (SQLite)")
            if hist.get("similar_claims"):
                st.dataframe(pd.DataFrame(hist["similar_claims"]), use_container_width=True, hide_index=True)

            st.markdown("### 4. Automated Appeal Letter")
            edited_letter = st.text_area("Review or edit before sending", value=result["appeal_letter"], height=360)
            st.download_button(
                label="⬇️ Download Appeal Letter (.txt)",
                data=edited_letter,
                file_name=f"appeal_{result['claim']['claim_id']}.txt",
                mime="text/plain",
            )

    # ------------------------------------------------------------------
    # TAB 3: Policy RAG Explorer
    # ------------------------------------------------------------------
    with tab_rag:
        st.subheader("Search Ingested Payer Policy PDFs")
        rag_query = st.text_input(
            "Ask a payer policy question",
            value="What are the medical necessity and appeal requirements for MRI Lumbar Spine CPT 72148?",
        )
        payer_opt = st.selectbox(
            "Optional Payer Filter Boost",
            [
                "",
                "UnitedHealthcare Commercial",
                "BlueCross BlueShield PPO",
                "Aetna Clinical Policy",
                "Cigna Healthcare",
            ],
        )
        if st.button("🔍 Search Policies"):
            if mode == "FastAPI Backend":
                hits = requests.get(
                    f"{api_url}/policies/search",
                    params={"q": rag_query, "payer": payer_opt or None, "top_k": 4},
                    timeout=15,
                ).json()["results"]
            else:
                hits = get_rag_pipeline().retrieve(query=rag_query, payer=payer_opt or None, top_k=4)

            for idx, h in enumerate(hits, start=1):
                st.markdown(f"**#{idx} — `{h['source_file']}` (Page {h['page']}, Score `{h['score']}`)**")
                st.write(h["text"])
                st.divider()


if __name__ == "__main__":
    main()

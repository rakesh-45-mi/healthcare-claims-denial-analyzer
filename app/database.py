"""SQLite database access and historical claim pattern analytics."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Optional

from app.config import DB_PATH


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(
            f"SQLite database not found at {db_path}. Run `python scripts/generate_claims.py` first."
        )
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def list_claims(
    status: Optional[str] = None,
    payer: Optional[str] = None,
    denial_code: Optional[str] = None,
    limit: int = 100,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    query = "SELECT * FROM claims WHERE 1=1"
    params: list[Any] = []
    if status:
        query += " AND status = ?"
        params.append(status)
    if payer:
        query += " AND payer = ?"
        params.append(payer)
    if denial_code:
        query += " AND denial_code = ?"
        params.append(denial_code)
    query += " ORDER BY service_date DESC LIMIT ?"
    params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_claim_by_id(claim_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
    return dict(row) if row else None


def get_dashboard_analytics(db_path: Path = DB_PATH) -> dict[str, Any]:
    with _connect(db_path) as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_claims,
                SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) AS denied_claims,
                SUM(CASE WHEN status = 'Approved' THEN 1 ELSE 0 END) AS approved_claims,
                ROUND(SUM(billed_amount), 2) AS total_billed,
                ROUND(SUM(CASE WHEN status = 'Denied' THEN billed_amount ELSE 0 END), 2) AS denied_billed,
                ROUND(SUM(paid_amount), 2) AS total_paid
            FROM claims
            """
        ).fetchone()

        by_payer = conn.execute(
            """
            SELECT
                payer,
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) AS denied,
                ROUND(100.0 * SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) / COUNT(*), 1) AS denial_rate_pct,
                ROUND(SUM(CASE WHEN status = 'Denied' THEN billed_amount ELSE 0 END), 2) AS denied_amount
            FROM claims
            GROUP BY payer
            ORDER BY denied DESC
            """
        ).fetchall()

        by_denial_code = conn.execute(
            """
            SELECT
                denial_code,
                denial_reason,
                COUNT(*) AS count,
                ROUND(SUM(billed_amount), 2) AS denied_amount,
                ROUND(
                    100.0 * SUM(CASE WHEN appeal_outcome = 'Overturned' THEN 1 ELSE 0 END)
                    / NULLIF(SUM(CASE WHEN appeal_outcome IN ('Overturned', 'Upheld') THEN 1 ELSE 0 END), 0),
                    1
                ) AS historical_overturn_rate_pct
            FROM claims
            WHERE status = 'Denied'
            GROUP BY denial_code, denial_reason
            ORDER BY count DESC
            """
        ).fetchall()

        by_cpt = conn.execute(
            """
            SELECT
                cpt_code,
                cpt_description,
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) AS denied,
                ROUND(100.0 * SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) / COUNT(*), 1) AS denial_rate_pct
            FROM claims
            GROUP BY cpt_code, cpt_description
            ORDER BY denied DESC
            """
        ).fetchall()

    total_claims = totals["total_claims"] or 0
    denied_claims = totals["denied_claims"] or 0
    denial_rate = round((denied_claims / total_claims) * 100.0, 1) if total_claims else 0.0

    return {
        "total_claims": total_claims,
        "denied_claims": denied_claims,
        "approved_claims": totals["approved_claims"] or 0,
        "denial_rate_pct": denial_rate,
        "total_billed": totals["total_billed"] or 0.0,
        "denied_billed": totals["denied_billed"] or 0.0,
        "total_paid": totals["total_paid"] or 0.0,
        "by_payer": [dict(r) for r in by_payer],
        "by_denial_code": [dict(r) for r in by_denial_code],
        "by_cpt": [dict(r) for r in by_cpt],
    }


def get_historical_patterns(
    payer: str,
    cpt_code: str,
    denial_code: str,
    exclude_claim_id: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Query SQLite for historical denial patterns matching payer, CPT, and CARC denial code."""
    with _connect(db_path) as conn:
        payer_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) AS denied
            FROM claims
            WHERE payer = ?
            """,
            (payer,),
        ).fetchone()

        cpt_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'Denied' THEN 1 ELSE 0 END) AS denied,
                ROUND(AVG(billed_amount), 2) AS avg_billed
            FROM claims
            WHERE cpt_code = ?
            """,
            (cpt_code,),
        ).fetchone()

        carc_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total_denied,
                SUM(CASE WHEN appeal_outcome = 'Overturned' THEN 1 ELSE 0 END) AS overturned,
                SUM(CASE WHEN appeal_outcome = 'Upheld' THEN 1 ELSE 0 END) AS upheld,
                ROUND(AVG(days_to_submit), 1) AS avg_days_to_submit
            FROM claims
            WHERE status = 'Denied' AND denial_code = ?
            """,
            (denial_code,),
        ).fetchone()

        similar_query = """
            SELECT claim_id, payer, cpt_code, icd10_code, denial_code, billed_amount,
                   days_to_submit, appeal_outcome, service_date
            FROM claims
            WHERE status = 'Denied'
              AND (payer = ? OR cpt_code = ? OR denial_code = ?)
        """
        params: list[Any] = [payer, cpt_code, denial_code]
        if exclude_claim_id:
            similar_query += " AND claim_id != ?"
            params.append(exclude_claim_id)
        similar_query += """
            ORDER BY
                (CASE WHEN payer = ? THEN 2 ELSE 0 END)
              + (CASE WHEN cpt_code = ? THEN 2 ELSE 0 END)
              + (CASE WHEN denial_code = ? THEN 3 ELSE 0 END) DESC,
                service_date DESC
            LIMIT 5
        """
        params.extend([payer, cpt_code, denial_code])
        similar_rows = conn.execute(similar_query, params).fetchall()

    payer_total = payer_stats["total"] or 0
    payer_denied = payer_stats["denied"] or 0
    cpt_total = cpt_stats["total"] or 0
    cpt_denied = cpt_stats["denied"] or 0
    overturned = carc_stats["overturned"] or 0
    upheld = carc_stats["upheld"] or 0
    resolved = overturned + upheld

    return {
        "payer_total_claims": payer_total,
        "payer_denied_claims": payer_denied,
        "payer_denial_rate_pct": round((payer_denied / payer_total) * 100.0, 1) if payer_total else 0.0,
        "cpt_total_claims": cpt_total,
        "cpt_denied_claims": cpt_denied,
        "cpt_denial_rate_pct": round((cpt_denied / cpt_total) * 100.0, 1) if cpt_total else 0.0,
        "cpt_avg_billed": cpt_stats["avg_billed"] or 0.0,
        "denial_code_count": carc_stats["total_denied"] or 0,
        "denial_code_overturn_rate_pct": round((overturned / resolved) * 100.0, 1) if resolved else 0.0,
        "denial_code_avg_days_to_submit": carc_stats["avg_days_to_submit"] or 0.0,
        "similar_claims": [dict(r) for r in similar_rows],
    }

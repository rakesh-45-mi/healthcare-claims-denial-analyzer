"""Generate a synthetic dataset of 250 medical insurance claims (CSV, JSON, and SQLite)."""

from __future__ import annotations

import csv
import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "claims.csv"
JSON_PATH = DATA_DIR / "claims.json"
DB_PATH = DATA_DIR / "claims.db"

PAYERS = [
    "UnitedHealthcare Commercial",
    "BlueCross BlueShield PPO",
    "Aetna Clinical Policy",
    "Cigna Healthcare",
]

PROVIDERS = [
    ("Dr. Sarah Chen, MD", "Radiology", "1245678901"),
    ("Dr. Marcus Vance, MD", "Orthopedic Surgery", "1356789012"),
    ("Dr. Priya Nair, MD", "Cardiology", "1467890123"),
    ("Dr. David Kim, DO", "Internal Medicine", "1578901234"),
    ("Dr. Elena Rostova, MD", "Neurology", "1689012345"),
    ("Dr. James Thornton, MD", "Sports Medicine", "1790123456"),
    ("Dr. Anita Patel, MD", "Gastroenterology", "1801234567"),
]

# (cpt_code, cpt_desc, valid_icd10_list, mismatch_icd10, base_cost, requires_pa)
PROCEDURES = [
    ("72148", "MRI Lumbar Spine without Contrast", ["M54.16", "M51.26", "G89.29"], "R51.9", 1850.0, True),
    ("70553", "MRI Brain with & without Contrast", ["G43.909", "R51.9", "I63.9"], "M25.561", 2650.0, True),
    ("27447", "Total Knee Arthroplasty", ["M17.11", "M17.12", "M17.0"], "M54.50", 24500.0, True),
    ("29881", "Knee Arthroscopy with Meniscectomy", ["M23.211", "S83.241A"], "J06.9", 6800.0, True),
    ("93306", "Transthoracic Echocardiogram Complete", ["I50.9", "I48.91", "R07.9"], "K21.9", 1420.0, True),
    ("93458", "Left Heart Catheterization", ["I25.10", "I20.0", "I21.4"], "R10.9", 9800.0, True),
    ("99214", "Established Patient Office Visit (Level 4)", ["E11.9", "I10", "J45.909"], "Z00.00", 245.0, False),
    ("45378", "Diagnostic Colonoscopy", ["K62.5", "K57.30", "Z12.11"], "J02.9", 2150.0, False),
    ("71250", "CT Thorax without Contrast", ["R91.8", "J44.9", "R06.02"], "M79.3", 1280.0, True),
    ("97110", "Therapeutic Exercise Physical Therapy", ["M25.561", "M54.50", "S83.241A"], "E11.9", 185.0, False),
]

DENIAL_SCENARIOS = [
    {
        "carc": "CO-197",
        "reason": "Precertification/authorization/notification absent",
        "weight": 0.28,
        "notes_template": "Prior authorization number missing on claim submission for high-cost imaging or surgical CPT.",
    },
    {
        "carc": "CO-50",
        "reason": "Non-covered services because not deemed medically necessary by payer",
        "weight": 0.24,
        "notes_template": "Clinical documentation lacked conservative therapy history (6 weeks PT/NSAIDs) required under payer medical necessity policy.",
    },
    {
        "carc": "CO-29",
        "reason": "The time limit for filing has expired",
        "weight": 0.16,
        "notes_template": "Claim received beyond payer's 90-day timely filing window without documented proof of timely submission.",
    },
    {
        "carc": "CO-11",
        "reason": "The diagnosis is inconsistent with the procedure",
        "weight": 0.14,
        "notes_template": "Submitted ICD-10 diagnosis code does not support medical necessity for billed CPT code under payer LCD/NCD crosswalk.",
    },
    {
        "carc": "CO-16",
        "reason": "Claim/service lacks information or has submission/billing error(s)",
        "weight": 0.10,
        "notes_template": "Missing modifier (e.g., Modifier 25/59/RT/LT) or incomplete operative/clinical notes.",
    },
    {
        "carc": "OA-242",
        "reason": "Services not provided by network/primary care providers",
        "weight": 0.08,
        "notes_template": "Rendering provider billed as out-of-network without approved network gap exception or emergency indicator.",
    },
]


def generate_claims(num_claims: int = 250, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    start_date = date(2025, 1, 1)
    claims: list[dict] = []

    for idx in range(1, num_claims + 1):
        claim_id = f"CLM-2025-{idx:04d}"
        payer = rng.choice(PAYERS)
        provider_name, specialty, npi = rng.choice(PROVIDERS)
        cpt_code, cpt_desc, valid_icds, mismatch_icd, base_cost, requires_pa = rng.choice(PROCEDURES)

        service_dt = start_date + timedelta(days=rng.randint(0, 320))
        billed_amount = round(base_cost * rng.uniform(0.90, 1.18), 2)
        patient_age = rng.randint(24, 82)
        patient_id = f"PAT-{rng.randint(10000, 99999)}"

        # Roughly 42% denial rate so there are rich patterns for analytics & RAG demos
        is_denied = rng.random() < 0.42

        if not is_denied:
            status = "Approved"
            icd10_code = rng.choice(valid_icds)
            denial_code = ""
            denial_reason = ""
            paid_amount = round(billed_amount * rng.uniform(0.68, 0.88), 2)
            submission_dt = service_dt + timedelta(days=rng.randint(3, 35))
            prior_auth_number = f"PA-{rng.randint(100000, 999999)}" if requires_pa else "N/A"
            clinical_notes = (
                f"Standard documentation verified for {cpt_desc} ({cpt_code}) with diagnosis {icd10_code}. "
                f"In-network provider {provider_name}."
            )
            appeal_outcome = "N/A"
        else:
            status = "Denied"
            weights = [s["weight"] for s in DENIAL_SCENARIOS]
            scenario = rng.choices(DENIAL_SCENARIOS, weights=weights, k=1)[0]
            denial_code = scenario["carc"]
            denial_reason = scenario["reason"]
            paid_amount = 0.0

            if denial_code == "CO-11":
                icd10_code = mismatch_icd
            else:
                icd10_code = rng.choice(valid_icds)

            if denial_code == "CO-29":
                submission_dt = service_dt + timedelta(days=rng.randint(95, 165))
            else:
                submission_dt = service_dt + timedelta(days=rng.randint(5, 45))

            if denial_code == "CO-197":
                prior_auth_number = "MISSING"
            else:
                prior_auth_number = f"PA-{rng.randint(100000, 999999)}" if requires_pa else "N/A"

            clinical_notes = scenario["notes_template"]
            # Simulate historical appeal outcomes for denied claims to power SQLite insights
            appeal_outcome = rng.choices(
                ["Overturned", "Upheld", "Pending"],
                weights=[0.54, 0.26, 0.20],
                k=1,
            )[0]

        claims.append(
            {
                "claim_id": claim_id,
                "patient_id": patient_id,
                "patient_age": patient_age,
                "payer": payer,
                "provider_name": provider_name,
                "provider_specialty": specialty,
                "provider_npi": npi,
                "cpt_code": cpt_code,
                "cpt_description": cpt_desc,
                "icd10_code": icd10_code,
                "service_date": service_dt.isoformat(),
                "submission_date": submission_dt.isoformat(),
                "days_to_submit": (submission_dt - service_dt).days,
                "billed_amount": billed_amount,
                "paid_amount": paid_amount,
                "prior_auth_number": prior_auth_number,
                "status": status,
                "denial_code": denial_code,
                "denial_reason": denial_reason,
                "appeal_outcome": appeal_outcome,
                "clinical_notes": clinical_notes,
            }
        )

    return claims


def save_outputs(claims: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CSV
    fieldnames = list(claims[0].keys())
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(claims)

    # 2. JSON
    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(claims, f, indent=2)

    # 3. SQLite
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE claims (
            claim_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            patient_age INTEGER NOT NULL,
            payer TEXT NOT NULL,
            provider_name TEXT NOT NULL,
            provider_specialty TEXT NOT NULL,
            provider_npi TEXT NOT NULL,
            cpt_code TEXT NOT NULL,
            cpt_description TEXT NOT NULL,
            icd10_code TEXT NOT NULL,
            service_date TEXT NOT NULL,
            submission_date TEXT NOT NULL,
            days_to_submit INTEGER NOT NULL,
            billed_amount REAL NOT NULL,
            paid_amount REAL NOT NULL,
            prior_auth_number TEXT,
            status TEXT NOT NULL,
            denial_code TEXT,
            denial_reason TEXT,
            appeal_outcome TEXT,
            clinical_notes TEXT
        )
        """
    )
    cur.execute("CREATE INDEX idx_claims_payer ON claims(payer)")
    cur.execute("CREATE INDEX idx_claims_cpt ON claims(cpt_code)")
    cur.execute("CREATE INDEX idx_claims_status ON claims(status)")
    cur.execute("CREATE INDEX idx_claims_denial_code ON claims(denial_code)")

    placeholders = ", ".join(["?"] * len(fieldnames))
    cur.executemany(
        f"INSERT INTO claims ({', '.join(fieldnames)}) VALUES ({placeholders})",
        [tuple(c[k] for k in fieldnames) for c in claims],
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    records = generate_claims(num_claims=250)
    save_outputs(records)
    denied = sum(1 for r in records if r["status"] == "Denied")
    print(f"Generated {len(records)} claims ({denied} Denied, {len(records) - denied} Approved).")
    print(f"Saved: {CSV_PATH}, {JSON_PATH}, {DB_PATH}")

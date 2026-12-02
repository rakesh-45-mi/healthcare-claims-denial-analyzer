"""Generate 4 realistic synthetic healthcare payer policy PDFs for the RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"

POLICIES = [
    {
        "filename": "uhc_imaging_prior_auth_policy.pdf",
        "payer": "UnitedHealthcare Commercial",
        "policy_id": "UHC-RAD-2025-014",
        "title": "Advanced Outpatient Imaging Prior Authorization & Medical Necessity Policy",
        "effective_date": "January 1, 2025",
        "sections": [
            (
                "1. Scope & Covered CPT Codes",
                "This policy governs commercial benefit coverage for advanced outpatient diagnostic imaging, "
                "including MRI Lumbar Spine without Contrast (CPT 72148), MRI Brain with and without Contrast "
                "(CPT 70553), and CT Thorax without Contrast (CPT 71250). Prior authorization (PA) is mandatory "
                "for all non-emergent outpatient advanced imaging requests. Claims billed without a valid "
                "authorization number are denied under CARC CO-197 (Precertification/authorization/notification absent).",
            ),
            (
                "2. Medical Necessity Criteria (CARC CO-50)",
                "For MRI Lumbar Spine (CPT 72148) with diagnoses M54.16 (Radiculopathy, lumbar region) or "
                "M51.26 (Intervertebral disc displacement, lumbar), clinical documentation must demonstrate "
                "at least 6 consecutive weeks of physician-directed conservative therapy (physical therapy, "
                "NSAIDs, or activity modification) unless red-flag neurological symptoms (progressive motor "
                "deficit, cauda equina syndrome, suspected malignancy, or infection) are explicitly charted. "
                "For MRI Brain (CPT 70553), covered ICD-10 codes include G43.909 (migraine with new focal "
                "neurologic deficits), R51.9 (headache with red-flag signs), and I63.9 (cerebral infarction).",
            ),
            (
                "3. Retroactive Authorization & Appeal Requirements",
                "Retroactive authorization requests may be submitted within 14 calendar days of the date of "
                "service when urgent clinical necessity prevented pre-service approval. For CO-197 or CO-50 "
                "denials, providers have 180 calendar days from the Remittance Advice (RA) date to submit a "
                "first-level written appeal. Required appeal packet items: (a) signed provider appeal letter "
                "referencing Policy UHC-RAD-2025-014, (b) office visit notes documenting conservative therapy "
                "dates or red-flag criteria, (c) radiology order and report, and (d) proof of PA portal "
                "submission or urgent clinical justification.",
            ),
        ],
    },
    {
        "filename": "bcbs_orthopedic_medical_necessity_policy.pdf",
        "payer": "BlueCross BlueShield PPO",
        "policy_id": "BCBS-ORTHO-2025-088",
        "title": "Orthopedic Joint Replacement & Arthroscopy Clinical Coverage Guideline",
        "effective_date": "January 15, 2025",
        "sections": [
            (
                "1. Policy Overview & Covered Procedures",
                "BlueCross BlueShield PPO covers Total Knee Arthroplasty (CPT 27447) and Knee Arthroscopy "
                "with Meniscectomy (CPT 29881) when all medical necessity and prior authorization criteria "
                "are satisfied. Both procedures require pre-service authorization at least 10 business days "
                "prior to surgery. Missing authorization results in denial under CARC CO-197.",
            ),
            (
                "2. Clinical Documentation & Medical Necessity Criteria (CO-50)",
                "Total Knee Arthroplasty (CPT 27447) is medically necessary for primary osteoarthritis of the "
                "knee (ICD-10 M17.11, M17.12, M17.0) when records document: (1) weight-bearing knee radiographs "
                "showing Kellgren-Lawrence Grade 3 or 4 joint space narrowing, (2) persistent disabling knee "
                "pain affecting activities of daily living for at least 3 months, and (3) failure of at least "
                "12 weeks of conservative non-surgical management (physical therapy, NSAIDs, or intra-articular "
                "corticosteroid/viscosupplementation injections). Knee Arthroscopy (CPT 29881) requires MRI "
                "confirmation of a symptomatic meniscal tear (M23.211, S83.241A) with mechanical locking or catching.",
            ),
            (
                "3. Coding Accuracy, Modifiers & Reconsideration (CO-11, CO-16)",
                "Orthopedic claims must include laterality modifiers (RT or LT) and appropriate diagnosis-to-procedure "
                "alignment. Claims submitted with unaligned diagnoses (e.g., lumbar pain M54.50 billed with CPT 27447) "
                "are denied under CARC CO-11. Missing operative notes or laterality modifiers trigger CARC CO-16. "
                "Corrected claims and clinical appeals must be submitted within 180 calendar days of denial, accompanied "
                "by operative reports, pre-op imaging, and conservative treatment logs.",
            ),
        ],
    },
    {
        "filename": "aetna_timely_filing_and_coding_policy.pdf",
        "payer": "Aetna Clinical Policy",
        "policy_id": "AET-CLM-2025-302",
        "title": "Timely Filing Limits, Claim Coding Integrity & Modifier Guidelines",
        "effective_date": "February 1, 2025",
        "sections": [
            (
                "1. Timely Filing Limit (CARC CO-29)",
                "Participating providers must submit initial commercial claims within 90 calendar days from the "
                "date of service (120 days for non-participating providers where permitted by state law). Claims "
                "received after the 90-day window are denied under CARC CO-29 (The time limit for filing has expired). "
                "Timely filing denials are overturned on appeal ONLY when the provider submits verifiable Proof of "
                "Timely Filing (POTF), such as an electronic clearinghouse 277CA acceptance report, EDI batch "
                "transmission log showing submission within 90 days, or primary payer EOB for coordination of benefits.",
            ),
            (
                "2. Diagnosis-Procedure Crosswalk & Coding Integrity (CARC CO-11 & CO-16)",
                "Aetna enforces NCCI edits and ICD-10-CM to CPT medical necessity crosswalks across outpatient "
                "office visits (CPT 99214), diagnostic colonoscopy (CPT 45378), and therapeutic physical therapy "
                "(CPT 97110). Claims where the primary diagnosis does not support the billed CPT code are denied "
                "under CARC CO-11. Evaluation and Management visits (CPT 99214) billed on the same day as a minor "
                "procedure require Modifier 25 with distinct clinical documentation; missing modifiers or incomplete "
                "billing fields trigger CARC CO-16.",
            ),
            (
                "3. Corrected Claims & Appeals Process",
                "Corrected claims addressing CO-11 or CO-16 denials must be submitted using Frequency Code 7 "
                "(Replacement of Prior Claim) with the original claim control number within 120 calendar days of "
                "the initial denial. Appeals for CO-29 must attach clearinghouse timestamps and reference Policy "
                "AET-CLM-2025-302.",
            ),
        ],
    },
    {
        "filename": "cigna_cardiology_and_out_of_network_policy.pdf",
        "payer": "Cigna Healthcare",
        "policy_id": "CIG-CARD-2025-119",
        "title": "Cardiovascular Diagnostics, Prior Authorization & Network Exception Policy",
        "effective_date": "January 1, 2025",
        "sections": [
            (
                "1. Cardiovascular Diagnostic Coverage & Prior Authorization",
                "Cigna Healthcare requires prior authorization through eviCore/Cigna Cardiology Utilization "
                "Management for Transthoracic Echocardiogram Complete (CPT 93306) and Left Heart Catheterization "
                "(CPT 93458) in non-emergent outpatient settings. Valid supporting diagnoses include heart failure "
                "(I50.9), atrial fibrillation (I48.91), chest pain (R07.9), coronary artery disease (I25.10), "
                "unstable angina (I20.0), and NSTEMI (I21.4). Failure to obtain authorization results in CARC CO-197.",
            ),
            (
                "2. Out-of-Network Services & Network Gap Exceptions (CARC OA-242)",
                "Non-emergent services rendered by out-of-network providers on EPO/HMO plans or without an "
                "approved network adequacy gap exception are denied under CARC OA-242 (Services not provided by "
                "network/primary care providers). Exceptions are granted on appeal when: (a) the service met "
                "prudent layperson emergency criteria under the No Surprises Act, (b) no in-network specialist "
                "was available within 30 miles or 15 business days, or (c) continuity-of-care transition rules apply.",
            ),
            (
                "3. Appeal Submission Timeline & Clinical Evidence",
                "Appeals for CO-197, CO-50, and OA-242 denials must be submitted within 180 calendar days of "
                "the initial adverse determination. Appeals must reference Policy CIG-CARD-2025-119 and include "
                "cardiology consultation notes, ECG/stress test findings, emergency room records (if applicable), "
                "or documentation of in-network specialist unavailability.",
            ),
        ],
    },
]


def build_pdf(policy: dict) -> Path:
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    out_path = POLICY_DIR / policy["filename"]

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        rightMargin=0.8 * inch,
        leftMargin=0.8 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0F2C59"),
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=6,
    )

    story = [
        Paragraph(f"{policy['payer']} — Clinical & Claims Reimbursement Policy", styles["Normal"]),
        Spacer(1, 4),
        Paragraph(policy["title"], title_style),
    ]

    meta_table = Table(
        [
            ["Policy Number:", policy["policy_id"], "Effective Date:", policy["effective_date"]],
            ["Payer:", policy["payer"], "Applies To:", "Commercial / PPO / EPO Plans"],
        ],
        colWidths=[1.15 * inch, 2.2 * inch, 1.15 * inch, 2.4 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    for heading, text in policy["sections"]:
        story.append(Paragraph(heading, heading_style))
        story.append(Paragraph(text, body_style))

    doc.build(story)
    return out_path


if __name__ == "__main__":
    for p in POLICIES:
        path = build_pdf(p)
        print(f"Generated policy PDF: {path.name}")

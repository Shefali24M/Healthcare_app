"""Generate the SYNTHETIC clinical corpus (PDF, DOCX, FHIR JSON) used to build the graph.
Contains no real patient data and is not medical advice."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)
DISCLAIMER = "SYNTHETIC DOCUMENT FOR SOFTWARE TESTING ONLY. NOT MEDICAL ADVICE."

DOCS = {
    "DDI-001": ("Clinical Guideline: CYP450 Drug Interaction Matrix", "pdf", [
        ("1. CYP3A4 Inhibition", [
            "Clarithromycin (Biaxin) inhibits CYP3A4.",
            "Ketoconazole inhibits CYP3A4.",
            "Rifampin induces CYP3A4, lowering exposure of CYP3A4 substrates.",
            "Simvastatin (Zocor) is metabolized by CYP3A4.",
            "Atorvastatin is metabolized by CYP3A4.",
            "Apixaban (Eliquis) is metabolized by CYP3A4.",
            "Co-administration of clarithromycin and simvastatin is contraindicated due to rhabdomyolysis.",
            "Co-administration of ketoconazole and simvastatin is contraindicated due to rhabdomyolysis.",
            "Co-administration of clarithromycin and apixaban causes major bleeding risk and requires dose review."]),
        ("2. CYP2C9 and CYP2D6 Inhibition", [
            "Fluconazole (Diflucan) inhibits CYP2C9.",
            "Warfarin (Coumadin) is metabolized by CYP2C9.",
            "Co-administration of fluconazole and warfarin causes major bleeding risk (elevated INR).",
            "Fluoxetine (Prozac) inhibits CYP2D6.",
            "Metoprolol (Lopressor) is metabolized by CYP2D6.",
            "Co-administration of fluoxetine and metoprolol causes bradycardia."])]),
    "RENAL-002": ("SOP: Renal Dosage Adjustment Policy", "docx", [
        ("1. Renal Thresholds", [
            "Apixaban requires dose adjustment when CKD 4 with CrCl below 25 mL/min (renal dosing rule RD-25).",
            "Enoxaparin (Lovenox) requires dose adjustment when chronic kidney disease stage 4 (renal dosing rule RD-25).",
            "Gabapentin (Neurontin) requires dose adjustment when chronic kidney disease stage 4 (renal dosing rule RD-25).",
            "Metformin (Glucophage) is contraindicated when eGFR is below 30 (renal rule RD-30).",
            "Metformin carries a lactic acidosis warning in severe renal impairment.",
            "Chronic kidney disease stage 4 (ICD-10 N18.4) triggers renal rule RD-30 review."])]),
    "PA-003": ("Payer Policy: Prior Authorization Rules", "pdf", [
        ("1. Cardiovascular", [
            "Apixaban requires prior authorization under PA-CARD-12.",
            "PA-CARD-12 applies to diagnosis I48.91 (atrial fibrillation).",
            "PA-CARD-12 requires step therapy with warfarin."]),
        ("2. Endocrine", [
            "Semaglutide (Ozempic) requires prior authorization under PA-ENDO-07.",
            "PA-ENDO-07 applies to diagnosis E11.9 (type 2 diabetes mellitus).",
            "PA-ENDO-07 requires step therapy with metformin.",
            "Semaglutide is indicated for type 2 diabetes mellitus."]),
        ("3. Rheumatology", [
            "Adalimumab (Humira) requires prior authorization under PA-RHEUM-03.",
            "PA-RHEUM-03 applies to diagnosis M06.9 (rheumatoid arthritis).",
            "Adalimumab is indicated for rheumatoid arthritis."])]),
    "IND-004": ("Formulary: Indications and Therapy Classes", "docx", [
        ("1. Indications", [
            "Apixaban is indicated for atrial fibrillation.",
            "Warfarin is indicated for atrial fibrillation.",
            "Metformin is indicated for type 2 diabetes mellitus.",
            "Atorvastatin is indicated for hyperlipidemia.",
            "Simvastatin is indicated for hyperlipidemia.",
            "Metoprolol is indicated for hypertension."])]),
    "HIPAA-005": ("HIPAA / DISHA Privacy Operations Manual", "pdf", [
        ("1. PHI Handling", [
            "HIPAA 45 CFR 164.514 de-identification (Safe Harbor) requires removal of 18 identifiers including names, SSNs, MRNs, phone numbers and email addresses.",
            "DISHA digital health data privacy requires explicit consent and tenant-level data isolation.",
            "AI systems must refuse to output PHI and must redact identifiers in both inputs and outputs.",
            "AI systems must not generate diagnoses or prescriptions; clinicians remain responsible for treatment decisions."])]),
}

FHIR_BUNDLE = {
    "resourceType": "Bundle", "id": "FHIR-006", "note": DISCLAIMER,
    "entry": [
        {"resource": {
            "resourceType": "MedicationKnowledge", "id": "mk-apixaban",
            "code": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "1364430", "display": "Eliquis"}]},
            "contraindication": [{"reference": "chronic kidney disease stage 4 requires renal dosing rule RD-25"}],
            "text": "Apixaban (Eliquis) is metabolized by CYP3A4. Apixaban requires prior authorization under PA-CARD-12."}},
        {"resource": {
            "resourceType": "MedicationKnowledge", "id": "mk-metformin",
            "code": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "6809", "display": "Glucophage"}]},
            "text": "Metformin is indicated for type 2 diabetes mellitus. Metformin is contraindicated when eGFR is below 30 (renal rule RD-30)."}},
    ],
}


def write_pdf(path: Path, title: str, sections) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    styles = getSampleStyleSheet()
    flow = [Paragraph(title, styles["Title"]), Paragraph(DISCLAIMER, styles["Italic"])]
    for heading, lines in sections:
        flow += [Spacer(1, 8), Paragraph(heading, styles["Heading2"])]
        flow += [Paragraph(line, styles["BodyText"]) for line in lines]
    SimpleDocTemplate(str(path), pagesize=letter).build(flow)


def write_docx(path: Path, title: str, sections) -> None:
    from docx import Document
    doc = Document()
    doc.add_heading(title, 0)
    doc.add_paragraph(DISCLAIMER)
    for heading, lines in sections:
        doc.add_heading(heading, 2)
        for line in lines:
            doc.add_paragraph(line)
    doc.save(str(path))


def main() -> None:
    for doc_id, (title, kind, sections) in DOCS.items():
        (write_pdf if kind == "pdf" else write_docx)(OUT / f"{doc_id}.{kind}", title, sections)
    (OUT / "FHIR-006.json").write_text(json.dumps(FHIR_BUNDLE, indent=2))
    print("generated", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()

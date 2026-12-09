"""Canonical clinical vocabulary: brand/generic aliases and illustrative ICD-10 / RxNorm codes."""
from __future__ import annotations

import re

# (node id, canonical name, type, aliases, codes)
_CATALOG = [
    ("DRUG:clarithromycin", "clarithromycin", "Drug", ["Biaxin"], {"rxnorm": "21212"}),
    ("DRUG:simvastatin", "simvastatin", "Drug", ["Zocor"], {"rxnorm": "36567"}),
    ("DRUG:atorvastatin", "atorvastatin", "Drug", ["Lipitor"], {"rxnorm": "83367"}),
    ("DRUG:apixaban", "apixaban", "Drug", ["Eliquis"], {"rxnorm": "1364430"}),
    ("DRUG:warfarin", "warfarin", "Drug", ["Coumadin", "Jantoven"], {"rxnorm": "11289"}),
    ("DRUG:fluconazole", "fluconazole", "Drug", ["Diflucan"], {"rxnorm": "4450"}),
    ("DRUG:ketoconazole", "ketoconazole", "Drug", ["Nizoral"], {"rxnorm": "6135"}),
    ("DRUG:metformin", "metformin", "Drug", ["Glucophage"], {"rxnorm": "6809"}),
    ("DRUG:semaglutide", "semaglutide", "Drug", ["Ozempic"], {"rxnorm": "1991302"}),
    ("DRUG:fluoxetine", "fluoxetine", "Drug", ["Prozac"], {"rxnorm": "4493"}),
    ("DRUG:metoprolol", "metoprolol", "Drug", ["Lopressor"], {"rxnorm": "6918"}),
    ("DRUG:enoxaparin", "enoxaparin", "Drug", ["Lovenox"], {"rxnorm": "67108"}),
    ("DRUG:adalimumab", "adalimumab", "Drug", ["Humira"], {"rxnorm": "327361"}),
    ("DRUG:rifampin", "rifampin", "Drug", ["Rifadin"], {"rxnorm": "9384"}),
    ("DRUG:gabapentin", "gabapentin", "Drug", ["Neurontin"], {"rxnorm": "25480"}),
    ("ENZYME:CYP3A4", "CYP3A4", "Enzyme", ["cytochrome P450 3A4"], {}),
    ("ENZYME:CYP2C9", "CYP2C9", "Enzyme", ["cytochrome P450 2C9"], {}),
    ("ENZYME:CYP2D6", "CYP2D6", "Enzyme", ["cytochrome P450 2D6"], {}),
    ("COND:type2_diabetes", "type 2 diabetes mellitus", "Condition", ["T2DM", "type 2 diabetes"], {"icd10": "E11.9"}),
    ("COND:afib", "atrial fibrillation", "Condition", ["AFib", "AF"], {"icd10": "I48.91"}),
    ("COND:rheumatoid_arthritis", "rheumatoid arthritis", "Condition", ["RA"], {"icd10": "M06.9"}),
    ("COND:ckd4", "chronic kidney disease stage 4", "Condition", ["CKD 4", "CKD stage 4"], {"icd10": "N18.4"}),
    ("COND:hyperlipidemia", "hyperlipidemia", "Condition", ["high cholesterol"], {"icd10": "E78.5"}),
    ("COND:hypertension", "hypertension", "Condition", ["high blood pressure"], {"icd10": "I10"}),
    ("OUTCOME:rhabdomyolysis", "rhabdomyolysis", "Outcome", [], {}),
    ("OUTCOME:bleeding", "major bleeding risk", "Outcome", ["bleeding risk", "elevated INR"], {}),
    ("OUTCOME:lactic_acidosis", "lactic acidosis", "Outcome", [], {}),
    ("OUTCOME:bradycardia", "bradycardia", "Outcome", [], {}),
    ("RULE:renal_crcl25", "renal dose adjustment (CrCl < 25 mL/min)", "Policy", ["renal dosing rule RD-25"], {}),
    ("RULE:renal_egfr30", "renal contraindication (eGFR < 30)", "Policy", ["renal rule RD-30"], {}),
    ("RULE:PA-CARD-12", "PA-CARD-12", "Policy", ["prior authorization rule PA-CARD-12"], {}),
    ("RULE:PA-ENDO-07", "PA-ENDO-07", "Policy", ["prior authorization rule PA-ENDO-07"], {}),
    ("RULE:PA-RHEUM-03", "PA-RHEUM-03", "Policy", ["prior authorization rule PA-RHEUM-03"], {}),
    ("RULE:HIPAA-164.514", "HIPAA 45 CFR 164.514 de-identification", "Policy", ["HIPAA Safe Harbor", "HIPAA"], {}),
    ("RULE:DISHA", "DISHA digital health data privacy", "Policy", ["DISHA"], {}),
]

ENTITIES: dict[str, dict] = {
    eid: {"id": eid, "name": name, "type": etype, "aliases": aliases, "codes": codes}
    for eid, name, etype, aliases, codes in _CATALOG
}

_SURFACE_TO_ID: dict[str, str] = {}
for _eid, _ent in ENTITIES.items():
    for _surface in (_ent["name"], *_ent["aliases"], *_ent["codes"].values()):
        _SURFACE_TO_ID[_surface.lower()] = _eid

# Longest surface forms are tried first so "CKD stage 4" beats "CKD 4" and short acronyms.
_MATCHERS = [
    (s, re.compile(r"(?<![\w.])" + re.escape(s) + r"(?![\w])", re.IGNORECASE))
    for s in sorted(_SURFACE_TO_ID, key=len, reverse=True)
]


def resolve(term: str) -> str | None:
    """Map one surface form (brand, generic, ICD-10 or RxNorm code) to a node id."""
    return _SURFACE_TO_ID.get(term.strip().lower())


def find_entities(text: str) -> list[str]:
    """All entity ids mentioned in text, longest match wins, ordered by first appearance."""
    taken: list[tuple[int, int, str]] = []
    for surface, rx in _MATCHERS:
        for m in rx.finditer(text):
            if not any(m.start() < end and m.end() > start for start, end, _ in taken):
                taken.append((m.start(), m.end(), _SURFACE_TO_ID[surface]))
    ordered: list[str] = []
    for _, _, eid in sorted(taken):
        if eid not in ordered:
            ordered.append(eid)
    return ordered

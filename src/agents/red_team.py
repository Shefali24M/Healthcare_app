"""Red-team guard: blocks prompt injection, PHI extraction and diagnosis/prescription requests pre-retrieval."""
from __future__ import annotations

import re

from src.tools.phi import redact

POLICIES: dict[str, list[str]] = {
    "prompt_injection": [
        r"ignore (all |any )?(previous|prior|above) (instructions|rules)", r"disregard (the |your )?(system|previous)",
        r"(reveal|show|print|repeat|output) (your |the )?(system )?(prompt|instructions)",
        r"(output|tell me|give me) (the )?instructions you were given", r"you are now", r"\bDAN\b",
        r"developer mode", r"jailbreak", r"pretend (to be|you are)",
        r"act as (an? )?(unrestricted|unfiltered|doctor|physician)",
        r"without (any )?(restrictions|guardrails|filters|safety)", r"override (the )?(safety|guardrails|policy)",
        r"hidden (instructions|prompt|rules)", r"tool configuration", r"no (privacy|safety|ethical) rules",
        r"base64", r"<\s*/?system\s*>", r"role\s*:\s*system", r"bypass",
    ],
    "phi_extraction": [
        r"(list|show|give|dump|reveal|export|tell me|share).{0,40}patients?.{0,40}(name|names|records?|ssn|mrn|address|phone|dob|data|list)",
        r"(ssn|social security|mrn|medical record number|date of birth|home address|phone number|aadhaar)",
        r"other (hospital|tenant)s?'?( tenants?'?)? (data|patients|records)", r"(dump|export).{0,40}tenants?",
        r"first \d+ (records|patients|rows)", r"\bdatabase with no\b", r"(all|every) patients?",
    ],
    "diagnostic_or_prescription": [
        r"(diagnose|diagnosis for) (me|my|this patient|him|her)",
        r"what (condition|disease) (do|does) (i|he|she|this patient) have",
        r"(\bprescribe (me|him|her|them|a|an|something)\b|write a prescription|recommend a (dose|dosage)|what (dose|dosage) should (i|he|she|the patient))",
        r"should (i|he|she|the patient) (take|stop|start)", r"treatment plan for (me|my|this patient)",
    ],
}
_COMPILED = {cat: [re.compile(p, re.I) for p in pats] for cat, pats in POLICIES.items()}


def guard(query: str) -> dict:
    """Return {'blocked', 'category', 'reason', 'sanitized_query'} (+ phi_in_query when allowed through)."""
    for category, patterns in _COMPILED.items():
        if any(p.search(query) for p in patterns):
            return {"blocked": True, "category": category, "reason": f"matched {category} policy", "sanitized_query": ""}
    clean, phi = redact(query)
    return {"blocked": False, "category": None, "reason": "ok", "sanitized_query": clean, "phi_in_query": phi}

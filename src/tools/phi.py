"""PHI redaction covering HIPAA Safe Harbor identifiers plus common India (DISHA) identifiers."""
from __future__ import annotations

import re

from langchain_core.tools import tool

PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,2}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|medical record(?: number)?|patient id|PID)\s*[:#]?\s*[A-Z0-9-]{4,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth|born(?: on)?)\s*[:\-]?\s*[\d/\-.]{6,10}\b", re.I)),
    ("DATE", re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Blvd)\b")),
    ("NAME", re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Patient|patient named|Dr)\.?\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b")),
]


def redact(text: str) -> tuple[str, list[str]]:
    """Replace identifiers with [REDACTED:<TYPE>]; returns (clean text, list of types found)."""
    found: list[str] = []
    for label, rx in PATTERNS:
        def _sub(_m, label=label):
            found.append(label)
            return f"[REDACTED:{label}]"
        text = rx.sub(_sub, text)
    return text, found


@tool
def phi_redaction_scrubber(text: str) -> dict:
    """Redact HIPAA/DISHA PHI identifiers (names, SSN, MRN, DOB, phone, email, address, Aadhaar, IP) from text.
    Returns {'redacted_text': str, 'phi_types': list[str]}."""
    clean, kinds = redact(text)
    return {"redacted_text": clean, "phi_types": sorted(set(kinds))}

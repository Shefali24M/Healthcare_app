"""Ingest PDF / DOCX / FHIR-JSON files into plain text with '## ' section markers."""
from __future__ import annotations

import json
import re
from pathlib import Path

HEADING = re.compile(r"^\d+\.\s+[A-Z]")


def _structure(lines: list[str]) -> str:
    """Mark numbered headings and re-join wrapped body lines so a sentence is never split across lines."""
    out: list[str] = []
    body: list[str] = []

    def flush() -> None:
        if body:
            out.append(" ".join(body))
            body.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if HEADING.match(line) and len(line) < 80:
            flush()
            out.append("## " + line)
        else:
            body.append(line)
    flush()
    return "\n".join(out)


def load_document(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        pages = [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
        text = _structure("\n".join(pages).splitlines())
    elif suffix == ".docx":
        from docx import Document
        text = _structure([p.text for p in Document(str(path)).paragraphs])
    elif suffix == ".json":
        bundle = json.loads(path.read_text())
        parts: list[str] = []
        for entry in bundle.get("entry", []):
            res = entry["resource"]
            coding = (res.get("code", {}).get("coding") or [{}])[0]
            parts.append(f"## {res['resourceType']} {res.get('id', '')}")
            if coding.get("display"):
                parts.append(f"{coding['display']} (RxNorm {coding.get('code')}).")
            parts += [c.get("reference", "") + "." for c in res.get("contraindication", [])]
            parts.append(res.get("text", ""))
        text = "\n".join(parts)
    else:
        raise ValueError(f"unsupported file type: {path}")
    return {"doc_id": path.stem, "source": path.name, "text": text}


def load_corpus(directory: Path) -> list[dict]:
    allowed = {".pdf", ".docx", ".json"}
    return [load_document(p) for p in sorted(directory.iterdir()) if p.suffix.lower() in allowed]

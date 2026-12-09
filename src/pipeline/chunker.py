"""Entity-aware sentence chunking with token budget + overlap and chunk<->entity pointers."""
from __future__ import annotations

import re

from src.config import get_settings
from src.pipeline.ontology import find_entities

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

try:  # tiktoken downloads its vocabulary on first use; fall back to a word-level estimate offline
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    _ENC.encode("probe")
except Exception:  # pragma: no cover - depends on network
    _ENC = None


def count_tokens(text: str) -> int:
    if _ENC is not None:
        return len(_ENC.encode(text))
    return len(re.findall(r"\w+|[^\w\s]", text))


def _split_sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    header, lines = "Document", []
    for line in text.splitlines():
        if line.startswith("## "):
            if lines:
                sections.append((header, lines))
            header, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if lines:
        sections.append((header, lines))
    return sections


def _build(doc: dict, header: str, sentences: list[str], index: int) -> dict:
    text = f"[{header}] " + " ".join(sentences)
    return {"chunk_id": f"{doc['doc_id']}::c{index}", "doc_id": doc["doc_id"], "source": doc["source"],
            "section": header, "text": text, "tokens": count_tokens(text), "entity_ids": find_entities(text)}


def chunk_document(doc: dict, size: int | None = None, overlap: int | None = None) -> list[dict]:
    hp = get_settings().hp
    size = size or hp.chunk_size
    overlap = hp.chunk_overlap if overlap is None else overlap
    chunks: list[dict] = []
    for header, lines in _split_sections(doc["text"]):
        sentences = [s for line in lines for s in SENT_RE.split(line) if s.strip()]
        window: list[str] = []
        used = 0
        for sent in sentences:
            cost = count_tokens(sent)
            if window and used + cost > size:
                chunks.append(_build(doc, header, window, len(chunks)))
                carry: list[str] = []
                carried = 0
                for prev in reversed(window):  # keep trailing sentences within the overlap budget
                    c = count_tokens(prev)
                    if carried + c > overlap:
                        break
                    carry.insert(0, prev)
                    carried += c
                window, used = carry, carried
            window.append(sent)
            used += cost
        if window:
            chunks.append(_build(doc, header, window, len(chunks)))
    for i, chunk in enumerate(chunks):
        chunk["prev_chunk"] = chunks[i - 1]["chunk_id"] if i else None
        chunk["next_chunk"] = chunks[i + 1]["chunk_id"] if i + 1 < len(chunks) else None
    return chunks

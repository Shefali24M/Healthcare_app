"""LangChain tools bound to the reasoning node, plus citation helpers."""
from __future__ import annotations

import re

from langchain_core.tools import tool

from src.config import get_settings
from src.graph.retrieval import edge_text, get_retriever
from src.pipeline.ontology import find_entities, resolve

CITE_RE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")


def cite_tag(edge: dict, chunks: dict) -> str:
    first = edge["provenance"][0] if edge["provenance"] else None
    doc = chunks[first]["doc_id"] if first in chunks else "UNKNOWN"
    return f"[Source: {doc} | {edge['edge_id']}]"


@tool
def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2) -> dict:
    """Traverse the clinical property graph from seed entities (names, brands, ICD-10/RxNorm codes or node IDs)
    for 1-3 hops, returning the top-K weighted triples with citation tags."""
    r, hp = get_retriever(), get_settings().hp
    ids: list[str] = []
    for s in seed_entities:
        ids += [s] if s in r.pg.g else ([resolve(s)] if resolve(s) else find_entities(s))
    ids = list(dict.fromkeys(ids))
    edges = r.expand(ids, max(1, min(3, max_hops)), hp.top_k_edges)
    return {"seeds": ids, "triples": [
        {"triple": edge_text(e["head"], e, e["tail"]), "hop": e["hop"], "weight": e["weight"],
         "citation": cite_tag(e, r.chunks)} for e in edges]}


@tool
def citation_verifier(claim: str, subgraph_context: list[dict]) -> dict:
    """Verify a claim sentence is grounded: it must carry >=1 [Source: Doc_ID | Node/Edge_ID] citation, every cited
    edge must exist in the supplied subgraph context (list of edges with 'edge_id'), and the claim must mention
    an entity of a cited edge. Returns {'supported': bool, 'reason': str}."""
    cites = CITE_RE.findall(claim)
    if not cites:
        return {"supported": False, "reason": "no citation"}
    known = {e["edge_id"]: e for e in subgraph_context}
    mentioned = set(find_entities(CITE_RE.sub("", claim)))
    for _doc, ref in cites:
        edge = known.get(ref.strip())
        if edge is None:
            return {"supported": False, "reason": f"citation not in context: {ref}"}
        if mentioned and not ({edge["head"], edge["tail"]} & mentioned):
            return {"supported": False, "reason": f"claim does not mention cited edge entities: {ref}"}
    return {"supported": True, "reason": "ok"}

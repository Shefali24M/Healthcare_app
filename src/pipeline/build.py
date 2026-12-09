"""Build the index: ingest -> chunk -> extract -> graph -> communities -> embed (3 levels) -> persist."""
from __future__ import annotations

import json
import sys
import time

from src.config import get_settings
from src.pipeline.chunker import chunk_document
from src.pipeline.embedder import embed, embedder_name
from src.pipeline.extractor import dedupe, extract_rule_based, extract_with_llm
from src.pipeline.graph_store import PropertyGraph
from src.pipeline.loader import load_corpus
from src.pipeline.ontology import ENTITIES
from src.pipeline.vector_index import VectorIndex


def _fact(u: str, d: dict, v: str) -> str:
    return f"{ENTITIES[u]['name']} {d['relation'].lower().replace('_', ' ')} {ENTITIES[v]['name']}"


def describe_entity(pg: PropertyGraph, node: str) -> str:
    attrs = pg.g.nodes[node]
    facts = [_fact(u, d, v) for u, v, d in pg.neighbors(node)]
    codes = ", ".join(f"{k} {v}" for k, v in attrs.get("codes", {}).items())
    return f"{attrs['name']} ({attrs['type']}{'; ' + codes if codes else ''}). " + "; ".join(facts[:12])


def build_index(use_llm: bool = False) -> dict:
    st = get_settings()
    started = time.time()
    docs = load_corpus(st.data_dir / "synthetic")
    chunks = [c for d in docs for c in chunk_document(d)]
    triples = dedupe(extract_rule_based(chunks) + (extract_with_llm(chunks) if use_llm else []))

    pg = PropertyGraph(st.tenant_id)
    pg.add_triples(triples)

    entity_chunks: dict[str, list[str]] = {}
    for c in chunks:
        for e in c["entity_ids"]:
            entity_chunks.setdefault(e, []).append(c["chunk_id"])
    for node in pg.g.nodes:
        pg.g.nodes[node]["chunk_ids"] = entity_chunks.get(node, [])
        pg.g.nodes[node]["description"] = describe_entity(pg, node)

    communities = pg.communities()
    summaries = []
    for i, members in enumerate(communities):
        names = [ENTITIES[n]["name"] for n in sorted(members)]
        facts = [_fact(u, d, v) for u, v, d in pg.g.edges(data=True) if u in members and v in members]
        summaries.append({"community_id": f"COMM:{i}", "members": sorted(members),
                          "summary": f"Community of {', '.join(names)}. " + "; ".join(facts[:20])})

    texts, metas = [], []
    for node in pg.g.nodes:
        texts.append(pg.g.nodes[node]["description"]); metas.append({"kind": "entity", "ref": node})
    for s in summaries:
        texts.append(s["summary"]); metas.append({"kind": "community", "ref": s["community_id"]})
    for c in chunks:
        texts.append(c["text"]); metas.append({"kind": "chunk", "ref": c["chunk_id"]})
    vectors = embed(texts)
    index = VectorIndex(vectors.shape[1], st.tenant_id)
    index.add(vectors, metas)
    index.build()

    pg.save(st.index_dir / "graph.json")
    index.save(st.index_dir)
    (st.index_dir / "chunks.json").write_text(json.dumps(chunks))
    (st.index_dir / "communities.json").write_text(json.dumps(summaries))
    (st.index_dir / "triples.json").write_text(json.dumps(triples))
    stats = {"docs": len(docs), "chunks": len(chunks), "triples": len(triples), "nodes": pg.g.number_of_nodes(),
             "edges": pg.g.number_of_edges(), "communities": len(communities), "vectors": len(metas),
             "embedder": embedder_name(), "seconds": round(time.time() - started, 2)}
    (st.index_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    print(json.dumps(build_index(use_llm="--llm" in sys.argv), indent=2))

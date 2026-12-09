"""Hybrid retrieval: dense entity hits + graph centrality fused by RRF, then pruned multi-hop traversal."""
from __future__ import annotations

import json
from functools import lru_cache

import networkx as nx

from src.config import get_settings
from src.pipeline.chunker import count_tokens
from src.pipeline.graph_store import PropertyGraph
from src.pipeline.ontology import ENTITIES, find_entities
from src.pipeline.vector_index import VectorIndex

SYMMETRIC = {"INTERACTS_WITH", "CONTRAINDICATED_WITH"}


def edge_text(head: str, data: dict, tail: str) -> str:
    return f"{ENTITIES[head]['name']} --{data['relation']}--> {ENTITIES[tail]['name']}"


class Retriever:
    def __init__(self) -> None:
        st = get_settings()
        self.pg = PropertyGraph.load(st.index_dir / "graph.json")
        self.vi = VectorIndex.load(st.index_dir)
        self.chunks = {c["chunk_id"]: c for c in json.loads((st.index_dir / "chunks.json").read_text())}
        self.centrality = nx.degree_centrality(self.pg.g) if self.pg.g.number_of_nodes() else {}

    def seed_entities(self, query: str, qvec, top: int = 3, rrf_k: int | None = None,
                      explicit: list[str] | None = None) -> list[str]:
        """Entities named in the query first, then dense+centrality candidates fused with reciprocal-rank fusion."""
        rrf_k = rrf_k or get_settings().hp.rrf_k
        seeds = list(explicit if explicit is not None else find_entities(query))
        dense = [m["ref"] for m, sim in self.vi.search(qvec, k=8, kind="entity") if sim >= 0.6]
        by_centrality = sorted(dense, key=lambda n: -self.centrality.get(n, 0))
        score: dict[str, float] = {}
        for ranking in (dense, by_centrality):
            for rank, node in enumerate(ranking):
                score[node] = score.get(node, 0.0) + 1.0 / (rrf_k + rank + 1)
        for node in sorted(score, key=score.get, reverse=True):
            if len(seeds) >= max(top, len(explicit or [])):
                break
            if node not in seeds:
                seeds.append(node)
        return seeds

    def expand(self, seeds: list[str], max_hops: int, top_k: int, prune: bool = True) -> list[dict]:
        """Breadth-first traversal from each seed; edge score = weight / hop; keep top_k per seed."""
        merged: dict[str, dict] = {}
        for seed in seeds:
            best: dict[str, dict] = {}
            frontier, visited = {seed}, {seed}
            for hop in range(1, max_hops + 1):
                nxt: set[str] = set()
                for node in frontier:
                    for u, v, d in self.pg.neighbors(node):
                        if u == v:
                            continue
                        score = d["weight"] / hop
                        cur = best.get(d["edge_id"])
                        if cur is None or cur["score"] < score:
                            best[d["edge_id"]] = {"edge_id": d["edge_id"], "head": u, "relation": d["relation"], "tail": v,
                                                  "weight": d["weight"], "hop": hop, "score": score,
                                                  "provenance": d["provenance"], "seed": seed}
                        other = v if u == node else u
                        if other not in visited:
                            nxt.add(other)
                visited |= nxt
                frontier = nxt
            ranked = sorted(best.values(), key=lambda e: -e["score"])
            for edge in (ranked[:top_k] if prune else ranked):
                merged.setdefault(edge["edge_id"], edge)
        result, mirrored = [], set()
        for edge in sorted(merged.values(), key=lambda e: (e["hop"], -e["weight"])):
            if prune and edge["relation"] in SYMMETRIC:  # A<->B stated twice: keep one
                key = (frozenset((edge["head"], edge["tail"])), edge["relation"])
                if key in mirrored:
                    continue
                mirrored.add(key)
            result.append(edge)
        return result

    def baseline_tokens(self, seeds: list[str], max_hops: int) -> int:
        """Token cost of the naive context: every reachable edge plus all of its parent chunks."""
        raw = self.expand(seeds, max_hops, top_k=10 ** 6, prune=False)
        chunk_ids = {c for e in raw for c in e["provenance"]}
        text = " ".join(f"{edge_text(e['head'], e, e['tail'])}  [Source: {e['provenance'][0].split('::')[0]} | {e['edge_id']}]"
                        for e in raw)
        return count_tokens(text) + sum(self.chunks[c]["tokens"] for c in chunk_ids if c in self.chunks)

    def retrieve(self, query: str, qvec, max_hops: int, top_k: int, explicit: list[str] | None = None) -> dict:
        seeds = self.seed_entities(query, qvec, explicit=explicit)
        edges = self.expand(seeds, max_hops, top_k)
        chunk_ids = list(dict.fromkeys(c for e in edges for c in e["provenance"]))
        chunks = [self.chunks[c] for c in chunk_ids if c in self.chunks][:6]
        return {"seeds": seeds, "edges": edges, "chunks": chunks,
                "baseline_tokens": self.baseline_tokens(seeds, max_hops)}


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()


def reset_retriever() -> None:
    get_retriever.cache_clear()

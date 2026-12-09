"""Tenant-scoped property graph (entity -> typed edge -> entity) with JSON persistence."""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from src.pipeline.ontology import ENTITIES


class PropertyGraph:
    def __init__(self, tenant_id: str):
        self.tenant_id = tenant_id
        self.g = nx.MultiDiGraph()

    def add_triples(self, triples: list[dict]) -> None:
        for t in triples:
            for node in (t["head"], t["tail"]):
                if node not in self.g:
                    e = ENTITIES[node]
                    self.g.add_node(node, name=e["name"], type=e["type"], codes=e["codes"], tenant_id=self.tenant_id)
            self.g.add_edge(t["head"], t["tail"], key=t["relation"], relation=t["relation"], weight=t["weight"],
                            provenance=t.get("provenance_all", [t["provenance"]]),
                            edge_id=f"{t['head']}|{t['relation']}|{t['tail']}")

    def neighbors(self, node: str):
        """Yield (u, v, data) for every edge touching node, outgoing first then incoming."""
        for u, v, _k, d in self.g.out_edges(node, keys=True, data=True):
            yield u, v, d
        for u, v, _k, d in self.g.in_edges(node, keys=True, data=True):
            yield u, v, d

    def communities(self) -> list[set[str]]:
        undirected = nx.Graph(self.g.to_undirected())
        if undirected.number_of_nodes() == 0:
            return []
        return [set(c) for c in nx.community.greedy_modularity_communities(undirected, weight="weight")]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"tenant_id": self.tenant_id, "graph": nx.node_link_data(self.g, edges="edges")}))

    @classmethod
    def load(cls, path: Path) -> "PropertyGraph":
        raw = json.loads(path.read_text())
        pg = cls(raw["tenant_id"])
        pg.g = nx.node_link_graph(raw["graph"], directed=True, multigraph=True, edges="edges")
        return pg

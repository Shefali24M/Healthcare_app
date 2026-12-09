"""MCP server: graph traversal (local property graph by default; the seam for a hosted graph store)."""
import re

from mcp.server.mcpserver import MCPServer

from src.config import get_settings
from src.graph.retrieval import get_retriever
from src.pipeline.ontology import find_entities, resolve

server = MCPServer("mcp-azure-cosmos-graph")


@server.tool()
def traverse(seed: str, max_hops: int = 2, tenant_id: str = "") -> dict:
    """Traverse the tenant-scoped property graph from a seed entity for 1-3 hops (top-K weighted edges)."""
    st = get_settings()
    if tenant_id and tenant_id != st.tenant_id:
        return {"error": "tenant_isolation_violation", "triples": []}
    r = get_retriever()
    node = resolve(seed) or (find_entities(seed) or [None])[0]
    if not node or node not in r.pg.g:
        return {"error": "unknown_entity", "triples": []}
    edges = r.expand([node], max(1, min(3, max_hops)), st.hp.top_k_edges)
    return {"seed": node, "triples": [{"edge_id": e["edge_id"], "hop": e["hop"], "weight": e["weight"]} for e in edges]}


@server.tool()
def cypher(query: str) -> dict:
    """Read-only Cypher-style lookup: MATCH (a)-[r:REL]->(b) RETURN ... (relationship filter only)."""
    m = re.search(r"\[\w*:(\w+)\]", query)
    rel = m.group(1) if m else None
    g = get_retriever().pg.g
    rows = [{"head": u, "relation": d["relation"], "tail": v} for u, v, d in g.edges(data=True)
            if not rel or d["relation"] == rel]
    return {"rows": rows[:50]}


if __name__ == "__main__":
    server.run()

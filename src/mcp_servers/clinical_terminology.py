"""MCP server: clinical terminology (brand/generic, ICD-10, RxNorm lookup)."""
from mcp.server.mcpserver import MCPServer

from src.pipeline.ontology import ENTITIES, find_entities, resolve

server = MCPServer("mcp-clinical-terminology")


@server.tool()
def lookup_code(term: str) -> dict:
    """Resolve a drug brand/generic name, ICD-10 or RxNorm code to its canonical node."""
    node = resolve(term)
    return {"found": bool(node), **(ENTITIES[node] if node else {})}


@server.tool()
def extract_entities(text: str) -> dict:
    """Find all canonical clinical entities mentioned in free text."""
    return {"entities": [ENTITIES[i] for i in find_entities(text)]}


if __name__ == "__main__":
    server.run()

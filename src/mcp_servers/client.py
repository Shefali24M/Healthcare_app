"""In-process MCP client: invokes tools on the bundled servers over the MCP protocol."""
import asyncio
import json

from mcp.client import Client

from src.mcp_servers.azure_cosmos_graph import server as cosmos_graph
from src.mcp_servers.clinical_terminology import server as terminology
from src.mcp_servers.telemetry_store import server as telemetry

SERVERS = {
    "mcp-clinical-terminology": terminology,
    "mcp-azure-cosmos-graph": cosmos_graph,
    "mcp-telemetry-store": telemetry,
}


async def acall(server: str, tool: str, args: dict):
    async with Client(SERVERS[server]) as client:
        result = await client.call_tool(tool, args)
        structured = getattr(result, "structured_content", None)
        return structured if structured else json.loads(result.content[0].text)


def call(server: str, tool: str, args: dict):
    return asyncio.run(acall(server, tool, args))


async def alist(server: str) -> list[str]:
    async with Client(SERVERS[server]) as client:
        return [t.name for t in (await client.list_tools()).tools]

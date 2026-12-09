"""MCP server: telemetry store (metrics, incidents, recent traces)."""
from mcp.server.mcpserver import MCPServer

from src.agents import observability
from src.agents.sre import get_sre

server = MCPServer("mcp-telemetry-store")


@server.tool()
def query_metrics() -> dict:
    """Rolling KPIs: P95 latency, cache hit ratio, faithfulness, recall, token reduction."""
    return observability.kpis()


@server.tool()
def query_incidents(limit: int = 20) -> dict:
    """Recent SRE alerts and mitigations."""
    return {"events": get_sre().status()["events"][-limit:]}


@server.tool()
def recent_traces(limit: int = 10) -> dict:
    """Most recent query traces."""
    return {"traces": observability.recent(limit)}


if __name__ == "__main__":
    server.run()

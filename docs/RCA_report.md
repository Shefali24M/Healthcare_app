# Root Cause Analysis Report

- **Generated:** 2026-12-09 06:50:57 UTC
- **Trigger alerts:** {'p95_latency_breach': 1}
- **Traces analysed:** 2 (P50 2685 ms, P95 2685 ms, max 2685 ms)

## Findings
- P95 breach; dominant stage is **llm_synthesis** (2453 ms cumulative).

## Stage latency breakdown (cumulative ms)
- llm_synthesis: 2453
- cache_lookup: 167
- graph_traversal: 31
- mcp_tool_calls: 23
- citation_verify: 20
- finalize: 2
- guard: 1

## Correlated failures
- none

## Remediation
1. Throttle `max_hops` to 1 (the SRE agent does this automatically).
1. Raise semantic-cache coverage and scale out API replicas.

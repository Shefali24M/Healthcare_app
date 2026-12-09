"""RCA agent: correlates SRE alerts with recent traces and writes docs/RCA_report.md."""
from __future__ import annotations

import time
from collections import Counter

from src.agents import observability
from src.config import ROOT


def generate_rca(alerts: list[dict], traces: list[dict] | None = None, write: bool = True) -> str:
    traces = traces if traces is not None else observability.recent(200)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    lat = sorted(t["latency_ms"]["total"] for t in traces) or [0]
    stage_ms: Counter = Counter()
    for t in traces:
        for stage, ms in t["latency_ms"].items():
            if stage != "total":
                stage_ms[stage] += ms
    slowest = stage_ms.most_common(1)[0][0] if stage_ms else "n/a"
    errored = [t for t in traces if t.get("error")]
    unfaithful = [t for t in traces if t.get("faithfulness") is not None and t["faithfulness"] < 0.95]
    seen = Counter(a["name"] for a in alerts)

    findings: list[str] = []
    fixes: list[str] = []
    if seen.get("p95_latency_breach"):
        findings.append(f"P95 breach; dominant stage is **{slowest}** ({stage_ms.get(slowest, 0):.0f} ms cumulative).")
        fixes += ["Throttle `max_hops` to 1 (the SRE agent does this automatically).",
                  "Raise semantic-cache coverage and scale out API replicas."]
    if seen.get("llm_http_429"):
        findings.append("LLM provider rate limiting (HTTP 429).")
        fixes.append("Route to the fallback model, add retry with jitter, request higher quota.")
    if seen.get("cosmos_ru_throttle"):
        findings.append("Graph store RU/s throttling.")
        fixes.append("Raise provisioned throughput or enable autoscale; lean on the subgraph cache.")
    if seen.get("circuit_breaker_open"):
        findings.append(f"Circuit breaker opened after repeated failures ({len(errored)} errored traces in window).")
        fixes.append("Inspect upstream dependency health and the recent errors listed below.")
    if seen.get("low_faithfulness"):
        findings.append(f"{len(unfaithful)} responses fell below the 0.95 faithfulness target.")
        fixes.append("Check pruning top_k (context may omit supporting edges) and re-run the citation regression.")
    if not findings:
        findings.append("No dominant cause identified from alerts.")
        fixes.append("Continue monitoring.")

    p50, p95 = lat[len(lat) // 2], lat[min(len(lat) - 1, int(0.95 * len(lat)))]
    lines = [
        "# Root Cause Analysis Report", "",
        f"- **Generated:** {stamp}",
        f"- **Trigger alerts:** {dict(seen)}",
        f"- **Traces analysed:** {len(traces)} (P50 {p50:.0f} ms, P95 {p95:.0f} ms, max {lat[-1]:.0f} ms)", "",
        "## Findings", *[f"- {f}" for f in findings], "",
        "## Stage latency breakdown (cumulative ms)",
        *([f"- {k}: {v:.0f}" for k, v in stage_ms.most_common()] or ["- n/a"]), "",
        "## Correlated failures",
        *([f"- query_id={t.get('query_id')} error={t.get('error')}" for t in errored[:5]] or ["- none"]), "",
        "## Remediation", *[f"1. {f}" for f in dict.fromkeys(fixes)], "",
    ]
    report = "\n".join(lines)
    if write:
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "RCA_report.md").write_text(report)
    return report

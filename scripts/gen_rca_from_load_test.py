"""Write docs/RCA_report.md for a load-test window from persisted traces.
Usage: python scripts/gen_rca_from_load_test.py "2026-01-01 10:00:00" "2026-01-01 10:05:00"   (UTC)"""
import calendar
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.rca import generate_rca  # noqa: E402


def to_epoch(text: str) -> int:
    return calendar.timegm(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


start, end = to_epoch(sys.argv[1]), to_epoch(sys.argv[2])
with open(ROOT / "data" / "telemetry" / "traces.jsonl") as fh:
    window = [t for t in map(json.loads, fh) if start <= t["ts"] <= end]
if not window:
    sys.exit("no traces in the requested window")
lat = sorted(t["latency_ms"]["total"] for t in window)
p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
throttled = sum(1 for t in window if t.get("sre"))
report = generate_rca([{"name": "inflight_load_throttle", "count": throttled}], window, write=False)
report += f"""
## Load-test window
- Traces in window: {len(window)}; requests where the SRE agent throttled traversal depth: {throttled}
- In-handler latency: P95 {p95:.0f} ms, max {lat[-1]:.0f} ms.
- In-handler timing cannot see queueing in a single worker process; compare against the client-observed P95.
- Remediation: record request arrival time to measure queue wait, run multiple workers behind a shared Redis cache.
"""
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "RCA_report.md").write_text(report)
print(report[:1500])

"""Observability agent: non-blocking trace capture (JSONL sink) and rolling KPIs."""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque

from src.config import get_settings

_lock = threading.Lock()
_window: deque = deque(maxlen=500)
_pending: queue.Queue = queue.Queue()


def _drain() -> None:
    path = get_settings().telemetry_dir / "traces.jsonl"
    with open(path, "a", buffering=1) as fh:  # single writer thread keeps request handlers off the disk
        while True:
            fh.write(json.dumps(_pending.get()) + "\n")


threading.Thread(target=_drain, daemon=True, name="trace-writer").start()


def emit(trace: dict) -> None:
    trace = {"ts": time.time(), **trace}
    with _lock:
        _window.append(trace)
    _pending.put(trace)


def recent(n: int = 100) -> list[dict]:
    with _lock:
        return list(_window)[-n:]


def _mean(values: list[float]):
    return round(sum(values) / len(values), 4) if values else None


def kpis() -> dict:
    with _lock:
        window = list(_window)
    if not window:
        return {"queries": 0}
    served = [t for t in window if not t.get("blocked")]
    latencies = sorted(t["latency_ms"]["total"] for t in window)
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]

    def pick(key: str, rows=served, uncached_only: bool = False):
        return _mean([t[key] for t in rows if t.get(key) is not None and not (uncached_only and t.get("cache_hit"))])

    return {
        "queries": len(window), "blocked": len(window) - len(served), "p95_latency_ms": round(p95, 1),
        "cache_hit_ratio": _mean([1.0 if t.get("cache_hit") else 0.0 for t in window]),
        "avg_faithfulness": pick("faithfulness"), "avg_context_recall": pick("context_recall"),
        "avg_token_reduction_pct": pick("token_reduction_pct"),
        "avg_token_reduction_pct_pruning_only": pick("token_reduction_pct", uncached_only=True),
        "total_prompt_tokens": sum(t.get("prompt_tokens", 0) for t in window),
    }

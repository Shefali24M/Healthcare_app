"""SRE agent: latency / 429 / RU-throttle monitoring, adaptive traversal depth, model fallback, circuit breaker."""
from __future__ import annotations

import os
import threading
import time
from collections import deque

from src.config import get_settings


class SREAgent:
    def __init__(self) -> None:
        env = os.getenv
        self.p95_limit_ms = float(env("SRE_P95_MS", "2500"))
        self.inflight_limit = int(env("SRE_INFLIGHT_LIMIT", "40"))
        self.breaker_errors = int(env("SRE_BREAKER_ERRORS", "5"))
        self.breaker_cooldown = float(env("SRE_BREAKER_COOLDOWN_S", "15"))
        self._lock = threading.Lock()
        self.latencies: deque = deque(maxlen=200)
        self.outcomes: deque = deque(maxlen=20)   # True = error
        self.events: list[dict] = []
        self.inflight = 0
        self.rate_limited = False
        self.ru_throttled = False
        self.breaker_open_until = 0.0
        self._alerts: list[dict] = []

    # -- request lifecycle ------------------------------------------------
    def enter(self) -> dict:
        """Routing decision for one request: traversal depth, model, breaker state."""
        with self._lock:
            self.inflight += 1
            p95 = self._p95()
            settings = get_settings()
            max_hops, reasons = settings.hp.max_hops, []
            if self.inflight > self.inflight_limit or p95 > self.p95_limit_ms or self.ru_throttled:
                max_hops = 1
                reasons.append("load_throttle_max_hops=1")
            model = settings.llm_model
            if self.rate_limited:
                model = settings.llm_fallback_model
                reasons.append("fallback_model_429")
            circuit_open = time.time() < self.breaker_open_until
            if circuit_open:
                reasons.append("circuit_open")
            if reasons:
                self._record("mitigation", ",".join(reasons), {"inflight": self.inflight, "p95_ms": round(p95, 1)})
            return {"max_hops": max_hops, "model": model, "circuit_open": circuit_open, "reasons": reasons}

    def exit(self, latency_ms: float, error: bool = False, status: int = 200, faithfulness: float | None = None) -> None:
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            self.latencies.append(latency_ms)
            self.outcomes.append(error)
            if status == 429:
                self.rate_limited = True
                self._record("alert", "llm_http_429", {})
            elif status == 200 and not error:
                self.rate_limited = False
            if error and sum(self.outcomes) >= self.breaker_errors:
                self.breaker_open_until = time.time() + self.breaker_cooldown
                self.outcomes.clear()
                self._record("alert", "circuit_breaker_open", {"cooldown_s": self.breaker_cooldown})
            if self._p95() > self.p95_limit_ms:
                self._record("alert", "p95_latency_breach", {"p95_ms": round(self._p95(), 1)})
            if faithfulness is not None and faithfulness < 0.95:
                self._record("alert", "low_faithfulness", {"faithfulness": faithfulness})

    def flag_ru_throttle(self, on: bool = True) -> None:
        self.ru_throttled = on
        if on:
            self._record("alert", "cosmos_ru_throttle", {})

    # -- helpers ------------------------------------------------------------
    def _p95(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]

    def _record(self, kind: str, name: str, detail: dict) -> None:
        event = {"ts": time.time(), "kind": kind, "name": name, **detail}
        self.events = (self.events + [event])[-200:]
        if kind == "alert":
            self._alerts.append(event)

    def take_alerts(self) -> list[dict]:
        with self._lock:
            alerts, self._alerts = self._alerts, []
            return alerts

    def status(self) -> dict:
        with self._lock:
            return {"p95_ms": round(self._p95(), 1), "inflight": self.inflight, "rate_limited": self.rate_limited,
                    "ru_throttled": self.ru_throttled, "circuit_open": time.time() < self.breaker_open_until,
                    "events": self.events[-20:]}


_agent = SREAgent()


def get_sre() -> SREAgent:
    return _agent

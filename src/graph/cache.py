"""Semantic answer cache (cosine >= threshold) with an exact-match fast path. Redis if configured, else memory."""
from __future__ import annotations

import json
import threading

import numpy as np

from src.config import get_settings


class SemanticCache:
    def __init__(self) -> None:
        st = get_settings()
        self.threshold = st.hp.cache_threshold
        self._lock = threading.Lock()
        self._entries_mem: list[dict] = []
        self._exact: dict[tuple, dict] = {}
        self._redis = None
        self.hits = self.misses = 0
        if st.redis_url:
            try:
                import redis
                self._redis = redis.Redis.from_url(st.redis_url, decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    @property
    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @staticmethod
    def normalize(query: str) -> str:
        return " ".join(query.lower().split())

    def get_exact(self, tenant: str, query: str) -> dict | None:
        value = self._exact.get((tenant, self.normalize(query)))
        if value is None:
            return None
        self.hits += 1
        return {**value, "cache_similarity": 1.0}

    def _tenant_entries(self, tenant: str) -> list[dict]:
        if self._redis:
            return [json.loads(v) for v in self._redis.hvals(f"semcache:{tenant}")]
        return [e for e in self._entries_mem if e["tenant"] == tenant]

    def get(self, tenant: str, qvec: np.ndarray) -> dict | None:
        best, best_sim = None, -1.0
        with self._lock:
            for entry in self._tenant_entries(tenant):
                sim = float(np.dot(qvec, np.asarray(entry["vec"], dtype="float32")))
                if sim > best_sim:
                    best, best_sim = entry, sim
            if best is not None and best_sim >= self.threshold:
                self.hits += 1
                return {**best["value"], "cache_similarity": round(best_sim, 4)}
            self.misses += 1
            return None

    def put(self, tenant: str, query: str, qvec: np.ndarray, value: dict) -> None:
        self._exact[(tenant, self.normalize(query))] = value
        entry = {"tenant": tenant, "query": query, "vec": qvec.tolist(), "value": value}
        with self._lock:
            if self._redis:
                self._redis.hset(f"semcache:{tenant}", str(abs(hash(query))), json.dumps(entry))
                self._redis.expire(f"semcache:{tenant}", 3600)
            else:
                self._entries_mem.append(entry)

    def clear(self) -> None:
        with self._lock:
            self._entries_mem.clear()
            self._exact.clear()
            self.hits = self.misses = 0
            if self._redis:
                self._redis.delete(*self._redis.keys("semcache:*") or ["semcache:_"])

"""Vector index over three granularities (entity / community / chunk): HNSW with a numpy fallback."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    def __init__(self, dim: int, tenant_id: str):
        self.dim, self.tenant_id = dim, tenant_id
        self.meta: list[dict] = []
        self.vecs = np.zeros((0, dim), dtype="float32")
        self._hnsw = None

    def add(self, vectors: np.ndarray, metas: list[dict]) -> None:
        self.vecs = np.vstack([self.vecs, vectors])
        self.meta += [{**m, "tenant_id": self.tenant_id} for m in metas]

    def build(self, M: int = 16, ef_construction: int = 200) -> None:
        try:
            import hnswlib
            index = hnswlib.Index(space="cosine", dim=self.dim)
            index.init_index(max_elements=max(len(self.meta), 1), ef_construction=ef_construction, M=M)
            index.add_items(self.vecs, np.arange(len(self.meta)))
            index.set_ef(64)
            self._hnsw = index
        except Exception:
            self._hnsw = None

    def search(self, qvec: np.ndarray, k: int = 10, kind: str | None = None) -> list[tuple[dict, float]]:
        """Top-k (meta, cosine similarity), restricted to this tenant and optionally one granularity."""
        if not self.meta:
            return []
        fetch = min(len(self.meta), k * 4 if kind else k)
        if self._hnsw is not None:
            labels, dists = self._hnsw.knn_query(qvec.reshape(1, -1), k=fetch)
            pairs = [(int(i), 1.0 - float(d)) for i, d in zip(labels[0], dists[0])]
        else:
            sims = self.vecs @ qvec
            pairs = [(int(i), float(sims[i])) for i in np.argsort(-sims)[:fetch]]
        hits = [(self.meta[i], s) for i, s in pairs
                if self.meta[i]["tenant_id"] == self.tenant_id and (kind is None or self.meta[i]["kind"] == kind)]
        return hits[:k]

    def save(self, directory: Path) -> None:
        np.save(directory / "vectors.npy", self.vecs)
        (directory / "vector_meta.json").write_text(
            json.dumps({"dim": self.dim, "tenant_id": self.tenant_id, "meta": self.meta}))

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        raw = json.loads((directory / "vector_meta.json").read_text())
        vi = cls(raw["dim"], raw["tenant_id"])
        vi.vecs, vi.meta = np.load(directory / "vectors.npy"), raw["meta"]
        vi.build()
        return vi

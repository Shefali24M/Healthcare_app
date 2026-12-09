"""Central configuration: tunable retrieval hyperparameters plus infrastructure settings."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


class Hyperparameters(BaseModel):
    chunk_size: int = 500                  # tokens per chunk
    chunk_overlap: int = 50                # tokens carried between chunks
    max_hops: int = Field(2, ge=1, le=3)   # traversal depth (SRE may throttle to 1)
    top_k_edges: int = 15                  # edges kept per seed after pruning
    rrf_k: int = 60                        # reciprocal-rank-fusion constant
    synthesis_temperature: float = 0.0
    extraction_temperature: float = 0.1
    cache_threshold: float = 0.94          # cosine similarity for a semantic cache hit


class Settings(BaseModel):
    api_key: str = ""
    llm_model: str = "claude-haiku-4-5"
    llm_fallback_model: str = "claude-sonnet-4-5"
    llm_deadline_s: float = 2.3
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    storage_backend: str = "local"
    redis_url: str = ""
    tenant_id: str = "hospital-001"
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "data" / "index"
    telemetry_dir: Path = ROOT / "data" / "telemetry"
    hp: Hyperparameters = Hyperparameters()


@lru_cache
def get_settings() -> Settings:
    env = os.getenv
    s = Settings(
        api_key=env("ANTHROPIC_API_KEY") or env("api_key") or env("API_KEY") or "",
        llm_model=env("LLM_MODEL", "claude-haiku-4-5"),
        llm_fallback_model=env("LLM_FALLBACK_MODEL", "claude-sonnet-4-5"),
        llm_deadline_s=float(env("LLM_DEADLINE_S", "2.3")),
        embedding_model=env("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        storage_backend=env("STORAGE_BACKEND", "local"),
        redis_url=env("REDIS_URL", ""),
        tenant_id=env("HOSPITAL_TENANT_ID", "hospital-001"),
    )
    s.index_dir.mkdir(parents=True, exist_ok=True)
    s.telemetry_dir.mkdir(parents=True, exist_ok=True)
    return s

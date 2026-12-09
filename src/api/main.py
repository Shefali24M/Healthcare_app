"""FastAPI service: Graph RAG query API, observability / SRE / RCA endpoints and the web UI."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agents import observability
from src.agents.sre import get_sre
from src.config import ROOT, get_settings
from src.graph.retrieval import get_retriever
from src.graph.workflow import get_app, get_cache, run_query
from src.pipeline.embedder import embed, embedder_name
from src.pipeline.ontology import ENTITIES


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (get_settings().index_dir / "graph.json").exists():
        from src.pipeline.build import build_index
        build_index()
    embed(["warmup"])
    get_retriever()
    get_app()
    try:  # warm the MCP path and the LLM connection so the first user request is not slow
        from src.graph.workflow import _client
        from src.mcp_servers.client import call as mcp_call
        mcp_call("mcp-clinical-terminology", "extract_entities", {"text": "warmup Eliquis"})
        mcp_call("mcp-azure-cosmos-graph", "traverse", {"seed": "Eliquis", "max_hops": 1})
        st = get_settings()
        if st.api_key:
            _client(st.llm_model, st.llm_deadline_s).invoke("Reply OK")
    except Exception:
        pass
    yield


app = FastAPI(title="Healthcare Graph RAG", version="1.0", lifespan=lifespan)


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    tenant_id: str | None = None


@lru_cache(maxsize=4096)
def _edge_view_cached(edge_id: str, hop: int, weight: float, doc: str | None) -> dict:
    head, rel, tail = edge_id.split("|")
    h, t = ENTITIES[head], ENTITIES[tail]
    return {"edge_id": edge_id, "head": head, "head_name": h["name"], "head_type": h["type"], "relation": rel,
            "tail": tail, "tail_name": t["name"], "tail_type": t["type"], "hop": hop,
            "weight": round(weight, 3), "doc": doc}


def _edge_view(e: dict) -> dict:
    doc = e["provenance"][0].split("::")[0] if e.get("provenance") else None
    return _edge_view_cached(e["edge_id"], e["hop"], e["weight"], doc)


@app.get("/health")
def health():
    return {"status": "ok", "embedder": embedder_name(), "cache_backend": get_cache().backend,
            "storage": get_settings().storage_backend, "sre": get_sre().status()}


@app.post("/query")
def query(body: QueryIn, details: bool = True):
    r = run_query(body.query, body.tenant_id)
    extra = {}
    if details:  # ?details=false skips the per-edge breakdown (load clients do not need it)
        extra = {"edges": [_edge_view(e) for e in (r.get("edges") or [])],
                 "seed_names": [ENTITIES[x]["name"] for x in (r.get("seeds") or [])]}
    return {**extra, "query_id": r["query_id"], "answer": r["answer"], "blocked": r["blocked"],
            "block_category": r.get("block_category"), "cache_hit": r.get("cache_hit", False),
            "faithfulness": r.get("faithfulness"), "context_recall": r.get("context_recall"),
            "token_reduction_pct": r.get("token_reduction_pct"), "prompt_tokens": r.get("prompt_tokens"),
            "baseline_tokens": r.get("baseline_tokens"), "covered": r.get("covered"), "attempts": r.get("attempts"),
            "max_hops": r.get("max_hops"), "sre_actions": r.get("sre_reasons"), "mcp_calls": r.get("mcp_calls"),
            "tool_calls": r.get("tool_calls"), "model": r.get("llm_used"), "seeds": r.get("seeds"),
            "latency_ms": r["timings"]}


@app.get("/config")
def config():
    return get_settings().hp.model_dump()


@app.get("/metrics")
def metrics():
    cache = get_cache()
    return {**observability.kpis(), "cache": {"backend": cache.backend, "hit_ratio": round(cache.hit_ratio, 4)}}


@app.get("/sre/status")
def sre_status():
    return get_sre().status()


@app.post("/sre/simulate/{kind}")
def sre_simulate(kind: str):
    """Fault injection for demos and load tests: 429 | ru | errors | reset."""
    sre = get_sre()
    if kind == "429":
        sre.rate_limited = True
        sre._record("alert", "llm_http_429", {"simulated": True})
    elif kind == "ru":
        sre.flag_ru_throttle(True)
    elif kind == "errors":
        for _ in range(sre.breaker_errors):
            sre.inflight += 1
            sre.exit(50, error=True)
    elif kind == "reset":
        sre.rate_limited = sre.ru_throttled = False
        sre.breaker_open_until = 0
    else:
        raise HTTPException(404, "unknown kind")
    if kind != "reset":
        from src.agents.rca import generate_rca
        generate_rca(sre.take_alerts())
    return sre.status()


@app.get("/rca", response_class=PlainTextResponse)
def rca():
    path = ROOT / "docs" / "RCA_report.md"
    return path.read_text() if path.exists() else "No RCA generated yet."


@app.get("/traces")
def traces(limit: int = 50):
    return observability.recent(limit)


@app.get("/graph")
def graph():
    g = get_retriever().pg.g
    return {"nodes": [{"id": n, "name": d["name"], "type": d["type"], "codes": d.get("codes", {})}
                      for n, d in g.nodes(data=True)],
            "links": [{"source": u, "target": v, "relation": d["relation"], "weight": d["weight"]}
                      for u, v, d in g.edges(data=True)]}


@app.get("/reports")
def reports():
    tests = ROOT / "tests"

    def read(rel: str):
        p = tests / rel
        return json.loads(p.read_text()) if p.exists() else None

    k6 = read("load/results/k6_summary.json")
    return {"red": read("red_team/asr_report.json"), "eval": read("eval/eval_report.json"),
            "k6": {"slim": k6["slim"]} if k6 else None}


@app.get("/dag")
def dag():
    g = get_app().get_graph()
    return {"nodes": list(g.nodes),
            "edges": [{"source": e.source, "target": e.target, "conditional": e.conditional} for e in g.edges]}


UI_DIR = Path(__file__).resolve().parents[2] / "ui"
if UI_DIR.exists():
    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")

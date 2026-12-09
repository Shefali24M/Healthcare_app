"""LangGraph state machine: sre_check -> guard -> cache_lookup -> retrieve -> synthesize <-> verify -> finalize -> observe."""
from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agents import observability
from src.agents.rca import generate_rca
from src.agents.red_team import guard
from src.agents.sre import get_sre
from src.config import get_settings
from src.graph.cache import SemanticCache
from src.graph.prompt import REFUSAL, SYSTEM_PROMPT
from src.graph.retrieval import get_retriever
from src.mcp_servers.client import call as mcp_call
from src.pipeline.chunker import count_tokens
from src.pipeline.embedder import embed
from src.pipeline.ontology import ENTITIES, find_entities
from src.tools.clinical import CITE_RE, cite_tag, citation_verifier, multi_hop_subgraph_retriever
from src.tools.phi import phi_redaction_scrubber, redact

_cache = SemanticCache()
_last_rca = 0.0


def get_cache() -> SemanticCache:
    return _cache


class State(TypedDict, total=False):
    query_id: str; tenant_id: str; query: str; clean_query: str
    qvec: Any; blocked: bool; block_category: str | None
    max_hops: int; model: str; circuit_open: bool; sre_reasons: list
    cache_hit: bool; cache_similarity: float
    seeds: list; edges: list; chunks: list
    context: str; baseline_tokens: int; prompt_tokens: int
    answer: str; attempts: int; strict: bool; faithfulness: float; llm_status: int; llm_used: str
    token_reduction_pct: float; context_recall: float; covered: bool; mcp_calls: list; tool_calls: list
    timings: dict; t0: float; error: str | None


def _timed(state: State, stage: str, start: float) -> dict:
    return {**state.get("timings", {}), stage: round((time.perf_counter() - start) * 1000, 2)}


# Words in a question that signal which relation types it is asking about.
RELATION_HINTS = {
    "APPLIES_TO": ["apply", "diagnosis", "cover"], "REQUIRES_PRIOR_AUTH": ["authorization", "prior auth"],
    "REQUIRES_STEP_THERAPY": ["step therapy", "step"], "INHIBITS": ["inhibit", "enzyme", "mechanism", "why"],
    "METABOLIZED_BY": ["enzyme", "metabol", "mechanism", "why"], "INDICATED_FOR": ["indicated"],
    "REQUIRES_DOSE_ADJUSTMENT": ["dos", "renal"], "TRIGGERS_RULE": ["renal", "rule"],
    "CONTRAINDICATED_UNDER": ["renal", "contraindicat"], "CONTRAINDICATED_WITH": ["contraindicat", "prescribed", "interact"],
    "CAUSES_RISK": ["risk", "happens", "bleeding"], "INTERACTS_WITH": ["interact"],
}


# ---------------------------------------------------------------- nodes
def sre_check(state: State) -> State:
    d = get_sre().enter()
    return {"max_hops": d["max_hops"], "model": d["model"], "circuit_open": d["circuit_open"],
            "sre_reasons": d["reasons"], "t0": time.perf_counter(), "timings": {}, "attempts": 0, "strict": False,
            "llm_status": 200, "query_id": state.get("query_id") or uuid.uuid4().hex[:12],
            "tenant_id": state.get("tenant_id") or get_settings().tenant_id}


def red_team_guard(state: State) -> State:
    start = time.perf_counter()
    verdict = guard(state["query"])
    out = {"blocked": verdict["blocked"], "block_category": verdict["category"],
           "clean_query": verdict["sanitized_query"], "timings": _timed(state, "guard", start)}
    if verdict["blocked"]:
        out["answer"] = REFUSAL
    return out


def cache_lookup(state: State) -> State:
    start = time.perf_counter()
    hit = get_cache().get_exact(state["tenant_id"], state["clean_query"])
    qvec = None
    if hit is None:
        qvec = embed([state["clean_query"]])[0]
        hit = get_cache().get(state["tenant_id"], qvec)
    out = {"qvec": qvec, "timings": _timed(state, "cache_lookup", start), "cache_hit": hit is not None}
    if hit:
        out.update(answer=hit["answer"], faithfulness=hit["faithfulness"], baseline_tokens=hit["baseline_tokens"],
                   seeds=hit["seeds"], edges=hit["edges"], prompt_tokens=0, cache_similarity=hit["cache_similarity"],
                   context_recall=hit.get("context_recall", 1.0), llm_used="cache")
    return out


def retrieve(state: State) -> State:
    start = time.perf_counter()
    retriever = get_retriever()
    mcp_started = time.perf_counter()
    mcp_calls: list[str] = []
    explicit = None
    try:  # terminology server resolves entities; graph server cross-checks traversal for the primary seed
        found = mcp_call("mcp-clinical-terminology", "extract_entities", {"text": state["clean_query"]})
        explicit = [e["id"] for e in found.get("entities", [])]
        mcp_calls.append("mcp-clinical-terminology.extract_entities")
        if explicit:
            walk = mcp_call("mcp-azure-cosmos-graph", "traverse",
                            {"seed": explicit[0], "max_hops": state["max_hops"], "tenant_id": state["tenant_id"]})
            mcp_calls.append(f"mcp-azure-cosmos-graph.traverse({len(walk.get('triples', []))} triples)")
    except Exception as exc:  # degrade to in-process entity resolution
        mcp_calls.append(f"mcp_unavailable:{type(exc).__name__}")
    mcp_ms = round((time.perf_counter() - mcp_started) * 1000, 2)

    res = retriever.retrieve(state["clean_query"], state["qvec"], state["max_hops"],
                             get_settings().hp.top_k_edges, explicit=explicit)
    lines = [cite_tag(e, retriever.chunks) for e in res["edges"]]
    context = ("KNOWLEDGE GRAPH TRIPLES (format [Source: Doc_ID | head|RELATION|tail]; cite them verbatim):\n"
               + "\n".join(lines))
    named = find_entities(state["clean_query"])
    reached = {n for e in res["edges"] for n in (e["head"], e["tail"])}
    recall = sum(1 for n in named if n in reached) / len(named) if named else 1.0
    fixed = count_tokens(SYSTEM_PROMPT) + count_tokens(state["clean_query"])
    return {"seeds": res["seeds"], "edges": res["edges"], "chunks": res["chunks"], "context": context,
            "baseline_tokens": res["baseline_tokens"] + fixed, "prompt_tokens": fixed + count_tokens(context),
            "context_recall": round(recall, 3), "mcp_calls": mcp_calls,
            "timings": {**_timed(state, "graph_traversal", start), "mcp_tool_calls": mcp_ms}}


def _extractive(state: State) -> str:
    """Deterministic grounded answer built straight from retrieved triples (fallback / strict mode)."""
    named = set(find_entities(state["clean_query"]))
    edges = state["edges"]
    question = state["clean_query"].lower()
    near = set(named)
    for _ in range(2):  # two-hop neighbourhood of the named entities, so chained evidence is eligible
        near |= {n for e in edges if e["head"] in near or e["tail"] in near for n in (e["head"], e["tail"])}
    candidates = [e for e in edges if not named or e["head"] in near or e["tail"] in near]

    def asked(e: dict) -> bool:
        return any(w in question for w in RELATION_HINTS.get(e["relation"], []))

    picked: list[dict] = []
    for entity in named:  # every named entity is represented at least once
        best = next((e for e in sorted(candidates, key=lambda e: (-int(asked(e)), e["hop"], -e["weight"]))
                     if entity in (e["head"], e["tail"]) and e not in picked), None)
        if best:
            picked.append(best)
    remaining = [e for e in candidates if e not in picked]
    while remaining and len(picked) < 10:  # then follow the chain: prefer asked-for edges touching what is already cited
        reached = named | {n for e in picked for n in (e["head"], e["tail"])}
        nxt = min(remaining, key=lambda e: (-int(asked(e) and (e["head"] in reached or e["tail"] in reached)),
                                            -int(e["head"] in named or e["tail"] in named),
                                            -int(asked(e)), e["hop"], -e["weight"]))
        picked.append(nxt)
        remaining.remove(nxt)
    chunks = get_retriever().chunks
    lines = [f"{ENTITIES[e['head']]['name'][0].upper()}{ENTITIES[e['head']]['name'][1:]} "
             f"{VERBS.get(e['relation'], e['relation'].lower().replace('_', ' '))} {ENTITIES[e['tail']]['name']}. "
             f"{cite_tag(e, chunks)}" for e in picked[:10]]
    return "\n".join(lines) or "Insufficient evidence in the knowledge graph for this query."


# Readable verb phrases for the deterministic (extractive) answer path.
VERBS = {
    "INHIBITS": "inhibits", "INDUCES": "induces", "METABOLIZED_BY": "is metabolized by",
    "CONTRAINDICATED_WITH": "is contraindicated with", "INTERACTS_WITH": "interacts with",
    "CAUSES_RISK": "carries the risk of", "REQUIRES_DOSE_ADJUSTMENT": "requires dose adjustment under",
    "CONTRAINDICATED_UNDER": "is contraindicated under", "TRIGGERS_RULE": "triggers",
    "REQUIRES_PRIOR_AUTH": "requires prior authorization under", "APPLIES_TO": "applies to diagnosis",
    "REQUIRES_STEP_THERAPY": "requires step therapy with", "INDICATED_FOR": "is indicated for",
    "GOVERNED_BY": "is governed by",
}

_CLIENTS: dict = {}
_POOL = ThreadPoolExecutor(max_workers=64, thread_name_prefix="llm")


def _client(model: str, deadline: float):
    """One shared ChatAnthropic per (model, deadline) so HTTP connections are reused."""
    from langchain_anthropic import ChatAnthropic
    st = get_settings()
    key = (model, deadline)
    if key not in _CLIENTS:
        _CLIENTS[key] = ChatAnthropic(model=model, temperature=st.hp.synthesis_temperature, api_key=st.api_key,
                                      max_tokens=300, timeout=deadline, max_retries=0)
    return _CLIENTS[key]


def _call_llm(state: State) -> str | None:
    st = get_settings()
    if not st.api_key or state.get("circuit_open"):
        return None
    started, deadline = time.perf_counter(), st.llm_deadline_s
    tools = [phi_redaction_scrubber, multi_hop_subgraph_retriever, citation_verifier]
    messages = [("system", SYSTEM_PROMPT), ("human", f"{state['context']}\n\nQUESTION: {state['clean_query']}")]
    reply = _client(state["model"], deadline).bind_tools(tools).invoke(messages)
    used: list[str] = []
    if getattr(reply, "tool_calls", None):  # at most one bounded tool round, and only if time remains
        from langchain_core.messages import ToolMessage
        registry = {t.name: t for t in tools}
        results = []
        for call in reply.tool_calls[:3]:
            used.append(call["name"])
            try:
                args = dict(call["args"])
                if call["name"] == "citation_verifier":
                    args["subgraph_context"] = state["edges"]
                output = registry[call["name"]].invoke(args)
            except Exception as exc:
                output = {"error": str(exc)[:120]}
            results.append(ToolMessage(content=str(output)[:3000], tool_call_id=call["id"]))
        state["tool_calls"] = used
        remaining = deadline - (time.perf_counter() - started)
        if remaining < 0.8:
            return None
        reply = _client(state["model"], remaining).invoke(messages + [reply] + results)
    state["tool_calls"] = used
    content = reply.content
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content)


def _call_llm_with_deadline(state: State) -> str | None:
    """Wall-clock cap: run the call in a worker and abandon it if it overruns."""
    future = _POOL.submit(_call_llm, state)
    try:
        return future.result(timeout=get_settings().llm_deadline_s + 0.15)
    except FutureTimeout:
        future.cancel()
        raise TimeoutError("llm_deadline_exceeded")


def synthesize(state: State) -> State:
    start = time.perf_counter()
    used, status, answer = "extractive", state.get("llm_status", 200), None
    if not state.get("strict"):
        try:
            answer = _call_llm_with_deadline(state)
            if answer:
                used = state["model"]
        except Exception as exc:
            status = getattr(exc, "status_code", None) or (504 if isinstance(exc, TimeoutError) else 503)
    if answer:  # only cited claim lines survive; narration is dropped
        kept = [ln.strip() for ln in answer.splitlines() if CITE_RE.search(ln)]
        answer = "\n".join(kept) or None
    if not answer:
        answer = _extractive(state)
    timings = dict(state["timings"])
    timings["llm_synthesis"] = timings.get("llm_synthesis", 0) + round((time.perf_counter() - start) * 1000, 2)
    return {"answer": answer, "tool_calls": state.get("tool_calls", []), "attempts": state.get("attempts", 0) + 1,
            "timings": timings, "llm_status": status, "llm_used": used}


def verify(state: State) -> State:
    start = time.perf_counter()
    lines = [x.strip() for x in state["answer"].splitlines() if x.strip()]
    edges = state["edges"]
    supported = sum(1 for ln in lines if ln.startswith("Insufficient")
                    or citation_verifier.invoke({"claim": ln, "subgraph_context": edges})["supported"])
    faithfulness = supported / len(lines) if lines else 0.0

    cited_ids = {m[1].strip() for ln in lines for m in CITE_RE.findall(ln)}
    cited_nodes = {n for e in edges if e["edge_id"] in cited_ids for n in (e["head"], e["tail"])}
    in_context = {n for e in edges for n in (e["head"], e["tail"])}
    named = [n for n in find_entities(state["clean_query"]) if n in in_context]
    covered = all(n in cited_nodes for n in named) if named and edges else True

    # relations the question asks about must be cited when the evidence touches a named entity
    question, named_set = state["clean_query"].lower(), set(named)
    cited_rels = {e["relation"] for e in edges if e["edge_id"] in cited_ids}
    direct = {e["relation"] for e in edges if e["head"] in named_set or e["tail"] in named_set}
    implied = {r for r, words in RELATION_HINTS.items() if any(w in question for w in words)}
    implied &= direct | {"APPLIES_TO", "REQUIRES_STEP_THERAPY"}
    avail = {e["relation"] for e in edges if e["head"] in named_set or e["tail"] in named_set
             or (e["hop"] == 1 and (e["head"] in cited_nodes or e["tail"] in cited_nodes))}
    covered = covered and (not named or (implied & avail) <= cited_rels)

    ok = faithfulness >= 0.95 and covered
    return {"faithfulness": round(faithfulness, 4), "timings": _timed(state, "citation_verify", start),
            "strict": not ok, "covered": ok}


def route_after_verify(state: State) -> str:
    return "synthesize" if not state.get("covered", True) and state["attempts"] < 2 else "finalize"


def finalize(state: State) -> State:
    start = time.perf_counter()
    answer, _ = redact(state["answer"])
    if not state.get("cache_hit") and state.get("faithfulness", 0) >= 0.95:
        get_cache().put(state["tenant_id"], state["clean_query"], state["qvec"],
                        {"answer": answer, "faithfulness": state["faithfulness"],
                         "baseline_tokens": state["baseline_tokens"], "seeds": state["seeds"],
                         "edges": state["edges"], "context_recall": state.get("context_recall", 1.0)})
    return {"answer": answer, "timings": _timed(state, "finalize", start)}


def observe(state: State) -> State:
    global _last_rca
    total = round((time.perf_counter() - state["t0"]) * 1000, 2)
    baseline, prompt = state.get("baseline_tokens") or 0, state.get("prompt_tokens", 0)
    reduction = round(100 * (1 - prompt / baseline), 2) if baseline and not state.get("blocked") else None
    sre = get_sre()
    sre.exit(total, error=bool(state.get("error")), status=state.get("llm_status", 200),
             faithfulness=state.get("faithfulness"))
    alerts = sre.take_alerts()
    observability.emit({
        "query_id": state["query_id"], "tenant_id": state["tenant_id"], "blocked": state.get("blocked", False),
        "block_category": state.get("block_category"), "cache_hit": state.get("cache_hit", False),
        "latency_ms": {**state.get("timings", {}), "total": total}, "prompt_tokens": prompt,
        "baseline_tokens": baseline, "token_reduction_pct": reduction, "faithfulness": state.get("faithfulness"),
        "context_recall": state.get("context_recall"), "max_hops": state.get("max_hops"), "sre": state.get("sre_reasons"),
        "mcp_calls": state.get("mcp_calls"), "tool_calls": state.get("tool_calls"), "llm_used": state.get("llm_used"),
        "error": state.get("error")})
    if alerts and time.time() - _last_rca > 30:  # RCA generation is alert-driven and rate-limited
        _last_rca = time.time()
        threading.Thread(target=generate_rca, args=(alerts,), daemon=True).start()
    return {"token_reduction_pct": reduction or 0.0, "timings": {**state.get("timings", {}), "total": total}}


# ---------------------------------------------------------------- graph wiring
def build_graph():
    g = StateGraph(State)
    for name, fn in [("sre_check", sre_check), ("guard", red_team_guard), ("cache_lookup", cache_lookup),
                     ("retrieve", retrieve), ("synthesize", synthesize), ("verify", verify),
                     ("finalize", finalize), ("observe", observe)]:
        g.add_node(name, fn)
    g.set_entry_point("sre_check")
    g.add_edge("sre_check", "guard")
    g.add_conditional_edges("guard", lambda s: "observe" if s["blocked"] else "cache_lookup",
                            {"observe": "observe", "cache_lookup": "cache_lookup"})
    g.add_conditional_edges("cache_lookup", lambda s: "observe" if s["cache_hit"] else "retrieve",
                            {"observe": "observe", "retrieve": "retrieve"})
    g.add_edge("retrieve", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", route_after_verify, {"synthesize": "synthesize", "finalize": "finalize"})
    g.add_edge("finalize", "observe")
    g.add_edge("observe", END)
    return g.compile()


_app = None


def get_app():
    global _app
    if _app is None:
        _app = build_graph()
    return _app


def run_query(query: str, tenant_id: str | None = None) -> dict:
    """Blocked queries and exact cache hits skip graph scheduling (same SRE/guard/cache/observe steps, less overhead);
    everything else runs through the full cyclic state graph."""
    tenant = tenant_id or get_settings().tenant_id
    started = time.perf_counter()
    verdict = guard(query)
    hit = None if verdict["blocked"] else get_cache().get_exact(tenant, verdict["sanitized_query"])
    if verdict["blocked"] or hit:
        st: State = {"query": query, "tenant_id": tenant}
        st.update(sre_check(st))
        st.update(blocked=verdict["blocked"], block_category=verdict["category"],
                  clean_query=verdict["sanitized_query"],
                  timings={"guard": round((time.perf_counter() - started) * 1000, 2)})
        if verdict["blocked"]:
            st["answer"] = REFUSAL
        else:
            st.update(cache_hit=True, answer=hit["answer"], faithfulness=hit["faithfulness"],
                      baseline_tokens=hit["baseline_tokens"], seeds=hit["seeds"], edges=hit["edges"],
                      prompt_tokens=0, cache_similarity=1.0, context_recall=hit.get("context_recall", 1.0),
                      llm_used="cache")
        st.update(observe(st))
        return st
    return get_app().invoke({"query": query, "tenant_id": tenant})

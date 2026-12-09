"""Gold-set evaluation: context recall@K, faithfulness, multi-hop citation accuracy, token reduction (uncached).
Usage: python tests/eval/run_eval.py [repeats]   ->  tests/eval/eval_report.json"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.sre import get_sre  # noqa: E402
from src.graph.retrieval import get_retriever  # noqa: E402
from src.graph.workflow import get_cache, run_query  # noqa: E402
from src.pipeline.embedder import embed  # noqa: E402

HERE = Path(__file__).parent
SYMMETRIC = ("CONTRAINDICATED_WITH", "INTERACTS_WITH")


def variants(edge_id: str) -> set[str]:
    head, rel, tail = edge_id.split("|")
    return {edge_id, f"{tail}|{rel}|{head}"} if rel in SYMMETRIC else {edge_id}


def main() -> None:
    cases = json.loads((HERE / "eval_cases.json").read_text())
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    embed(["warmup"]); get_retriever(); get_cache().clear()
    run_query("Which CYP enzyme does clarithromycin inhibit?")      # warm model + connections
    rows = []
    for case in [c for _ in range(repeats) for c in cases]:
        get_cache().clear()                                           # every query is measured uncached
        get_sre().latencies.clear()                                   # keep warm-up latency from throttling hops
        r = run_query(case["q"])
        got = {e["edge_id"] for e in r["edges"]}
        cited = [g for g in case["gold"] if any(v in r["answer"] for v in variants(g))]
        rows.append({"id": case["id"], "hops": case["hops"],
                     "recall": sum(bool(variants(g) & got) for g in case["gold"]) / len(case["gold"]),
                     "all_cited": len(cited) == len(case["gold"]), "cited_frac": len(cited) / len(case["gold"]),
                     "faithfulness": r.get("faithfulness"), "token_reduction_pct": r.get("token_reduction_pct"),
                     "latency_ms": r["timings"]["total"], "model": r.get("llm_used")})
    multi = [x for x in rows if x["hops"] >= 2]
    mean = lambda k: round(sum(x[k] for x in rows) / len(rows), 4)  # noqa: E731
    lat = sorted(x["latency_ms"] for x in rows)
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "cases": len(cases),
        "context_recall_at_k": mean("recall"), "faithfulness": mean("faithfulness"),
        "multi_hop_accuracy_pct": round(100 * sum(x["all_cited"] for x in multi) / len(multi), 1),
        "avg_token_reduction_pct_uncached": mean("token_reduction_pct"),
        "p95_latency_ms_uncached_llm": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "p50_latency_ms_uncached_llm": lat[len(lat) // 2], "samples": len(rows),
        "llm_answered_pct": round(100 * sum(x["model"] != "extractive" for x in rows) / len(rows), 1), "rows": rows}
    (HERE / "eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for x in rows:
        if x["recall"] < 1 or not x["all_cited"]:
            print("MISS", x)


if __name__ == "__main__":
    main()

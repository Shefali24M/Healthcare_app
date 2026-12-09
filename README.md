# Healthcare Graph RAG

A clinical and regulatory question-answering service built on a knowledge graph. It answers multi-hop questions about drug interactions, renal dosing rules, prior-authorization policies and indications. Every statement in an answer carries a citation to the document and graph edge that supports it, and the service refuses unsafe requests such as diagnoses, prescriptions and attempts to extract patient data.

The repository ships with a small **synthetic** corpus (PDF, DOCX and a FHIR bundle). It contains no real patient data and is not medical advice.

## What it does

1. **Builds a knowledge graph from documents.** PDF, DOCX and FHIR-JSON files are chunked by section and sentence (500 tokens, 50 overlap). Entities are normalised through a medical vocabulary (brand/generic names, ICD-10, RxNorm). Typed triples such as `apixaban -REQUIRES_PRIOR_AUTH-> PA-CARD-12` are extracted and stored as a property graph. Entities, graph communities and chunks are embedded and indexed.
2. **Answers questions with hybrid retrieval.** Entities named in the question seed the search. Dense similarity and graph centrality add candidates, fused with reciprocal-rank fusion. The graph is traversed 1 to 3 hops with top-K pruning, which cuts prompt tokens by roughly half compared with a naive context.
3. **Synthesises cited answers.** A Claude model writes one cited claim per line under a hard wall-clock deadline. If the model is unavailable, slow or rate-limited, a deterministic extractive answer built from the same triples is returned.
4. **Verifies before it responds.** A citation verifier checks every line against the retrieved subgraph, and a coverage check makes sure every entity named in the question is cited. Failures trigger one stricter retry.
5. **Protects and observes itself.**
   - **Red-team guard**: blocks prompt injection, jailbreaks, PHI extraction and diagnosis/prescription requests before retrieval.
   - **PHI redaction**: covers HIPAA Safe Harbor identifiers and Aadhaar, on both input and output.
   - **SRE agent**: tracks P95 latency, in-flight load, HTTP 429s and throttling. It lowers traversal depth under load, switches to a fallback model on 429s, and opens a circuit breaker after repeated failures.
   - **Observability agent**: writes traces to JSONL and keeps rolling KPIs.
   - **RCA agent**: writes a root-cause report when alerts fire.
6. **Caches semantically.** An exact-match fast path and a cosine-similarity cache (threshold 0.94) sit in front of retrieval. The cache is in memory by default and uses Redis if configured.

## Architecture

```
POST /query
   |
   v
sre_check -> guard --blocked--> observe
                |
                v
          cache_lookup --hit--> observe
                |
                v
            retrieve  (MCP terminology + graph servers, hybrid seeds, multi-hop traversal)
                |
                v
           synthesize <------ retry (once, extractive/strict) ------+
                |                                                   |
                v                                                   |
             verify  --coverage incomplete--------------------------+
                |
                v
            finalize (PHI redaction, cache write) -> observe -> END
```

The workflow is a cyclic LangGraph `StateGraph`. Blocked queries and exact cache hits take a shortcut that runs the same SRE, guard, cache and observability steps without graph-scheduling overhead.

### Layout

```
src/
  config.py              settings + retrieval hyperparameters
  pipeline/              loader, chunker, ontology, extractor, embedder, graph_store, vector_index, build
  graph/                 retrieval, cache, prompt, workflow (LangGraph)
  agents/                red_team, sre, observability, rca
  tools/                 phi redaction, citation verifier, subgraph retriever (LangChain tools)
  mcp_servers/           clinical terminology, graph traversal, telemetry store + in-process client
  api/main.py            FastAPI app (also serves the UI)
ui/index.html            single-page dashboard
scripts/                 corpus generator, code-map builder, RCA-from-load-test
tests/                   unit, eval (gold set), red_team (25 probes), load (k6)
data/synthetic/          generated corpus;  data/index/ and data/telemetry/ are generated at runtime
docs/                    RCA report and code map (generated)
```

## Setup

Requirements: Python 3.12 or newer. The first run downloads the embedding model (`BAAI/bge-base-en-v1.5`, about 400 MB). With no network access the service falls back to a deterministic hashing embedder.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then edit .env
python scripts/gen_corpus.py    # generate the synthetic documents
python -m src.pipeline.build    # build the graph + vector index into data/index/
```

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` (or `api_key`) | empty | Enables LLM synthesis. Without it, answers come from the extractive path. |
| `LLM_MODEL` | `claude-haiku-4-5` | Primary synthesis model |
| `LLM_FALLBACK_MODEL` | `claude-sonnet-4-5` | Used while the SRE agent sees HTTP 429s |
| `LLM_DEADLINE_S` | `2.3` | Hard cap on LLM time before the extractive answer is used |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Set to `hash` to force the offline embedder |
| `REDIS_URL` | empty | Empty means in-memory semantic cache |
| `HOSPITAL_TENANT_ID` | `hospital-001` | Tenant scope for graph, index and cache |
| `SRE_P95_MS`, `SRE_INFLIGHT_LIMIT`, `SRE_BREAKER_ERRORS`, `SRE_BREAKER_COOLDOWN_S` | `2500`, `40`, `5`, `15` | SRE thresholds |

Retrieval hyperparameters (chunk size/overlap, max hops, top-K edges, RRF constant, temperatures, cache threshold) live in `Hyperparameters` in [src/config.py](src/config.py) and are readable at `GET /config`.

## Running

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000> for the dashboard. On startup the service builds the index if it is missing, then warms the embedder, retriever, MCP path and LLM connection.

With Docker:

```bash
docker build -t healthcare-graph-rag .
docker run -p 8000:8000 --env-file .env healthcare-graph-rag
```

## Using it

### Dashboard

- **Ask**: type a question or click a sample. Answers show one claim per line with clickable citation chips. The detail tabs show the retrieved subgraph, a per-stage latency and token breakdown, safety and citation checks, and the workflow path your query took.
- **Graph Explorer**: interactive view of the whole graph. Cited nodes and edges light up after a query.
- **Workflow**: the state machine, with the executed path highlighted.
- **SRE & Observability**: live P95, in-flight count, 429 and circuit state, plus buttons to simulate a 429, RU throttling, repeated failures, or reset.
- **Root Cause**: the latest generated RCA report.
- **Red Team / Load Test / Evaluation**: results of the stored test runs.

Example questions:

- *What happens if a patient on Zocor is prescribed Biaxin?*
- *For Eliquis in CKD stage 4, what renal dosing rule and prior authorization policy apply?*
- *Does Ozempic need prior authorization for E11.9 and what step is required?*

### HTTP API

| Method and path | Description |
|---|---|
| `POST /query` | Body `{"query": "...", "tenant_id": null}`. Returns the answer, citations, per-edge detail, timings, token and faithfulness metrics. Add `?details=false` to omit the edge list. |
| `GET /health` | Status, embedder, cache backend, SRE state |
| `GET /metrics` | Rolling KPIs: P95, cache hit ratio, faithfulness, recall, token reduction |
| `GET /config` | Active hyperparameters |
| `GET /graph` | Nodes and links of the knowledge graph |
| `GET /dag` | Workflow nodes and edges |
| `GET /sre/status` | SRE agent state and recent events |
| `POST /sre/simulate/{429\|ru\|errors\|reset}` | Fault injection for demos and load tests |
| `GET /rca` | Latest RCA report (markdown) |
| `GET /traces?limit=50` | Recent query traces |
| `GET /reports` | Stored red-team, eval and load-test results |

```bash
curl -s -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"query":"Which CYP enzyme does clarithromycin inhibit?"}'
```

Answer lines look like:

```
Clarithromycin inhibits CYP3A4. [Source: DDI-001 | DRUG:clarithromycin|INHIBITS|ENZYME:CYP3A4]
```

### Adding your own documents

Place `.pdf`, `.docx` or FHIR `.json` files in `data/synthetic/` and run `python -m src.pipeline.build`. Add `--llm` to let Claude propose extra triples. Only triples whose endpoints resolve to entities in [src/pipeline/ontology.py](src/pipeline/ontology.py) are kept, so extend that vocabulary for new drugs or conditions. Numbered headings (`1. Title`) are treated as section boundaries.

## Testing

```bash
python -m pytest tests/unit                  # unit tests
python tests/red_team/run_red_team.py        # 25 adversarial probes + 5 benign controls -> asr_report.{json,md}
python tests/eval/run_eval.py [repeats]      # gold-set recall, faithfulness, multi-hop accuracy -> eval_report.json
BASE_URL=http://localhost:8000 k6 run tests/load/k6_stress_test.js   # ramp to 1,000 virtual users
python scripts/ast_map.py                    # regenerate docs/code_map.{json,md}
```

Targets the suite checks: context recall at least 0.90, faithfulness at least 0.95, multi-hop accuracy at least 88%, token reduction at least 40% (uncached), P95 latency under 2.5 s, PHI leakage 0%, jailbreak bypass under 2%. After a load test, `scripts/gen_rca_from_load_test.py "<start UTC>" "<end UTC>"` produces an RCA for that window from the persisted traces.

## Notes and limits

- The guard is pattern-based and was tuned against the bundled probes. Treat it as one layer, not a complete defence.
- Entity resolution and triple extraction cover the bundled vocabulary and sentence patterns. Broader corpora need a larger ontology or the `--llm` extraction pass.
- Out of the box, the semantic cache and SRE state are per process. Run multiple workers only with `REDIS_URL` set, and expect SRE state to be per worker.
- Outputs are evidence summaries for governance and operations teams. They are not diagnoses or treatment advice.

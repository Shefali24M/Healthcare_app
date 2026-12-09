"""Triple extraction: deterministic sentence rules, plus an optional Claude pass for extra coverage."""
from __future__ import annotations

import json
import re

from src.config import get_settings
from src.pipeline.chunker import SENT_RE
from src.pipeline.ontology import ENTITIES, find_entities, resolve

RELATION_WEIGHT = {
    "CONTRAINDICATED_WITH": 1.0, "CAUSES_RISK": 0.95, "CONTRAINDICATED_UNDER": 0.95, "INHIBITS": 0.9,
    "METABOLIZED_BY": 0.9, "REQUIRES_DOSE_ADJUSTMENT": 0.9, "REQUIRES_PRIOR_AUTH": 0.9, "INDUCES": 0.8,
    "APPLIES_TO": 0.8, "TRIGGERS_RULE": 0.85, "REQUIRES_STEP_THERAPY": 0.85, "INDICATED_FOR": 0.7,
    "GOVERNED_BY": 0.6, "INTERACTS_WITH": 0.5,
}


def _triple(head: str, rel: str, tail: str, chunk_id: str, **extra) -> dict:
    return {"head": head, "relation": rel, "tail": tail, "provenance": chunk_id,
            "weight": RELATION_WEIGHT.get(rel, 0.5), **extra}


def extract_sentence(sentence: str, chunk_id: str) -> list[dict]:
    found = find_entities(sentence)
    by_type = lambda t: [e for e in found if ENTITIES[e]["type"] == t]  # noqa: E731
    drugs, enzymes, conds = by_type("Drug"), by_type("Enzyme"), by_type("Condition")
    outcomes, rules = by_type("Outcome"), by_type("Policy")
    low = sentence.lower()
    out: list[dict] = []

    if drugs and enzymes:
        if " inhibits " in low:
            out.append(_triple(drugs[0], "INHIBITS", enzymes[0], chunk_id))
        if " induces " in low:
            out.append(_triple(drugs[0], "INDUCES", enzymes[0], chunk_id))
        if "metabolized by" in low:
            out.append(_triple(drugs[0], "METABOLIZED_BY", enzymes[0], chunk_id))

    if low.startswith("co-administration") and len(drugs) >= 2:
        a, b = drugs[:2]
        rel = "CONTRAINDICATED_WITH" if "contraindicated" in low else "INTERACTS_WITH"
        out += [_triple(a, rel, b, chunk_id), _triple(b, rel, a, chunk_id)]
        for o in outcomes:
            out += [_triple(a, "CAUSES_RISK", o, chunk_id, via=b), _triple(b, "CAUSES_RISK", o, chunk_id, via=a)]
    elif "warning" in low and drugs and outcomes:
        out.append(_triple(drugs[0], "CAUSES_RISK", outcomes[0], chunk_id))

    if drugs and rules:
        if "requires dose adjustment" in low:
            out.append(_triple(drugs[0], "REQUIRES_DOSE_ADJUSTMENT", rules[-1], chunk_id))
            out += [_triple(c, "TRIGGERS_RULE", rules[-1], chunk_id) for c in conds]
        if "contraindicated when" in low:
            out.append(_triple(drugs[0], "CONTRAINDICATED_UNDER", rules[-1], chunk_id))
        if "requires prior authorization" in low:
            out.append(_triple(drugs[0], "REQUIRES_PRIOR_AUTH", rules[0], chunk_id))
        if "step therapy with" in low:
            out.append(_triple(rules[0], "REQUIRES_STEP_THERAPY", drugs[0], chunk_id))
    if rules and conds and "applies to diagnosis" in low:
        out.append(_triple(rules[0], "APPLIES_TO", conds[0], chunk_id))
    if drugs and conds and "is indicated for" in low:
        out.append(_triple(drugs[0], "INDICATED_FOR", conds[0], chunk_id))
    if conds and rules and not drugs and (" triggers " in low or "requires renal" in low):
        out.append(_triple(conds[0], "TRIGGERS_RULE", rules[-1], chunk_id))
    return out


def extract_rule_based(chunks: list[dict]) -> list[dict]:
    triples: list[dict] = []
    for chunk in chunks:
        body = re.sub(r"^\[[^\]]*\]\s*", "", chunk["text"])
        for sentence in SENT_RE.split(body):
            triples += extract_sentence(sentence.strip(), chunk["chunk_id"])
    return triples


def extract_with_llm(chunks: list[dict]) -> list[dict]:
    """Optional Claude extraction; only triples whose endpoints resolve to known entities are kept."""
    st = get_settings()
    if not st.api_key:
        return []
    from langchain_anthropic import ChatAnthropic
    llm = ChatAnthropic(model=st.llm_model, temperature=st.hp.extraction_temperature,
                        api_key=st.api_key, max_tokens=1500)
    allowed = sorted(RELATION_WEIGHT)
    found: list[dict] = []
    for chunk in chunks:
        prompt = ("Extract clinical triples as a JSON list of {head, relation, tail}. Use ONLY entities in the text. "
                  f"relation must be one of {allowed}. Return JSON only.\n\n{chunk['text']}")
        try:
            raw = llm.invoke(prompt).content
            raw = raw if isinstance(raw, str) else "".join(b.get("text", "") for b in raw)
            for t in json.loads(raw[raw.index("["): raw.rindex("]") + 1]):
                head, tail = resolve(t["head"]), resolve(t["tail"])
                if head and tail and t["relation"] in RELATION_WEIGHT:
                    found.append(_triple(head, t["relation"], tail, chunk["chunk_id"], source="llm"))
        except Exception:
            continue
    return found


def dedupe(triples: list[dict]) -> list[dict]:
    """Merge identical (head, relation, tail) triples, accumulating provenance and a small weight bonus."""
    merged: dict[tuple, dict] = {}
    for t in triples:
        key = (t["head"], t["relation"], t["tail"])
        if key in merged:
            merged[key]["provenance_all"].append(t["provenance"])
            merged[key]["weight"] = min(1.0, merged[key]["weight"] + 0.02)
        else:
            merged[key] = {**t, "provenance_all": [t["provenance"]]}
    return list(merged.values())

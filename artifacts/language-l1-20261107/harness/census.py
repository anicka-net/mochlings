"""Dataset census: does the training set contain distinct, varied supervision?

Pure JSON arithmetic — no torch, no model, no world. Importable from tests.

Why this exists: the first L1 training run used 160 rows that collapsed to **20**
distinct `(observation, question, target)` triples (6 distinct observations across
8 nominal seeds). A loss of 0.04 on that set measured memorisation of twenty
strings, not a perception-to-words mapping, and the evaluation then reported rates
over 8 identical copies of each answer. Counting rows hides this; counting distinct
supervised triples shows it.

Definitions used here:

- **effective size** — distinct `(observation_sha256, question, target)` triples;
- **input diversity** — distinct `(observation_sha256, question)` pairs;
- **answer diversity** — distinct `target` strings;
- **block variance** — per supervision family, how many distinct targets and
  distinct observations it contains.

`check()` returns a verdict with named reasons. A dataset passes only when every
declared family has the variance its supervision claims to teach, every follow-up row
carries the preceding turn that makes the answer a follow-up at all, and **no input
ever supervises two incompatible facts**.

The last rule is the one that caught the v2 builder's first defect: it collected
several real attempts, then reused the session's *final* observation for all of them,
so one identical input supervised `I tried to approach it.`, `I tried to eat it.` and
`I tried to wait.` as three different facts. A model trained on that cannot be
correct — it is being taught to answer one input three ways.

Rows declare a `fact` (a canonical, machine-comparable statement such as
`attempt:eat` or `referent_distance:near`). Two rows with the same
`(observation, question, preceding exchange)` **must** carry the same `fact`;
different *phrasings* of one fact are permitted and desirable, different *facts* are
a contradiction. Rows that predate the `fact` field fall back to their target string,
so historical datasets are still checked exactly as before.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

# Conditions are grouped into supervision families. Body blocks are judged as one
# family: `rested` alone only ever contains the negative polarity, so demanding two
# targets per single condition would be a rule that cannot be satisfied by a
# correct dataset either.
FAMILY_OF = {
    "scene": "scene",
    "attempt": "attempt",
    "outcome": "outcome",
    "social": "social",
    "follow_up": "follow_up",
    "content": "body",
    "hungry": "body",
    "rested": "body",
    "tired": "body",
}

# Declared minimum variance per supervision family.
RULES: Dict[str, Dict[str, int]] = {
    "scene": {"min_targets": 3, "min_observations": 3},
    "attempt": {"min_targets": 2, "min_observations": 2},
    "outcome": {"min_targets": 2, "min_observations": 2},
    # Both polarities of both pairs must be present, over varied observations.
    # Targets are counted as strings, so `No.` serving two conditions is one target;
    # polarity coverage is enforced separately by REQUIRED_CONDITIONS below.
    "body": {"min_targets": 2, "min_observations": 4},
    "social": {"min_targets": 2, "min_observations": 2},
    "follow_up": {"min_targets": 2, "min_observations": 3},
}

# Conditions that must all be present for a family to teach what it claims to teach.
REQUIRED_CONDITIONS: Dict[str, List[str]] = {
    "body": ["content", "hungry", "rested", "tired"],
}

MIN_EFFECTIVE_ROWS = 60          # distinct supervised triples, not row count
MIN_OBSERVATIONS = 8             # distinct encoded observations
MAX_DUPLICATE_FRACTION = 0.25    # share of rows that repeat an existing triple


def dataset_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Content digest of the dataset itself (canonical JSON, order-independent).

    The artefact file and the training report must carry the same digest: the v2 draft
    wrote a 154-row dataset file and then trained on a fresh 156-row build, so neither
    artefact could be checked against the other.
    """
    import hashlib
    import json
    return hashlib.sha256(json.dumps(list(rows), sort_keys=True, default=str).encode()).hexdigest()


def census(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Count what the dataset actually contains, not how many rows it has."""
    triples = {(r["observation_sha256"], r["question"], r["target"]) for r in rows}
    pairs = {(r["observation_sha256"], r["question"]) for r in rows}
    observations = {r["observation_sha256"] for r in rows}
    answers = {r["target"] for r in rows}
    seeds = {r.get("seed") for r in rows}

    per_family: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        condition = str(r.get("condition", "")).split(":")[0]
        family = FAMILY_OF.get(condition, condition)
        block = per_family.setdefault(family, {"rows": 0, "targets": set(), "observations": set(),
                                               "conditions": set()})
        block["rows"] += 1
        block["targets"].add(r["target"])
        block["observations"].add(r["observation_sha256"])
        block["conditions"].add(r.get("condition"))

    blocks = {k: {"rows": b["rows"], "distinct_targets": len(b["targets"]),
                  "distinct_observations": len(b["observations"]),
                  "conditions": sorted(str(c) for c in b["conditions"])}
              for k, b in sorted(per_family.items())}

    n = len(rows)
    duplicated = n - len(triples)
    return {
        "rows": n,
        "distinct_seeds": len(seeds),
        "distinct_observations": len(observations),
        "distinct_input_pairs": len(pairs),
        "effective_size": len(triples),
        "distinct_answers": len(answers),
        "duplicate_rows": duplicated,
        "duplicate_fraction": round(duplicated / n, 4) if n else None,
        "blocks": blocks,
    }


def context_key(row: Mapping[str, Any]) -> str:
    """Canonical form of the dialogue context a row is conditioned on."""
    preceding = row.get("preceded_by") or {}
    if isinstance(preceding, Mapping):
        return f"{preceding.get('question') or ''}\u241f{preceding.get('answer') or ''}"
    if isinstance(preceding, (list, tuple)):
        # Chained dialogues carry their whole preceding exchange history.
        return "\u241e".join(
            f"{p.get('question') or ''}\u241f{p.get('answer') or ''}"
            for p in preceding if isinstance(p, Mapping))
    return "\u241f"


def fact_of(row: Mapping[str, Any]) -> str:
    """The row's declared fact; legacy rows without one fall back to their target."""
    fact = row.get("fact")
    return str(fact) if fact else f"target:{row['target']}"


def contradictions(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Groups where one identical input supervises more than one fact."""
    groups: Dict[tuple, Dict[str, set]] = {}
    for r in rows:
        key = (r["observation_sha256"], r["question"], context_key(r))
        groups.setdefault(key, {}).setdefault(fact_of(r), set()).add(r["target"])
    out: List[Dict[str, Any]] = []
    for (obs, question, context), facts in groups.items():
        if len(facts) > 1:
            out.append({
                "observation_sha256": obs,
                "question": question,
                "preceded_by": context,
                "facts": sorted(facts),
                "targets_by_fact": {f: sorted(t) for f, t in sorted(facts.items())},
                "rows": sum(len(v) for v in facts.values()),
            })
    out.sort(key=lambda d: (-d["rows"], d["question"]))
    return out


def paraphrases(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Groups where one input supervises one fact in several wordings (permitted)."""
    groups: Dict[tuple, Dict[str, set]] = {}
    for r in rows:
        key = (r["observation_sha256"], r["question"], context_key(r))
        groups.setdefault(key, {}).setdefault(fact_of(r), set()).add(r["target"])
    return [{"observation_sha256": obs, "question": q, "preceded_by": c,
             "fact": f, "targets": sorted(t)}
            for (obs, q, c), facts in groups.items() for f, t in facts.items() if len(t) > 1]


def _follow_up_structure(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """A `Why?` row is only a follow-up if it carries the turn it follows."""
    problems: List[str] = []
    for r in rows:
        if FAMILY_OF.get(str(r.get("condition", "")).split(":")[0]) != "follow_up":
            continue
        preceding = r.get("preceded_by")
        if not isinstance(preceding, Mapping):
            problems.append(f"follow-up row {r.get('seed')} has no `preceded_by` turn")
            continue
        if not str(preceding.get("question") or "").strip():
            problems.append(f"follow-up row {r.get('seed')} has an empty preceding question")
        if not str(preceding.get("answer") or "").strip():
            problems.append(f"follow-up row {r.get('seed')} has an empty preceding answer")
    return problems


def _history_counterfactual_structure(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Each follow-up must be one half of a paired contextual counterfactual.

    Same observation (therefore same body, same scene), same current question, but a
    different preceding exchange and — as a consequence — a different correct answer.
    One half alone is not evidence that anything was learned about context: it could be
    answered from the body, the scene or the question alone.
    """
    problems: List[str] = []
    pairs: Dict[tuple, List[Mapping[str, Any]]] = {}
    for r in rows:
        if FAMILY_OF.get(str(r.get("condition", "")).split(":")[0]) != "follow_up":
            continue
        pairs.setdefault((r["observation_sha256"], r["question"]), []).append(r)
    for (obs, question), group in sorted(pairs.items()):
        if len(group) < 2:
            problems.append(f"follow-up {question!r} on observation {obs} has no sibling with "
                            f"the same input and a different preceding exchange "
                            f"(it is not a counterfactual pair)")
            continue
        contexts = {context_key(r) for r in group}
        facts = {fact_of(r) for r in group}
        targets = {r["target"] for r in group}
        if len(contexts) < 2:
            problems.append(f"follow-up pair {question!r} @ {obs}: preceding exchanges are identical")
        if len(facts) < 2:
            problems.append(f"follow-up pair {question!r} @ {obs}: only one fact "
                            f"({sorted(facts)}) across different contexts")
        if len(targets) < 2:
            problems.append(f"follow-up pair {question!r} @ {obs}: answers identical "
                            f"({sorted(targets)}) despite different history")
    return problems


def check(rows: Sequence[Mapping[str, Any]], require_fact: bool = False) -> Dict[str, Any]:
    """Apply the declared variance rules. Returns pass/fail with named reasons."""
    c = census(rows)
    reasons: List[str] = []

    if c["effective_size"] < MIN_EFFECTIVE_ROWS:
        reasons.append(f"effective size {c['effective_size']} < {MIN_EFFECTIVE_ROWS} "
                       f"distinct (observation, question, target) triples")
    if c["distinct_observations"] < MIN_OBSERVATIONS:
        reasons.append(f"{c['distinct_observations']} distinct observations < {MIN_OBSERVATIONS}")
    if c["duplicate_fraction"] is not None and c["duplicate_fraction"] > MAX_DUPLICATE_FRACTION:
        reasons.append(f"duplicate fraction {c['duplicate_fraction']} > {MAX_DUPLICATE_FRACTION}")

    for family, rule in RULES.items():
        block = c["blocks"].get(family)
        if block is None:
            reasons.append(f"family {family} absent from the dataset")
            continue
        if block["distinct_targets"] < rule["min_targets"]:
            reasons.append(f"family {family}: {block['distinct_targets']} distinct targets "
                           f"< {rule['min_targets']} (supervision is constant)")
        if block["distinct_observations"] < rule["min_observations"]:
            reasons.append(f"family {family}: {block['distinct_observations']} distinct observations "
                           f"< {rule['min_observations']} (inputs do not vary)")

    for family, required in REQUIRED_CONDITIONS.items():
        block = c["blocks"].get(family)
        present = set(str(x) for x in (block or {}).get("conditions", []))
        missing = [cond for cond in required if cond not in present]
        if missing:
            reasons.append(f"family {family}: missing conditions {missing} "
                           f"(polarity coverage incomplete)")

    reasons.extend(_follow_up_structure(rows))
    reasons.extend(_history_counterfactual_structure(rows))

    found = contradictions(rows)
    for group in found:
        reasons.append(
            f"contradiction: input {group['observation_sha256']} / {group['question']!r} "
            f"(context {group['preceded_by'][:40]!r}) supervises {len(group['facts'])} "
            f"different facts {group['facts']} across {group['rows']} rows")

    missing_fact = 0
    if require_fact:
        missing_fact = sum(1 for r in rows if not r.get("fact"))
        if missing_fact:
            reasons.append(f"{missing_fact} rows declare no `fact`, so contradictions in them "
                           f"can only be detected by target string")

    return {"pass": not reasons, "reasons": reasons, "census": c,
            "contradictions": found, "paraphrases": paraphrases(rows),
            "missing_fact": missing_fact}


def assert_varied(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise before training if the dataset would train constants."""
    verdict = check(rows)
    if not verdict["pass"]:
        raise ValueError("dataset failed variance census:\n  - " + "\n  - ".join(verdict["reasons"]))

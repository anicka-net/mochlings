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
declared family has the variance its supervision claims to teach, and when every
follow-up row carries the preceding turn that makes the answer a follow-up at all.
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
    "follow_up": {"min_targets": 2, "min_observations": 2},
}

# Conditions that must all be present for a family to teach what it claims to teach.
REQUIRED_CONDITIONS: Dict[str, List[str]] = {
    "body": ["content", "hungry", "rested", "tired"],
}

MIN_EFFECTIVE_ROWS = 60          # distinct supervised triples, not row count
MIN_OBSERVATIONS = 8             # distinct encoded observations
MAX_DUPLICATE_FRACTION = 0.25    # share of rows that repeat an existing triple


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


def check(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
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
    # A missing family is a failure, but only report the structural reasons once.
    return {"pass": not reasons, "reasons": reasons, "census": c}


def assert_varied(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise before training if the dataset would train constants."""
    verdict = check(rows)
    if not verdict["pass"]:
        raise ValueError("dataset failed variance census:\n  - " + "\n  - ".join(verdict["reasons"]))

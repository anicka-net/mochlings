"""Support analysis for the feasibility pilot — reads saved artefacts, no simulation.

Produces `support-analysis.json`, which the report cites:

1. `delivered_entity_cells` on both the frozen-protocol trials and the post-hoc
   diagnostic trials: how often a proposal keeps a *reach-requiring* verb on the
   entity the harness actually moved, on each side of the reach boundary;
2. the same question answered from PR #21's **stored confirmatory streams** (no new
   simulation), which is the largest evidence base available for what the frozen policy
   proposes at a given target distance.

Run:
    python support_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CETANA_TRAJECTORIES = HERE.parent.parent / "cetana-20261026" / "trajectories"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import feas_analysis  # noqa: E402
import common  # noqa: E402

CONFIRMATORY_SEEDS = (50, 52, 53, 54, 55, 56, 57, 58, 59, 60)
DISTANCE_BANDS = ((0.0, 0.4), (0.4, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 1.4),
                  (1.4, 3.0), (3.0, 9.0))


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def confirmatory_verb_by_distance() -> dict[str, Any]:
    """PR #21's stored streams: proposal verb rates as a function of target distance.

    This is a re-analysis of artefacts already committed for PR #21 — no simulation is
    run here — and it is the pilot's third line of evidence for the same question the
    diagnostic asks with interventions: at which distances does the frozen policy still
    propose a verb that requires reach?
    """
    rows: list[tuple[float, str, str]] = []
    for seed in CONFIRMATORY_SEEDS:
        payload = _load(CETANA_TRAJECTORIES / f"seed-{seed}.json")
        for _actor, stream in payload["streams"].items():
            for record in stream:
                target = record.get("pt") or ""
                # Both food families, including their replenished instances:
                # `_spawn_replenished_entity()` creates `red_berry_<n>` and
                # `green_herb_<n>`, and both are food. Matching only the bare
                # `green_herb` id dropped 26 herb decisions across seeds 53, 54, 57, 59.
                if target.startswith("red_berry") or target.startswith("green_herb"):
                    if record.get("pt_dist") is not None:
                        rows.append((float(record["pt_dist"]), record["pv"], record["st"]))
    table = {}
    for low, high in DISTANCE_BANDS:
        subset = [row for row in rows if low <= row[0] < high]
        if not subset:
            continue
        reach = sum(1 for row in subset if row[1] in feas_analysis.REACH_REQUIRING_VERBS)
        table[f"{low}-{high}"] = {
            "decisions": len(subset),
            "reach_requiring": reach,
            "reach_requiring_rate": reach / len(subset),
            "eat": sum(1 for row in subset if row[1] == "eat"),
            "push": sum(1 for row in subset if row[1] == "push"),
        }
    eat_distances = [row[0] for row in rows if row[1] == "eat"]
    push_distances = [row[0] for row in rows if row[1] == "push"]
    return {
        "source": "artifacts/cetana-20261026/trajectories (PR #21 confirmatory streams)",
        "seeds": list(CONFIRMATORY_SEEDS),
        "decisions_on_food_targets": len(rows),
        "table": table,
        "max_eat_distance": max(eat_distances) if eat_distances else None,
        "max_push_distance": max(push_distances) if push_distances else None,
        "note": ("the natural distribution is confounded by the creature's own movement: "
                 "it eats when it has already walked close, so this table describes where "
                 "the policy acts, not what it would do if teleported"),
    }


def _trial_payloads(directory: str) -> list[dict[str, Any]]:
    return [_load(path) for path in sorted((ARTIFACT_DIR / directory).glob("seed-*.json"))]


def main() -> None:
    frozen_trials = [trial for payload in _trial_payloads("trials")
                     for trial in payload["trials"]]
    diagnostic_trials = [trial for payload in _trial_payloads("diagnostic")
                         for trial in payload["trials"]]
    report = {
        "frozen_protocol_trials": feas_analysis.delivered_entity_cells(frozen_trials),
        "diagnostic_trials": feas_analysis.delivered_entity_cells(diagnostic_trials),
        "confirmatory_streams": confirmatory_verb_by_distance(),
        "reach_thresholds": {"food(radius 0.4)": 1.4, "toy(radius 0.5)": 1.5,
                             "obstacle(radius 0.8)": 1.8},
        "available_entity_radii": {"food": 0.4, "toy": 0.5, "obstacle": 0.8},
    }
    common.write_json(ARTIFACT_DIR / "support-analysis.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

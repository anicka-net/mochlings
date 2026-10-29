"""Activity audit analysis — what fraction of a Mochling's life is actual action?

Reads the collected traces (see ../PLAN.md for the declared configuration and metrics) and reports,
per actor and per seed: proposed/executed/gated decision shares, movement, world interactions, body
trajectories, exhaustion episodes with recovery outcomes, post-recovery activity, and stall patterns.

Usage:
    python analyze_activity.py [traces_dir]
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

HERE = Path(__file__).resolve().parent
ARTIFACT = HERE.parent
sys.path.insert(0, str(HERE))

import funnel  # noqa: E402

CONTACT = 0.25
MOVE_EPS = 0.01
SUCCESS = "success"  # the runtime writes lowercase status names
ALREADY = "already_at_target"


def load(directory: Path) -> List[Dict[str, Any]]:
    # traces are committed packed (.json.gz); a fresh local run still writes plain .json
    paths = sorted(directory.glob("seed-*.json.gz")) or sorted(directory.glob("seed-*.json"))
    return [json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_text())
            for p in paths]


def _dist(a: Dict[str, float], b: Dict[str, float]) -> float:
    return ((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5


def _rate(n: int, d: int) -> Optional[float]:
    return None if d == 0 else round(n / d, 4)


def trajectory(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    values = [float(r[key]) for r in rows]
    return {"min": round(min(values), 4), "mean": round(sum(values) / len(values), 4),
            "max": round(max(values), 4), "final": round(values[-1], 4)}


def movement(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Positions are recorded at the boundary *before* the interval a motor drives.

    The runtime integrates physics first and decides at the boundary, so the decision recorded in
    row N sets the motor that moves the body between row N and row N+1. Per-decision movement is
    therefore attributed to the row whose action started it (`shifted`), while `total` distance is
    the plain sum of consecutive position differences either way.
    """
    distances = [_dist(rows[i - 1], rows[i]) for i in range(1, len(rows))]
    # movement caused by row i's action is the distance to the next row
    shifted = [None] + [_dist(rows[i], rows[i + 1]) for i in range(len(rows) - 1)]
    moving_ticks = sum(1 for r in rows if r.get("motor") in ("walking", "retreating"))
    moved_ticks = sum(1 for d in shifted[1:] if d is not None and d > MOVE_EPS)
    total = round(sum(distances), 3)
    net = round(_dist(rows[0], rows[-1]), 3)
    by_verb: Dict[str, Dict[str, float]] = defaultdict(lambda: {"ticks": 0, "moved": 0, "distance": 0.0})
    for row, step in zip(rows, shifted[1:] + [0.0]):
        verb = str(row.get("ev"))
        entry = by_verb[verb]
        entry["ticks"] += 1
        entry["distance"] += step
        if step > MOVE_EPS:
            entry["moved"] += 1
    per_verb = {verb: {"ticks": v["ticks"], "moved": v["moved"],
                       "moved_share": _rate(v["moved"], v["ticks"]),
                       "distance": round(v["distance"], 2)} for verb, v in by_verb.items()}
    return {"moving_ticks": moving_ticks, "moved_ticks": moved_ticks, "motor_ticks": moving_ticks,
            "distance": total, "net_displacement": net,
            "path_efficiency": None if total == 0 else round(net / total, 3),
            "moving_share": _rate(moved_ticks, len(rows) - 1),
            "motor_share": _rate(moving_ticks, len(rows)),
            "per_verb": per_verb}


def stall_patterns(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A stall is a decision that produced no displacement and changed nothing."""
    stalls = 0
    longest = 0
    run = 0
    already_at_target = 0
    repeats = 0
    previous_target = None
    for i, row in enumerate(rows):
        following = rows[i + 1] if i + 1 < len(rows) else None
        # movement this action caused: the body moves during the interval after the boundary
        moved = following is not None and _dist(row, following) > MOVE_EPS
        progressed = (abs(float(row.get("nutrition") or 0.0)) > 0.0
                      or (row.get("ev") in ("push", "look")
                          and str(row.get("st") or "").lower() == SUCCESS))
        if not moved and not progressed:
            stalls += 1
            run += 1
            longest = max(longest, run)
        else:
            run = 0
        if str(row.get("st") or "").lower() == ALREADY:
            already_at_target += 1
        if row.get("pt") is not None and row.get("pt") == previous_target \
                and not moved and row.get("pv") == "approach":
            repeats += 1
        previous_target = row.get("pt")
    return {"stall_ticks": stalls, "stall_share": _rate(stalls, len(rows)),
            "longest_stall_run": longest,
            "already_at_target": already_at_target,
            "same_target_no_move": repeats}


def peer_targets(rows: List[Dict[str, Any]]) -> int:
    return sum(1 for r in rows if str(r.get("pt") or "").startswith("mochi-"))


def ignored_meal_opportunities(rows: List[Dict[str, Any]]) -> int:
    """Decisions where edible food was at contact, the body was free to act, and no eat ran."""
    count = 0
    for row in rows:
        if row.get("gate"):
            continue
        if not row.get("contact_is_food"):
            continue
        if row.get("pv") != "eat":
            count += 1
    return count


def episodes(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    found = funnel.exhaustion_episodes(rows)
    exhausted = [e for e in found if e["gate"] == "exhaustion"]
    rest = [e for e in found if e["gate"] == "fatigue_rest"]
    durations = [e["ticks"] for e in exhausted]
    reached = [bool(float(e.get("energy_end") or 0.0) >= 0.25) for e in exhausted]
    # Activity between episodes: controller-sourced, non-gated ticks after an episode ends.
    active_after = 0
    windows = 0
    for index, episode in enumerate(exhausted):
        end = episode["end_tick"]
        later = [r for r in rows if r.get("t") > end and not r.get("gate")]
        start_next = exhausted[index + 1]["start_tick"] if index + 1 < len(exhausted) else None
        if start_next is not None:
            later = [r for r in later if r.get("t") < start_next]
        if not later:
            continue
        windows += 1
        active_after += sum(1 for r in later if r.get("ev") != "wait")
    return {
        "exhaustion_episodes": len(exhausted),
        "exhaustion_ticks": sum(durations),
        "durations": durations,
        "reached_exit_energy": reached,
        "open_at_end": bool(rows[-1].get("gate") == "exhaustion"),
        "first_exhaustion_tick": exhausted[0]["start_tick"] if exhausted else None,
        "rest_episodes": len(rest),
        "rest_ticks": sum(e["ticks"] for e in rest),
        "rest_durations": [e["ticks"] for e in rest],
        "controller_ticks_between_exhaustions": active_after,
        "windows_between_exhaustions": windows,
    }


def actor_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = sorted(rows, key=lambda r: r["t"])
    total = len(rows)
    proposed = Counter(r.get("pv") for r in rows)
    executed = Counter(r.get("ev") for r in rows)
    statuses = Counter(r.get("st") for r in rows)
    gates = Counter(r.get("gate") or "none" for r in rows)
    sources = Counter(r.get("src") for r in rows)
    free = [r for r in rows if not r.get("gate")]
    controller_success = [r for r in free if str(r.get("st") or "").lower() == SUCCESS]
    rejected = [r for r in free if str(r.get("st") or "").lower() != SUCCESS]
    meals = [r for r in rows if float(r.get("nutrition") or 0.0) > 0.0]
    rejected_eat = [r for r in free if r.get("pv") == "eat"
                    and str(r.get("st") or "").lower() != SUCCESS]
    interactions = {
        "eat_success": sum(1 for r in controller_success if r.get("ev") == "eat"),
        "push_success": sum(1 for r in controller_success if r.get("ev") == "push"),
        "look_success": sum(1 for r in controller_success if r.get("ev") == "look"),
        "approach_success": sum(1 for r in controller_success if r.get("ev") == "approach"),
        "retreat_success": sum(1 for r in controller_success if r.get("ev") == "retreat"),
    }
    return {
        "actor": rows[0]["a"],
        "decisions": total,
        "proposed_shares": {k: _rate(v, total) for k, v in proposed.most_common()},
        "executed_shares": {k: _rate(v, total) for k, v in executed.most_common()},
        "gate_shares": {k: _rate(v, total) for k, v in gates.most_common()},
        "status_counts": dict(statuses),
        "controller_free_share": _rate(len(free), total),
        "controller_success_share": _rate(len(controller_success), total),
        "controller_rejected_share": _rate(len(rejected), total),
        "source_counts": dict(sources),
        "interactions": interactions,
        "meals": len(meals),
        "meals_per_1000": round(len(meals) / total * 1000, 2),
        "rejected_eat_proposals": len(rejected_eat),
        "eat_proposal_share": _rate(proposed.get("eat", 0), total),
        "movement": movement(rows),
        "stalls": stall_patterns(rows),
        "peer_target_proposals": peer_targets(rows),
        "ignored_meal_opportunities": ignored_meal_opportunities(rows),
        "energy": trajectory(rows, "energy"),
        "fatigue": trajectory(rows, "fatigue"),
        "hunger": trajectory(rows, "hunger"),
        "memory_end": rows[-1].get("mem_count"),
        "episodes": episodes(rows),
    }


def summarise(payload: Dict[str, Any]) -> Dict[str, Any]:
    by_actor: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for actor_id, rows in payload["streams"].items():
        by_actor[actor_id].extend(rows)
    return {
        "seed": payload["seed"],
        "decisions": payload["decisions"],
        "birth_tick": payload["birth_tick"],
        "child_ids": payload["child_ids"],
        "founder_ids": payload["founder_ids"],
        "actors": {actor_id: actor_summary(rows) for actor_id, rows in sorted(by_actor.items())},
    }


def pooled(seed_summaries: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-role medians across seeds (never summed into fake replicates)."""
    roles: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for summary in seed_summaries:
        for actor_id, actor in summary["actors"].items():
            role = "child" if actor_id in summary["child_ids"] else "founder"
            values = roles[role]
            values["controller_success_share"].append(actor["controller_success_share"] or 0.0)
            values["gate_exhaustion"].append(actor["gate_shares"].get("exhaustion", 0.0) or 0.0)
            values["gate_rest"].append(actor["gate_shares"].get("fatigue_rest", 0.0) or 0.0)
            values["gate_none"].append(actor["gate_shares"].get("none", 0.0) or 0.0)
            values["moving_share"].append(actor["movement"]["moving_share"] or 0.0)
            values["distance"].append(actor["movement"]["distance"])
            values["meals"].append(actor["meals"])
            values["stall_share"].append(actor["stalls"]["stall_share"] or 0.0)
            values["exhaustion_episodes"].append(actor["episodes"]["exhaustion_episodes"])
            values["exhaustion_ticks"].append(actor["episodes"]["exhaustion_ticks"])
            values["rest_ticks"].append(actor["episodes"]["rest_ticks"])
            values["approach_proposal"].append(actor["proposed_shares"].get("approach", 0.0) or 0.0)
            values["already_at_target"].append(actor["stalls"]["already_at_target"])
            values["ignored_meal_opportunities"].append(actor["ignored_meal_opportunities"])
    out = {}
    for role, values in roles.items():
        out[role] = {}
        for key, items in values.items():
            ordered = sorted(items)
            middle = len(ordered) // 2
            median = ordered[middle] if len(ordered) % 2 else \
                (ordered[middle - 1] + ordered[middle]) / 2
            out[role][key] = {"median": round(median, 4), "values": [round(v, 4) for v in items],
                              "n": len(items)}
    return out


def main() -> None:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ARTIFACT / "traces"
    payloads = load(directory)
    if not payloads:
        raise SystemExit(f"no traces under {directory}")
    summaries = [summarise(p) for p in payloads]
    result = {"seeds": [s["seed"] for s in summaries],
              "per_seed": summaries,
              "pooled_by_role": pooled(summaries)}
    out = ARTIFACT / "activity.json"
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    for summary in summaries:
        print(f"seed {summary['seed']} (decisions {summary['decisions']}, "
              f"child at tick {summary['birth_tick']}):")
        for actor_id, actor in summary["actors"].items():
            print(f"  {actor_id:8} succ={actor['controller_success_share']} "
                  f"exh={actor['gate_shares'].get('exhaustion', 0)} "
                  f"rest={actor['gate_shares'].get('fatigue_rest', 0)} "
                  f"move={actor['movement']['moving_share']} "
                  f"dist={actor['movement']['distance']} meals={actor['meals']} "
                  f"stall={actor['stalls']['stall_share']} "
                  f"AAT={actor['stalls']['already_at_target']} "
                  f"ignored_meals={actor['ignored_meal_opportunities']} "
                  f"episodes={actor['episodes']['exhaustion_episodes']}"
                  f"/{actor['episodes']['exhaustion_ticks']}t")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

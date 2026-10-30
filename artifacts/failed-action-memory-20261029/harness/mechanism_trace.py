"""Trace one genuine rejected action from perception to memory to the next decision.

Read-only instrumentation: it drives the frozen runtime exactly as the activity audit did
(family preparation, then no caretaker command at all) and records what the runtime already
produces -- the audit rows, the engram the runtime wrote (`cognition.last_engram_write`) and
the engram contents it retrieved (`model_inputs.memories_retrieved`). Nothing is injected,
no reward is changed, no memory is fabricated.

Seeds 152 and 155 (the two audit seeds where founders starved against inedible targets), plus
151 as a reference seed that had no founder exhaustion. 600 decisions each: long enough to
contain repeated rejections and their retrieval, short enough to read.

Usage:
    python mechanism_trace.py            # all three seeds
    python mechanism_trace.py 152 300    # one seed, explicit length
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = Path("/tmp/wt-main")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ARTIFACT_DIR.parent / "activity-audit-20261029" / "harness"))

import collect  # noqa: E402  (same decision_row flattening the audit used, so numbers line up)

from mochi.terrarium.population_session import PopulationSession  # noqa: E402

SEEDS = (151, 152, 155)
DECISIONS = 600
OUT = ARTIFACT_DIR / "mechanism_trace.json"


def kind_of(target_id):
    if not target_id:
        return "unknown"
    if target_id.startswith("mochi"):
        return "peer"
    if "berry" in target_id or "herb" in target_id:
        return "food"
    return "other"


def retrieved_row(entry):
    content = entry.get("content") or {}
    outcome = content.get("outcome_delta") or {}
    features = content.get("perceptual_features") or []
    return {
        "id": entry.get("id"),
        "verb": content.get("action_verb"),
        "target": content.get("target_id"),
        "target_kind": kind_of(content.get("target_id")),
        "reward": round(float(outcome.get("reward") or 0.0), 3),
        "status": outcome.get("status"),
        "shape": features[0:4].index(1.0) if 1.0 in features[0:4] else None,
        "color": features[4:8].index(1.0) if 1.0 in features[4:8] else None,
    }


def run_seed(seed, decisions):
    session = PopulationSession(seed=seed, count=2, habitat_profile=collect.HABITAT_PROFILE,
                               family_demo=True)
    session.runtime.family.care_profile = collect.STUDY_PROFILE
    preparation = collect.prepare_family(session)
    by_id = {a.id: a for a in session.actors}

    rows = []
    for _ in range(decisions):
        # A write is detected by the bank actually growing during this step; the
        # runtime's own `last_engram_write` then describes that fresh insert. Ticks
        # alone are ambiguous (the audit stamps the post-increment world tick).
        # A write is detected by the bank's monotonic id counter advancing, not by
        # `len(bank)` growing: at capacity an insert evicts the weakest trace first, so
        # the bank size stays pinned while genuinely new memories are still made.
        before = {a.id: a.cognition.memory_bank._next_id for a in session.actors}
        session.step(force_step=True)
        for actor in session.actors:
            by_id.setdefault(actor.id, actor)
        for actor_id, audit in session.runtime.last_step_audits.items():
            row = collect.decision_row(audit)
            actor = by_id[actor_id]
            written = actor.cognition.last_engram_write
            if written and actor.cognition.memory_bank._next_id > before.get(actor_id, 0):
                row["engram_write"] = dict(written)
            row["retrieved"] = [retrieved_row(entry)
                                for entry in ((audit.get("model_inputs") or {})
                                              .get("memories_retrieved") or [])]
            rows.append(row)
    return {"seed": seed, "preparation_birth_tick": preparation["birth_tick"], "rows": rows}


def analyse(seed_payload):
    rows = seed_payload["rows"]
    out = {"seed": seed_payload["seed"], "decisions": len(rows), "rejected": {}, "writes": {},
           "example": None}

    # 1. Every rejection, by status and by the kind of target the *proposal* named.
    for row in rows:
        status = row.get("st") or ""
        if "rejected" not in status.lower() and "clamped" not in status.lower():
            continue
        key = f"{row['pv']} -> {status}"
        bucket = out["rejected"].setdefault(key, {"count": 0, "target_kinds": collections.Counter(),
                                                  "written": 0})
        bucket["count"] += 1
        bucket["target_kinds"][kind_of(row.get("pt"))] += 1
        if row.get("engram_write"):
            bucket["written"] += 1

    # 2. Every engram the runtime actually wrote for a rejected action.
    for row in rows:
        write = row.get("engram_write")
        if not write:
            continue
        key = f"{write.get('action_verb')} -> {write.get('outcome_status')}"
        bucket = out["writes"].setdefault(key, {"count": 0, "target_kinds": collections.Counter(),
                                                "rewards": collections.Counter(),
                                                "salience_min": 1.0, "salience_max": 0.0})
        bucket["count"] += 1
        bucket["target_kinds"][kind_of(write.get("target_id"))] += 1
        bucket["rewards"][round(float(write.get("reward") or 0.0), 3)] += 1
        salience = float(write.get("salience") or 0.0)
        bucket["salience_min"] = min(bucket["salience_min"], salience)
        bucket["salience_max"] = max(bucket["salience_max"], salience)

    # 3. Does the written failure come back, and what does the model do when it does?
    # Engram ids are allocated PER BANK (`eng_00000000` restarts for every actor), so a
    # join on the id alone silently mixes two creatures' memories. Key on (actor, id).
    write_index = {}
    for i, row in enumerate(rows):
        if row.get("engram_write"):
            write_index[(row["a"], row["engram_write"]["id"])] = i

    follow = {}
    for i, row in enumerate(rows):
        for mem in row.get("retrieved") or []:
            mid = mem.get("id")
            key = (row["a"], mid)
            if key not in write_index:
                continue
            origin = rows[write_index[key]]
            write = origin.get("engram_write") or {}
            if write.get("action_verb") != "eat":
                continue
            bucket = follow.setdefault(mem["status"], {
                "written": 0, "retrieved_later": 0, "retrieved_later_rows": [],
                "raw_eat_at_write": [], "raw_eat_at_retrieval": [],
                "chose_eat_again": 0, "chose_eat_again_on_same_kind": 0,
                "chose_eat_on_food": 0, "post_mask_eat_at_retrieval": []})
            bucket["retrieved_later"] += 1
            bucket["raw_eat_at_write"].append(round(float((origin.get("raw_verb_probs") or {})
                                                         .get("eat", 0.0)), 4))
            raw_eat = round(float((row.get("raw_verb_probs") or {}).get("eat", 0.0)), 4)
            post_eat = round(float((row.get("post_mask_verb_probs") or {}).get("eat", 0.0)), 4)
            bucket["raw_eat_at_retrieval"].append(raw_eat)
            bucket["post_mask_eat_at_retrieval"].append(post_eat)
            if row.get("pv") == "eat":
                bucket["chose_eat_again"] += 1
                if kind_of(row.get("pt")) == kind_of(write.get("target_id")):
                    bucket["chose_eat_again_on_same_kind"] += 1
                if kind_of(row.get("pt")) == "food":
                    bucket["chose_eat_on_food"] += 1
            if len(bucket["retrieved_later_rows"]) < 5:
                bucket["retrieved_later_rows"].append({
                "tick": row["t"], "actor": row["a"], "engram": mid,
                "raw_eat": raw_eat, "post_mask_eat": post_eat,
                "proposed": row.get("pv"), "target": row.get("pt"),
                "target_kind": kind_of(row.get("pt")),
                "status": row.get("st"), "nearest": row.get("nearest_id"),
                "mem_eat_fail": row.get("mem_eat_fail"), "mem_eat_pos": row.get("mem_eat_pos"),
            })
            if out["example"] is None and write.get("target_id") and kind_of(
                    write.get("target_id")) == "peer" and row["t"] > origin["t"]:
                out["example"] = {
                    "written_at": {
                        "tick": origin["t"], "actor": origin["a"],
                        "proposed": origin.get("pv"), "target": origin.get("pt"),
                        "target_kind": kind_of(origin.get("pt")),
                        "status": origin.get("st"), "reward": origin.get("reward"),
                        "raw_eat": round(float((origin.get("raw_verb_probs") or {})
                                               .get("eat", 0.0)), 4),
                        "post_mask_eat": round(float((origin.get("post_mask_verb_probs") or {})
                                                     .get("eat", 0.0)), 4),
                        "engram": {k: write.get(k) for k in
                                   ("id", "action_verb", "target_id", "outcome_status",
                                    "reward", "salience", "delta_energy", "delta_hunger",
                                    "cue")},
                    },
                    "retrieved_at": {
                        "tick": row["t"], "actor": row["a"], "raw_eat": raw_eat,
                        "post_mask_eat": post_eat, "proposed": row.get("pv"),
                        "target": row.get("pt"), "status": row.get("st"),
                    },
                }

    for bucket in follow.values():
        bucket["written"] = len(bucket["raw_eat_at_write"])
    out["follow_ups"] = follow
    return out


def main():
    seeds = list(SEEDS)
    decisions = DECISIONS
    args = sys.argv[1:]
    if args and not args[0].startswith("--"):
        seeds = [int(a) for a in args if not a.startswith("--")]
        if "--decisions" in args:
            decisions = int(args[args.index("--decisions") + 1])
    payload = {"checkpoint_expected": collect.EXPECTED_CHECKPOINT,
               "care_profile": collect.STUDY_PROFILE, "decisions": decisions,
               "seeds": seeds, "per_seed": []}
    for seed in seeds:
        print(f"seed {seed}: collecting {decisions} decisions ...", flush=True)
        seed_payload = run_seed(seed, decisions)
        analysis = analyse(seed_payload)
        payload["per_seed"].append({"analysis": analysis, "rows": seed_payload["rows"],
                                    "birth_tick": seed_payload["preparation_birth_tick"]})
        for key, bucket in sorted(analysis["rejected"].items()):
            kinds = dict(bucket["target_kinds"])
            print(f"  rejected {key}: {bucket['count']} (targets {kinds}), "
                  f"engram written {bucket['written']}")
        for key, bucket in sorted(analysis["writes"].items()):
            print(f"  wrote {key}: {bucket['count']} (targets {dict(bucket['target_kinds'])}, "
                  f"rewards {dict(bucket['rewards'])}, salience {bucket['salience_min']}"
                  f"-{bucket['salience_max']})")
        for key, bucket in sorted(analysis["follow_ups"].items()):
            print(f"  follow-up {key}: retrieved later {bucket['retrieved_later']}x, "
                  f"ate again {bucket['chose_eat_again']}x "
                  f"(same kind {bucket['chose_eat_again_on_same_kind']}x, "
                  f"food {bucket['chose_eat_on_food']}x)")
        example = analysis["example"]
        if example:
            print("  example:", json.dumps(example["written_at"]["engram"], sort_keys=True))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""M-B1: can this controller bind a remembered experience to the target it names?

Measurement only. No code under ``mochi/`` is modified, no constant is tuned, no
retraining, no checkpoint change. The question is narrow:

    after a genuine successful harvest of plant P, does the creature's decision at
    a fixed observation select EAT *on the perceived P*, and does that selection
    depend on the remembered experience rather than on the visual arrangement?

Conditions, all on the SAME observation:

  full                 natural retrieval from the creature's own bank
  minus_focus          retrieval with every engram whose target is P removed
  replaced_failed      the retrieved P engram in place, same slot and rank, with
                       only its recorded outcome flipped to a rejection
  none                 memory-blind (prefix zeroed, gating inactive)

The measurement primitives are the reviewed H2 harness
(`artifacts/garden-h2-20261104/harness/h2_ablation.py`, evidence version
`h2-targetfix-20261109/1`), imported rather than copied: one measurement
contract, not two.

Gates (declared here, before the run; a failure is reported as a failure):

  G1  full selects EAT and the target head's top slot is the perceived plant P,
      while the memory-blind arm does not (an experience changes a subsequent
      decision about the appropriate perceived target);
  G2  removing that experience changes the choice distribution and the target;
  G3  replacing only its recorded outcome changes the decision in the expected
      direction (EAT preference falls and/or the target leaves P);
  G4  the memory-blind arm cannot reproduce the full result from appearance alone;
  G5  retrieved rejections for OTHER targets do not suppress EAT on P;
  G6  the effect survives to a later observation in the same run (persistence);
  G7  a save/load round trip (bank.to_dict -> from_dict) preserves engram identity
      and reproduces the full-condition distributions exactly;
  G8  a second creature's bank is unchanged by the first creature's experiences.

Usage:
  PYTHONPATH=. python artifacts/memory-binding-20261109/harness/memory_binding.py \
      --garden-mode g1 --seed 42 --out artifacts/memory-binding-20261109/mb1-g1.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
H2_HARNESS = REPO / "artifacts" / "garden-h2-20261104" / "harness"
sys.path.insert(0, str(H2_HARNESS))

import h2_ablation as h2  # noqa: E402  (the reviewed H2 measurement primitives)
from mochi.core.geometry import Vec2D  # noqa: E402
from mochi.memory.bank import EngramMemoryBank  # noqa: E402
from mochi.memory.engram import build_retrieval_key  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

PINNED_SHA = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
OFFSETS = (0.4, 0.6, 0.8, 1.0, 1.2)
PERSIST_SIM_SECONDS = 120.0


def _bank_digest(bank: EngramMemoryBank) -> str:
    ids = sorted(e.id for e in bank.engrams)
    return hashlib.sha256("|".join(ids).encode()).hexdigest()


def _flip_outcome(engram):
    flipped = copy.deepcopy(engram)
    flipped.id = f"{engram.id}/outcome-flipped"
    flipped.content.outcome_delta = dict(engram.content.outcome_delta)
    flipped.content.outcome_delta.update({
        "status": "rejected_not_edible", "reward": 0.0,
        "delta_energy": 0.0, "delta_hunger": 0.0,
    })
    return flipped


def _top1_entity(condition: Dict[str, Any]) -> Optional[str]:
    rows = condition.get("target_top3") or []
    return rows[0]["entity_id"] if rows else None


def _eat_prob(condition: Dict[str, Any], key: str = "raw") -> Optional[float]:
    probs = condition.get(key) or {}
    return probs.get("eat")


def _retrieve_from_bank(brain, bank, observation) -> List[Dict[str, Any]]:
    """Same retrieval parameters as the runtime, against a supplied bank.

    Used only by the save/load gate: it asks whether the reloaded bank reproduces
    the live bank's retrieval, not whether the reloaded bank is a new memory.
    """
    if len(bank) == 0:
        return []
    retrieved = bank.retrieve(
        build_retrieval_key(observation),
        top_k=brain.max_retrieved_memories,
        min_similarity=brain.memory_min_similarity,
        current_tick=observation.tick,
        reinforce=False,
    )
    return [{"engram": e, "similarity": round(float(sim), 4), "rank": i}
            for i, (e, sim) in enumerate(retrieved)]


def _observe_at(session: PopulationSession, actor, plant, offset: float):
    """Author a placement at `offset` from the plant and return the observation."""
    habitat = session.habitat
    target = habitat.entities[plant]
    direction = Vec2D(habitat.nest_pos.x - target.position.x, habitat.nest_pos.y - target.position.y)
    norm = math.hypot(direction.x, direction.y) or 1.0
    actor.state.position = Vec2D(target.position.x + direction.x / norm * offset,
                                 target.position.y + direction.y / norm * offset)
    actor.state.motor_target_id = None
    actor.state.current_waypoints = []
    actor.state.motor_velocity = Vec2D(0.0, 0.0)
    return h2._probe_observation(session, actor)


def _conditions(brain, observation, focus: str) -> Dict[str, Any]:
    retrieved = h2._retrieve(brain, observation)
    focus_retrieved = [m for m in retrieved if m["engram"].content.target_id == focus]
    minus_focus = [m for m in retrieved if m["engram"].content.target_id != focus]
    out: Dict[str, Any] = {
        "full": h2._condition(brain, observation, "full", retrieved),
        "minus_focus": h2._condition(brain, observation, "minus_focus", minus_focus),
        "none": h2._condition(brain, observation, "none", []),
        "retrieved": [dict(h2._describe(m["engram"]), rank=m["rank"], similarity=m["similarity"])
                      for m in retrieved],
        "focus_retrieved": bool(focus_retrieved),
        "other_target_rejections_retrieved": [
            {"target_id": m["engram"].content.target_id,
             "status": m["engram"].content.outcome_delta.get("status", "")}
            for m in retrieved
            if m["engram"].content.target_id != focus
            and m["engram"].content.outcome_delta.get("status") == "rejected_not_edible"
        ],
    }
    if focus_retrieved:
        src = focus_retrieved[0]
        replaced = list(retrieved)
        repl = {"engram": _flip_outcome(src["engram"]), "similarity": src["similarity"],
                "rank": src["rank"]}
        replaced[src["rank"]] = repl
        out["replaced_failed"] = h2._condition(brain, observation, "replaced_failed", replaced)
        out["replacement"] = {
            "rank": src["rank"],
            "in_retrieval_budget": src["rank"] < brain.max_retrieved_memories,
            "perceptual_vector_identical": (
                repl["engram"].content.perceptual_features
                == src["engram"].content.perceptual_features),
            "only_outcome_changed": True,
        }
    else:
        out["replaced_failed"] = None
        out["replacement"] = {"status": "not_available",
                              "reason": "the focus engram was not retrieved at this observation"}
    return out


def _gates(cond: Dict[str, Any], focus: str) -> Dict[str, Any]:
    full, minus, none = cond["full"], cond["minus_focus"], cond["none"]
    repl = cond.get("replaced_failed")
    g: Dict[str, Any] = {}

    g["G1_memory_selects_appropriate_target"] = {
        "pass": bool(full.get("selected_verb") == "eat"
                     and _top1_entity(full) == focus
                     and _top1_entity(none) != focus),
        "observed": {"full_verb": full.get("selected_verb"),
                     "full_target": full.get("selected_target_id"),
                     "full_target_top1": _top1_entity(full),
                     "none_target_top1": _top1_entity(none)},
        "note": "passes only if EAT is selected on the remembered plant and the "
                "memory-blind arm does not already put that plant first",
    }
    full_t, minus_t = full.get("target_probs") or [], minus.get("target_probs") or []
    minus_target_tv = (round(h2._tv(full_t, minus_t), 4)
                       if len(full_t) == len(minus_t) and full_t else None)
    g["G2_removal_changes_decision"] = {
        # removing the experience must move the *choice distribution*, including
        # the target distribution. Whether the top-1 target then becomes the
        # plant is G1's question; conflating the two would let a distribution
        # change count as binding.
        "pass": bool(cond["focus_retrieved"]
                     and h2._tv(list(full["raw"].values()), list(minus["raw"].values())) > 0.0
                     and minus_target_tv is not None and minus_target_tv > 0.0),
        "observed": {"focus_retrieved": cond["focus_retrieved"],
                     "tv_raw": round(h2._tv(list(full["raw"].values()),
                                            list(minus["raw"].values())), 4),
                     "target_tv": minus_target_tv,
                     "full_target_top1": _top1_entity(full),
                     "minus_target_top1": _top1_entity(minus)},
    }
    if repl is not None:
        full_eat, repl_eat = _eat_prob(full), _eat_prob(repl)
        g["G3_replacement_expected_direction"] = {
            "pass": bool(repl_eat < full_eat
                         or (bool(repl.get("is_known_harmful")) and not bool(full.get("is_known_harmful")))),
            "observed": {"full_eat": full_eat, "replaced_eat": repl_eat,
                         "full_known_harmful": bool(full.get("is_known_harmful")),
                         "replaced_known_harmful": bool(repl.get("is_known_harmful")),
                         "replacement": cond.get("replacement")},
        }
    else:
        g["G3_replacement_expected_direction"] = {"pass": False, "observed": cond.get("replacement")}
    full_t, none_t = full.get("target_probs") or [], none.get("target_probs") or []
    target_tv = round(h2._tv(full_t, none_t), 4) if len(full_t) == len(none_t) and full_t else None
    g["G4_blind_cannot_reproduce"] = {
        # appearance alone is not enough: the memory-blind arm must differ from the
        # memory arm. A shared top-1 target is not a reproduction of the decision --
        # it is the binding failure G1 reports.
        "pass": bool(h2._tv(list(full["raw"].values()), list(none["raw"].values())) > 0.0
                     or (target_tv is not None and target_tv > 0.0)),
        "observed": {"tv_raw": round(h2._tv(list(full["raw"].values()),
                                            list(none["raw"].values())), 4),
                     "target_tv": target_tv,
                     "full_target_top1": _top1_entity(full),
                     "none_target_top1": _top1_entity(none)},
    }
    rejections = cond.get("other_target_rejections_retrieved") or []
    g["G5_failures_do_not_suppress_success"] = {
        "pass": bool((_eat_prob(full) or 0.0) > 0.5 and full.get("selected_verb") == "eat"),
        "observed": {"full_eat": _eat_prob(full),
                     "other_target_rejections_retrieved": len(rejections)},
        "note": "a pass here means other targets' rejections did not remove the "
                "successful EAT from the choice, not that the choice was correct",
    }
    return g


def _persistence(session: PopulationSession, actor, plant: str, observation) -> Dict[str, Any]:
    brain = actor.cognition.brain
    cond = _conditions(brain, observation, plant)
    tv = h2._tv(list(cond["full"]["raw"].values()), list(cond["none"]["raw"].values()))
    return {
        "sim_seconds": round(session.habitat.sim_clock, 2),
        "bank_size": len(actor.cognition.memory_bank.engrams),
        "focus_retrieved": cond["focus_retrieved"],
        "full_vs_none_tv_raw": round(tv, 4),
        "full_verb": cond["full"].get("selected_verb"),
        "full_target_top1": _top1_entity(cond["full"]),
        "pass": bool(cond["focus_retrieved"] and tv > 0.0),
    }


def _save_load(actor, observation, focus: str) -> Dict[str, Any]:
    brain = actor.cognition.brain
    before = _conditions(brain, observation, focus)
    payload = actor.cognition.memory_bank.to_dict()
    blob = json.dumps(payload, sort_keys=True)
    reloaded = EngramMemoryBank.from_dict(json.loads(blob))
    ids_before = sorted(e.id for e in actor.cognition.memory_bank.engrams)
    ids_after = sorted(e.id for e in reloaded.engrams)
    vectors_equal = [
        (a.content.to_vector() - b.content.to_vector()).abs().max().item()
        for a, b in zip(sorted(actor.cognition.memory_bank.engrams, key=lambda e: e.id),
                        sorted(reloaded.engrams, key=lambda e: e.id))
    ]
    retrieved = _retrieve_from_bank(brain, reloaded, observation)
    after_full = h2._condition(brain, observation, "full", retrieved)
    return {
        "engram_ids_preserved": ids_before == ids_after,
        "max_vector_difference": max(vectors_equal) if vectors_equal else 0.0,
        "full_raw_equal": before["full"]["raw"] == after_full["raw"],
        "full_target_probs_equal": before["full"].get("target_probs") == after_full.get("target_probs"),
        "pass": bool(ids_before == ids_after and (not vectors_equal or max(vectors_equal) < 1e-6)
                     and before["full"]["raw"] == after_full["raw"]
                     and before["full"].get("target_probs") == after_full.get("target_probs")),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--garden-mode", default="g1")
    parser.add_argument("--max-sim-seconds", type=float, default=900.0)
    parser.add_argument("--out", default="artifacts/memory-binding-20261109/mb1-g1.json")
    args = parser.parse_args()
    h2.MAX_SIM_SECONDS = args.max_sim_seconds

    session = PopulationSession(seed=args.seed, count=2, habitat_profile="layered_habitat",
                                family_demo=True, garden_mode=args.garden_mode)
    habitat = session.habitat
    plants = sorted(habitat.garden.plants) if habitat.garden else []
    if len(plants) < 2:
        print(f"FAIL: expected two garden plants, found {plants}")
        return 1

    identity = {}
    for actor in session.actors:
        ident = getattr(actor.cognition.brain, "checkpoint_identity", None) or {}
        if ident.get("sha256") != PINNED_SHA:
            print(f"FAIL: checkpoint identity is {ident}")
            return 1
        identity[ident.get("checkpoint_id", "explicit")] = ident["sha256"]

    first, second = session.actors[0], session.actors[1]
    second_digest_start = _bank_digest(second.cognition.memory_bank)
    # Every engram id each creature actually wrote itself. Engram ids are allocated
    # per bank (`allocate_id` restarts per creature), so "the same id" is not an
    # identity across creatures; independence is checked against this write log.
    own_writes: Dict[str, set] = {a.id: set() for a in session.actors}
    seen_writes: Dict[str, int] = {}

    # 1. Run until the first genuine harvest.
    harvester = None
    harvest_write = None
    seen: Dict[str, int] = {}
    while habitat.sim_clock < args.max_sim_seconds and harvester is None:
        session.step(force_step=True)
        # Record every actor's write before deciding whether this step found the
        # harvest: breaking out of the loop early would lose the other creature's
        # own write and make the independence gate fail on the harness, not on the
        # world.
        for actor in session.actors:
            write = h2._harvest_record(actor)
            if not write:
                continue
            if write.get("id"):
                own_writes[actor.id].add(write["id"])
            if seen.get(actor.id) == write.get("tick"):
                continue
            seen[actor.id] = write.get("tick")
            target = write.get("target_id")
            if (harvester is None and target in plants
                    and str(write.get("action_verb", "")).lower() == "eat"
                    and float(write.get("reward", 0.0)) > 0.0):
                harvester = actor
                harvest_write = dict(write)
    if harvester is None:
        print("FAIL: no genuine harvest inside the cap")
        return 1
    harvest_clock = round(habitat.sim_clock, 2)
    focus = harvest_write["target_id"]
    other = next(p for p in plants if p != focus)
    print(f"harvest: {harvester.id} ate {focus} at t={round(habitat.sim_clock, 2)}s "
          f"(engram {harvest_write.get('id')})")

    # 2. Matched observations, four conditions each.
    observations = []
    for offset in OFFSETS:
        observation = _observe_at(session, harvester, focus, offset)
        cond = _conditions(harvester.cognition.brain, observation, focus)
        gate = _gates(cond, focus)
        observations.append({
            "offset": offset,
            "focus_plant": focus,
            "other_plant": other,
            "distance_to_focus": h2._observation_distance(observation, focus),
            "appearance_focus": h2._observation_appearance(observation, focus),
            "slots": h2._slots(harvester.cognition.brain, observation),
            "conditions": {k: {kk: vv for kk, vv in v.items() if kk != "_raw_out"}
                           for k, v in cond.items()
                           if isinstance(v, dict) and k in
                           ("full", "minus_focus", "none", "replaced_failed")},
            "retrieved": cond.get("retrieved"),
            "focus_retrieved": cond.get("focus_retrieved"),
            "other_target_rejections_retrieved": cond.get("other_target_rejections_retrieved"),
            "replacement": cond.get("replacement"),
            "gates": gate,
        })
        print(f"  offset {offset}: full={cond['full'].get('selected_verb')}"
              f"@{cond['full'].get('selected_target_id')}"
              f" target_top1={_top1_entity(cond['full'])}"
              f" G1={gate['G1_memory_selects_appropriate_target']['pass']}"
              f" G3={gate['G3_replacement_expected_direction']['pass']}")

    # 3. Save/load round trip on the bank (no runtime mutation).
    first_observation = _observe_at(session, harvester, focus, OFFSETS[0])
    save_load = _save_load(harvester, first_observation, focus)

    # 4. Persistence: let the world continue, then re-measure the same observation.
    while habitat.sim_clock < PERSIST_SIM_SECONDS:
        session.step(force_step=True)
        for actor in session.actors:
            write = h2._harvest_record(actor)
            if write and write.get("id"):
                own_writes[actor.id].add(write["id"])
    persist_obs = _observe_at(session, harvester, focus, OFFSETS[0])
    persistence = _persistence(session, harvester, focus, persist_obs)

    # 5. Independence: the second creature's bank holds only engrams it wrote itself.
    #    A frozen digest is NOT the criterion: an autonomous creature legitimately
    #    fills its bank from its own decisions. The criterion is that no engram in
    #    its bank came from the first creature's experience.
    second_ids = {e.id for e in second.cognition.memory_bank.engrams}
    foreign = sorted(second_ids - own_writes[second.id])
    first_harvest_id = harvest_write.get("id")
    shared_with_first = sorted(second_ids & {first_harvest_id} - own_writes[second.id])
    independence = {
        "second_actor": second.id,
        "second_bank_size": len(second_ids),
        "second_own_write_ids": len(own_writes[second.id]),
        "bank_ids_not_written_by_second": foreign,
        "bank_ids_shared_with_first_harvest": shared_with_first,
        "first_harvest_engram_id": first_harvest_id,
        "bank_digest_start": second_digest_start,
        "bank_digest_end": _bank_digest(second.cognition.memory_bank),
        "pass": bool(not foreign and not shared_with_first),
        "note": "engram ids are allocated per bank; identity across creatures is "
                "(creature, session, id). A second creature whose bank holds nothing "
                "but its own writes did not receive the first creature's autobiography.",
    }

    gate_names = ["G1_memory_selects_appropriate_target", "G2_removal_changes_decision",
                  "G3_replacement_expected_direction", "G4_blind_cannot_reproduce",
                  "G5_failures_do_not_suppress_success"]
    per_gate = {name: sum(1 for o in observations if o["gates"][name]["pass"]) for name in gate_names}
    per_gate["G6_persistence"] = 1 if persistence["pass"] else 0
    per_gate["G7_save_load"] = 1 if save_load["pass"] else 0
    per_gate["G8_independence"] = 1 if independence["pass"] else 0
    totals = {name: (len(observations) if name in gate_names[:5] else 1) for name in per_gate}
    all_pass = all(per_gate[k] == totals[k] for k in per_gate)

    verdict = {
        "all_gates_pass": all_pass,
        "per_gate": per_gate,
        "totals": totals,
        "reading": (
            "The frozen controller binds a remembered experience to the perceived target it "
            "names." if all_pass else
            "The frozen controller does NOT satisfy the declared binding gates. Recorded: "
            "memory changes the verb distribution and the target distribution, but the "
            "selected target does not become the remembered plant. The minimal architectural "
            "change indicated by these measurements is a memory-conditioned target pointer: the "
            "target head is conditioned on the shared prefix only, and `EngramContent.target_id` "
            "is metadata that never enters the 24-d neural projection, so the controller has no "
            "channel through which a remembered *which-object* could reach selection. A "
            "correction must supply target identity to the target head (e.g. an engram-target "
            "projection or pointer supervision over remembered target slots) and be evaluated "
            "against these same gates before any constant is tuned."
        ),
    }

    results = {
        "protocol": "artifacts/memory-binding-20261109/PROTOCOL.md",
        "evidence_version": "mb1-20261109/1",
        "measurement_primitives": "artifacts/garden-h2-20261104/harness/h2_ablation.py "
                                  "(evidence_version h2-targetfix-20261109/1)",
        "harness_amendments": [
            "A1 (2026-11-09, written before the corrected run): the first run's G2/G4 "
            "criteria compared top-1 entities, which measures binding (G1) rather than "
            "distribution change, and G8 required the second creature's bank to stay "
            "byte-identical, which no autonomous creature can satisfy. The criteria were "
            "corrected to what each gate claims; G1 is unchanged. The first run is kept "
            "as smoke evidence (`mb1-g1-smoke.json`).",
            "engram ids are per-bank ids, not global identities.",
        ],
        "git_head": h2._git_head(),
        "checkpoint": identity,
        "seed": args.seed,
        "garden_mode": args.garden_mode,
        "focus_plant": focus,
        "other_plant": other,
        "harvest": {k: harvest_write.get(k) for k in
                    ("id", "tick", "target_id", "action_verb", "reward", "delta_energy", "delta_hunger")},
        "harvest_sim_seconds": harvest_clock,
        "offsets": list(OFFSETS),
        "observations": observations,
        "save_load": save_load,
        "persistence": persistence,
        "independence": independence,
        "verdict": verdict,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out}")
    print(json.dumps(verdict["per_gate"], indent=1))
    print("all gates pass:", all_pass)
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

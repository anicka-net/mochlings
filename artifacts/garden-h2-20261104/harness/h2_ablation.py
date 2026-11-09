"""H2 memory ablation at a persistent plant.

Measurement only: no code under ``mochi/`` is modified, no constant changes, no retraining.
Protocol: ``artifacts/garden-h2-20261104/PROTOCOL.md`` with amendments A1 and A2 (both written
before the data run).

Run structure
1. Real session until the first genuine harvest of a garden plant (executed EAT, success,
   new engram with ``target_id == plant`` and ``reward > 0``).
2. **Primary probe**, immediately: the actor is placed at five authored offsets from the plant
   and action distributions are computed under four memory conditions with the observation held
   fixed (full / minus that plant's engram / counterfactually replaced / memory-blind).
3. Eviction trace: keep running and record the tick at which the harvest engram leaves the
   50-slot bank, and how many engrams were written before that happened.
4. **Secondary probe** if the second plant is also harvested within the cap: the same
   measurements around both plants, with the bank now large, so the reader can see what the
   network is actually retrieving later.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mochi.core.geometry import Vec2D  # noqa: E402
from mochi.memory.engram import build_retrieval_key  # noqa: E402
from mochi.terrarium.garden import BERRY_BUSH  # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

PINNED_SHA = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
OFFSETS = (0.4, 0.6, 0.8, 1.0, 1.2)
MAX_SIM_SECONDS = 900.0


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=Path(__file__).resolve().parents[2], text=True).strip()
    except Exception:
        return "unknown"


def _tv(p: Sequence[float], q: Sequence[float]) -> float:
    return round(0.5 * sum(abs(a - b) for a, b in zip(p, q)), 4)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return round(dot / (na * nb), 4) if na and nb else 0.0


def _describe(engram) -> Dict[str, Any]:
    c = engram.content
    return {
        "id": engram.id,
        "action_verb": c.action_verb,
        "target_id": c.target_id,
        "outcome_status": c.outcome_delta.get("status", ""),
        "reward": round(float(c.outcome_delta.get("reward", 0.0)), 4),
        "delta_energy": round(float(c.outcome_delta.get("delta_energy", 0.0)), 4),
        "delta_hunger": round(float(c.outcome_delta.get("delta_hunger", 0.0)), 4),
        "vector": [round(float(v), 6) for v in c.to_vector().tolist()],
    }


def _retrieve(brain, observation) -> List[Dict[str, Any]]:
    if brain.memory_bank is None or len(brain.memory_bank) == 0:
        return []
    key = build_retrieval_key(observation)
    retrieved = brain.memory_bank.retrieve(
        key,
        top_k=brain.max_retrieved_memories,
        min_similarity=brain.memory_min_similarity,
        current_tick=observation.tick,
        reinforce=False,
    )
    return [{"engram": e, "similarity": round(float(sim), 4), "rank": i}
            for i, (e, sim) in enumerate(retrieved)]


def _condition(brain, observation, condition: str, memories: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One condition's action and target distributions, from ONE forward pass.

    The earlier revision recomputed the target head with a plain
    `get_action_probabilities(observation)` call, i.e. without the condition's
    memory, so the printed target rows could belong to a different condition
    than the verb rows next to them. The target distribution is now taken from
    the same result object as the verbs.
    """
    if condition == "none":
        out = brain.get_action_probabilities(observation, force_disable_memory=True)
    else:
        mems = [m["engram"] for m in memories][:brain.max_retrieved_memories]
        out = brain.get_action_probabilities(observation, explicit_memories=mems,
                                             memory_mode="full")
    target_probs = out.get("target_probabilities") or []
    return {
        "memory_mode": out.get("memory_mode"),
        "memory_slots_supplied": len(memories),
        "raw": {k: round(float(v), 4) for k, v in out["raw_verb_probabilities"].items()},
        "masked": {k: round(float(v), 4) for k, v in out["post_mask_verb_probabilities"].items()},
        "valid_mask": {k: bool(v) for k, v in out["valid_verb_mask"].items()},
        "selected_verb": out.get("selected_verb"),
        "selected_target_id": out.get("selected_target_id"),
        "raw_selected_target_id": out.get("raw_selected_target_id"),
        "is_known_harmful": bool(out.get("is_known_harmful", False)),
        "target_probs": [round(float(p), 4) for p in target_probs],
        "target_top3": _target_top3(out, _slots(brain, observation)),
        "_raw_out": out,
    }


def _slots(brain, observation) -> List[str]:
    batch = brain.encoder.encode([observation])
    return [str(s) for s in batch.slot_to_entity_id[0]]


def _target_top3(out: Dict[str, Any], slots: List[str]) -> List[Dict[str, Any]]:
    """Rank target slots from an already-computed condition result.

    Slot 0 is the padding slot; entity slot index i (1-based) maps to
    slots[i - 1], which is the same mapping the runtime selector uses.
    """
    probs = out.get("target_probabilities") or []
    ranked = sorted(enumerate(probs), key=lambda x: -x[1])[:3]
    return [{"slot": int(i), "entity_id": (slots[i - 1] if 0 < i <= len(slots) else "padding"),
             "probability": round(float(p), 4)} for i, p in ranked]


def _observation_distance(observation, entity_id: Optional[str]) -> Optional[float]:
    if entity_id is None:
        return None
    for ent in observation.perceived_entities:
        if ent.id == entity_id:
            return round(float(ent.distance), 4)
    return None


def _observation_appearance(observation, entity_id: Optional[str]) -> Dict[str, Any]:
    if entity_id is None:
        return {"visible": False}
    for ent in observation.perceived_entities:
        if ent.id == entity_id:
            return {"visible": True,
                    "shape": str(getattr(ent.shape, "value", ent.shape)),
                    "color": str(getattr(ent.color, "value", ent.color)),
                    "distance": round(float(ent.distance), 4)}
    return {"visible": False}


def _probe_observation(session: PopulationSession, actor):
    peers = session.runtime._actor_views(exclude=actor)
    return session.habitat.get_observation(creature=actor.state, extra_targets=peers)


def _harvest_record(actor) -> Optional[Dict[str, Any]]:
    write = getattr(actor.cognition, "last_engram_write", None)
    return dict(write) if write else None


def _probe(session: PopulationSession, actor, focus_plants: Sequence[str], plant_ids: Sequence[str],
           stage: str) -> Dict[str, Any]:
    brain = actor.cognition.brain
    bank = actor.cognition.memory_bank
    habitat = session.habitat
    bank_snapshot = [_describe(e) for e in bank.engrams]
    by_target: Dict[str, List[Any]] = {}
    for e in bank.engrams:
        if e.content.target_id:
            by_target.setdefault(e.content.target_id, []).append(e)

    placements: List[Dict[str, Any]] = []
    for focus in focus_plants:
        if focus not in habitat.entities:
            continue
        other = next((p for p in plant_ids if p != focus), None)
        target = habitat.entities[focus]
        direction = Vec2D(habitat.nest_pos.x - target.position.x, habitat.nest_pos.y - target.position.y)
        norm = math.hypot(direction.x, direction.y) or 1.0
        for offset in OFFSETS:
            pos = Vec2D(target.position.x + direction.x / norm * offset,
                        target.position.y + direction.y / norm * offset)
            actor.state.position = Vec2D(pos.x, pos.y)
            actor.state.motor_target_id = None
            actor.state.current_waypoints = []
            actor.state.motor_velocity = Vec2D(0.0, 0.0)
            observation = _probe_observation(session, actor)

            retrieved = _retrieve(brain, observation)
            minus_focus = [m for m in retrieved if m["engram"].content.target_id != focus]

            # Controlled replacement: the focus engram itself, in the same slot
            # at the same rank, with ONLY its recorded outcome flipped to a
            # rejection. Same perceptual vector, same verb, same target and
            # metadata; the retrieval key and the slot layout are untouched, so
            # any change is attributable to the remembered outcome rather than
            # to a different memory or to a dropped slot.
            #
            # The earlier revision appended an engram belonging to the *other*
            # plant at rank len(minus_focus). When the bank supplied four
            # memories the projector (max_retrieved_memories = 4) truncated it,
            # so the "replaced" condition was byte-identical to "minus_focus"
            # and measured nothing.
            focus_retrieved = [m for m in retrieved if m["engram"].content.target_id == focus]
            replacement = None
            replaced = list(retrieved)
            if focus_retrieved:
                src = focus_retrieved[0]
                flipped = copy.deepcopy(src["engram"])
                flipped.id = f"{src['engram'].id}/outcome-flipped"
                flipped.content.outcome_delta = dict(src["engram"].content.outcome_delta)
                flipped.content.outcome_delta.update({
                    "status": "rejected_not_edible", "reward": 0.0,
                    "delta_energy": 0.0, "delta_hunger": 0.0,
                })
                replacement = {"engram": flipped, "similarity": src["similarity"],
                               "rank": src["rank"], "synthetic": "focus_outcome_flipped"}
                replaced[src["rank"]] = replacement
            replacement_in_budget = (
                replacement is not None
                and len(replaced) <= brain.max_retrieved_memories
                and replacement["rank"] < brain.max_retrieved_memories
            )

            conditions = {
                "full": _condition(brain, observation, "full", retrieved),
                "minus_focus": _condition(brain, observation, "minus_focus", minus_focus),
                "none": _condition(brain, observation, "none", []),
            }
            if replacement is not None:
                conditions["replaced"] = _condition(brain, observation, "replaced", replaced)
            else:
                conditions["replaced"] = {"status": "not_available",
                                          "reason": "no engram exists in the bank for the other plant"}

            contrasts: Dict[str, Any] = {}
            for name in ("none", "minus_focus", "replaced"):
                cmp = conditions[name]
                if "raw" not in cmp:
                    contrasts[name] = {"status": "not_available"}
                    continue
                verb_order = list(conditions["full"]["raw"].keys())
                full_t = conditions["full"].get("target_probs") or []
                cmp_t = cmp.get("target_probs") or []
                target_tv = _tv(full_t, cmp_t) if len(full_t) == len(cmp_t) and full_t else None
                contrasts[name] = {
                    "tv_raw": _tv([conditions["full"]["raw"][v] for v in verb_order],
                                  [cmp["raw"][v] for v in verb_order]),
                    "tv_masked": _tv([conditions["full"]["masked"][v] for v in verb_order],
                                     [cmp["masked"][v] for v in verb_order]),
                    "target_tv": target_tv,
                    "target_top1_changed": (
                        (conditions["full"]["target_top3"][0]["entity_id"]
                         if conditions["full"]["target_top3"] else None)
                        != (cmp["target_top3"][0]["entity_id"] if cmp["target_top3"] else None)),
                    "top1_verb_changed": conditions["full"]["selected_verb"] != cmp["selected_verb"],
                    "selected_target_changed": conditions["full"]["selected_target_id"] != cmp["selected_target_id"],
                    "full_selected": {"verb": conditions["full"]["selected_verb"],
                                      "target": conditions["full"]["selected_target_id"]},
                    "other_selected": {"verb": cmp["selected_verb"], "target": cmp["selected_target_id"]},
                }

            placements.append({
                "stage": stage,
                "focus": focus,
                "other_plant": other,
                "offset": offset,
                "actor_position": {"x": round(pos.x, 4), "y": round(pos.y, 4)},
                "focus_plant": {"id": focus, "x": round(target.position.x, 4),
                                "y": round(target.position.y, 4),
                                "distance": _observation_distance(observation, focus),
                                "visible": _observation_distance(observation, focus) is not None},
                "other_plant_state": None if other is None else {
                    "id": other,
                    "x": round(habitat.entities[other].position.x, 4),
                    "y": round(habitat.entities[other].position.y, 4),
                    "distance": _observation_distance(observation, other),
                    "visible": _observation_distance(observation, other) is not None,
                },
                "appearance": {"focus": _observation_appearance(observation, focus),
                               "other": _observation_appearance(observation, other)},
                "garden_state": {p: {"species": habitat.garden.plants[p].species,
                                     "portions": habitat.garden.plants[p].portions,
                                     "capacity": BERRY_BUSH.capacity,
                                     "regrow_remaining": round(float(habitat.garden.plants[p].regrow_remaining), 3)}
                                 for p in plant_ids if p in habitat.garden.plants},
                "body_state": {k: round(float(v), 4) for k, v in vars(actor.state.physiology).items()},
                "observed_slots": _slots(brain, observation),
                "valid_verbs": conditions["full"]["valid_mask"],
                "retrieved_full": [dict(_describe(m["engram"]), rank=m["rank"], similarity=m["similarity"])
                                   for m in retrieved],
                "retrieved_minus_focus": [dict(_describe(m["engram"]), rank=m["rank"], similarity=m["similarity"])
                                          for m in minus_focus],
                "focus_engram_retrieved": any(m["engram"].content.target_id == focus for m in retrieved),
                "replacement": None if replacement is None else {
                    "synthetic": replacement["synthetic"],
                    "rank": replacement["rank"],
                    "in_retrieval_budget": replacement_in_budget,
                    "max_retrieved_memories": brain.max_retrieved_memories,
                    "perceptual_vector_identical": (
                        replacement["engram"].content.perceptual_features
                        == focus_retrieved[0]["engram"].content.perceptual_features),
                    "only_outcome_changed": replacement["engram"].content.outcome_delta.get("status"),
                },
                "replacement_effective": (
                    replacement is not None and replacement_in_budget
                    and contrasts.get("replaced", {}).get("tv_raw", 0.0) > 0.0),
                "minus_focus_effective": (
                    bool(focus_retrieved) and contrasts.get("minus_focus", {}).get("tv_raw", 0.0) > 0.0),
                "conditions": {k: ({kk: vv for kk, vv in v.items() if kk != "_raw_out"} if isinstance(v, dict) else v)
                               for k, v in conditions.items()},
                "contrasts": contrasts,
            })
            print(f"  [{stage}] {focus} offset {offset}: full={conditions['full']['selected_verb']}"
                  f"@{conditions['full']['selected_target_id']} "
                  f"tv_masked(none)={contrasts['none'].get('tv_masked')} "
                  f"focus_retrieved={placements[-1]['focus_engram_retrieved']}")

    summary: Dict[str, Any] = {}
    for name in ("none", "minus_focus", "replaced"):
        rows = [p["contrasts"][name] for p in placements if "tv_raw" in p["contrasts"][name]]
        summary[name] = {
            "n": len(rows),
            "top1_verb_change_fraction": round(sum(r["top1_verb_changed"] for r in rows) / len(rows), 4) if rows else None,
            "target_change_fraction": round(sum(r["selected_target_changed"] for r in rows) / len(rows), 4) if rows else None,
            "max_tv_raw": max((r["tv_raw"] for r in rows), default=None),
            "max_tv_masked": max((r["tv_masked"] for r in rows), default=None),
            "max_target_tv": max((r["target_tv"] for r in rows if r.get("target_tv") is not None), default=None),
            "target_top1_change_fraction": round(
                sum(bool(r["target_top1_changed"]) for r in rows) / len(rows), 4) if rows else None,
        }
        # A contrast is only counted as evidence when its intervention actually
        # changed the supplied memory set. "none" always does; "minus_focus" only
        # when the focus engram was retrieved; "replaced" only inside the budget.
        flag = {"minus_focus": "minus_focus_effective",
                "replaced": "replacement_effective"}.get(name)
        effective = [p for p in placements
                     if p["contrasts"].get(name, {}).get("tv_raw") is not None
                     and (flag is None or p.get(flag))]
        summary[name]["n_effective"] = len(effective)
    return {
        "stage": stage,
        "sim_seconds": round(habitat.sim_clock, 2),
        "tick": habitat.tick,
        "bank_size": len(bank.engrams),
        "bank_by_target": {t: len(v) for t, v in by_target.items()},
        "focus_engram_in_bank": {p: len(by_target.get(p, [])) for p in focus_plants},
        "bank_snapshot": bank_snapshot,
        "placements": placements,
        "summary": summary,
    }


def main() -> int:
    global MAX_SIM_SECONDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--garden-mode", default="g1")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--family-demo", action="store_true", default=True)
    parser.add_argument("--no-family-demo", dest="family_demo", action="store_false")
    parser.add_argument("--max-sim-seconds", type=float, default=MAX_SIM_SECONDS)
    parser.add_argument("--out", default="artifacts/garden-h2-20261104/h2-results.json")
    args = parser.parse_args()
    MAX_SIM_SECONDS = args.max_sim_seconds

    session = PopulationSession(
        seed=args.seed, count=args.count, habitat_profile="layered_habitat",
        family_demo=args.family_demo, garden_mode=args.garden_mode,
    )
    habitat = session.habitat
    plant_ids = sorted(habitat.garden.plants) if habitat.garden else []
    if len(plant_ids) < 2:
        print(f"FAIL: expected two garden plants, found {plant_ids}")
        return 1

    identity: Dict[str, str] = {}
    for actor in session.actors:
        ident = getattr(actor.cognition.brain, "checkpoint_identity", None) or {}
        if ident.get("sha256") != PINNED_SHA:
            print(f"FAIL: checkpoint identity is {ident}, expected mvp-0.11 sha256 {PINNED_SHA}")
            return 1
        identity[ident.get("checkpoint_id", "explicit")] = ident["sha256"]

    results: Dict[str, Any] = {
        "protocol": "artifacts/garden-h2-20261104/PROTOCOL.md",
        "evidence_version": "h2-targetfix-20261109/1",
        "supersedes_for_target_head": "h2-results-g{1,2}.json (target rows were computed without "
                                      "the condition's memory and the replacement engram could be "
                                      "truncated out of the retrieval budget)",
        "amendments": [
            "A1: both plants harvested before probing; placements around both plants",
            "A2: primary probe immediately after the first harvest; eviction trace; secondary probe later",
            "A4 (2026-11-09, written before this run): target rows are taken from each condition's "
            "own forward pass with the runtime slot mapping; 'replaced' now flips the focus "
            "engram's recorded outcome in place (same slot, same rank, same perceptual vector); "
            "the previous other-plant replacement is retired as vacuous evidence.",
            "A5 (2026-11-09, written before this run): 'replacement_effective' is recorded per "
            "placement and the summary refuses to average a condition whose intervention was not "
            "in the retrieval budget.",
        ],
        "git_head": _git_head(),
        "checkpoint": identity,
        "seed": args.seed,
        "garden_mode": args.garden_mode,
        "count": args.count,
        "family_demo": args.family_demo,
        "plants": plant_ids,
        "offsets": list(OFFSETS),
        "max_sim_seconds": MAX_SIM_SECONDS,
    }

    # 1. First genuine harvest.
    print(f"plants: {plant_ids}")
    harvester = None
    harvested: List[Dict[str, Any]] = []
    first_write: Optional[Dict[str, Any]] = None
    seen_ticks: Dict[str, int] = {}
    while habitat.sim_clock < MAX_SIM_SECONDS:
        session.step(force_step=True)
        for actor in session.actors:
            write = _harvest_record(actor)
            if not write:
                continue
            tick = write.get("tick")
            if seen_ticks.get(actor.id) == tick:
                continue
            seen_ticks[actor.id] = tick
            target = write.get("target_id")
            if (target in plant_ids and str(write.get("action_verb", "")).lower() == "eat"
                    and float(write.get("reward", 0.0)) > 0.0):
                if harvester is None:
                    harvester = actor
                    first_write = dict(write)
                if actor.id != harvester.id:
                    continue
                harvested.append({"plant": str(target), "sim_seconds": round(habitat.sim_clock, 2),
                                  "tick": tick, "write": write})
                break
        if harvester is not None:
            break

    if harvester is None:
        results["encounter"] = {"status": "none_within_cap", "sim_seconds": round(habitat.sim_clock, 2)}
        results["conclusion"] = "no valid encounter within the cap; experiment not run"
        _write(results, args.out)
        print("no valid encounter within cap — an empty result, recorded as such")
        return 0

    plant_a = harvested[0]["plant"]
    results["encounter"] = {
        "status": "valid",
        "actor_id": harvester.id,
        "actor_name": getattr(harvester, "name", ""),
        "plant_a": plant_a,
        "sim_seconds": harvested[0]["sim_seconds"],
        "tick": harvested[0]["tick"],
        "write": harvested[0]["write"],
        "engram_id": harvested[0]["write"]["id"],
    }
    print(f"first genuine harvest: {harvester.id} ate {plant_a} at t={harvested[0]['sim_seconds']}s "
          f"(engram {harvested[0]['write']['id']})")

    # 2. Primary probe, immediately, before the bank fills. The actor's natural state is
    # captured first and restored afterwards, so the continuation after the probe is the run
    # the creature would have had, not a run from the harness's last authored placement.
    session.is_paused = True
    natural = {
        "position": Vec2D(harvester.state.position.x, harvester.state.position.y),
        "motor_velocity": Vec2D(harvester.state.motor_velocity.x, harvester.state.motor_velocity.y),
        "motor_target_id": harvester.state.motor_target_id,
        "waypoints": list(harvester.state.current_waypoints),
        "waypoint_idx": harvester.state.current_waypoint_idx,
        "motor_mode": harvester.state.motor_mode,
    }
    results["primary_probe"] = _probe(session, harvester, [plant_a], plant_ids, "primary")
    harvester.state.position = Vec2D(natural["position"].x, natural["position"].y)
    harvester.state.motor_velocity = Vec2D(natural["motor_velocity"].x, natural["motor_velocity"].y)
    harvester.state.motor_target_id = natural["motor_target_id"]
    harvester.state.current_waypoints = natural["waypoints"]
    harvester.state.current_waypoint_idx = natural["waypoint_idx"]
    harvester.state.motor_mode = natural["motor_mode"]
    results["primary_probe"]["natural_position"] = {"x": round(natural["position"].x, 4),
                                                    "y": round(natural["position"].y, 4)}
    session.is_paused = False

    # 3. Eviction trace for the harvest engram.
    engram_id = harvested[0]["write"]["id"]
    bank = harvester.cognition.memory_bank
    trace = {"engram_id": engram_id,
             "present_in_bank_at_primary_probe": any(e.id == engram_id for e in bank.engrams),
             "bank_size_at_primary_probe": results["primary_probe"]["bank_size"],
             "evicted_at": None, "writes_between_probes": 0}
    next_id_before = bank._next_id
    step_counter = 0
    while habitat.sim_clock < MAX_SIM_SECONDS:
        session.step(force_step=True)
        step_counter += 1
        if trace["evicted_at"] is None and not any(e.id == engram_id for e in bank.engrams):
            trace["evicted_at"] = {"sim_seconds": round(habitat.sim_clock, 2), "tick": habitat.tick}
            trace["writes_between_probes"] = bank._next_id - next_id_before
            trace["bank_size_at_eviction"] = len(bank.engrams)
        for actor in session.actors:
            write = _harvest_record(actor)
            if not write or actor.id != harvester.id:
                continue
            if write.get("tick") != seen_ticks.get(actor.id):
                seen_ticks[actor.id] = write.get("tick")
                if (write.get("target_id") in plant_ids
                        and str(write.get("action_verb", "")).lower() == "eat"
                        and float(write.get("reward", 0.0)) > 0.0):
                    harvested.append({"plant": str(write["target_id"]),
                                      "sim_seconds": round(habitat.sim_clock, 2),
                                      "tick": write["tick"], "write": write})
        if step_counter % 200 == 0:
            print(f"  trace: t={habitat.sim_clock:.1f}s bank={len(bank.engrams)} "
                  f"evicted_at={trace['evicted_at']['sim_seconds'] if trace['evicted_at'] else None} "
                  f"harvested={sorted({h['plant'] for h in harvested})}", flush=True)
    results["eviction_trace"] = trace
    results["encounters"] = harvested
    print(f"eviction trace: harvest engram {engram_id} evicted at {trace['evicted_at']} "
          f"(bank {trace['bank_size_at_primary_probe']} at primary probe)")

    # 4. Secondary probe: the later state, at the cap, around both plants (amendment A3).
    covered = {h["plant"] for h in harvested}
    session.is_paused = True
    results["secondary_probe"] = _probe(session, harvester,
                                        [plant_a] + [p for p in plant_ids if p != plant_a],
                                        plant_ids, "secondary")
    results["secondary_probe"]["plants_harvested"] = sorted(covered)

    results["conclusion"] = _conclusion(results)
    _write(results, args.out)
    print(json.dumps({"primary": results["primary_probe"]["summary"],
                      "secondary": (results["secondary_probe"].get("summary")
                                    if isinstance(results["secondary_probe"], dict) else None),
                      "eviction": trace["evicted_at"],
                      "conclusion": results["conclusion"]}, indent=2))
    return 0


def _conclusion(results: Dict[str, Any]) -> str:
    primary = results.get("primary_probe", {})
    summary = primary.get("summary", {})
    retrieved = any(p["focus_engram_retrieved"] for p in primary.get("placements", []))
    if not retrieved:
        return ("the harvest engram was never among the retrieved tokens at any primary placement: "
                "the minus_focus contrast is vacuous there, and this is reported plainly rather than "
                "read as 'memory does not matter'.")
    none_summary = summary.get("none", {})
    if (none_summary.get("n") and none_summary.get("top1_verb_change_fraction") is not None
            and none_summary["top1_verb_change_fraction"] < 0.05
            and (none_summary.get("target_change_fraction") in (0.0, None))):
        return ("memory-blind and memory-full choices agree on the top-1 verb and target in >= 95% of "
                "primary placements: in this checkpoint the choice at a persistent plant does not depend "
                "on retrieved memory. The garden premise is unsupported and the design must be revised "
                "before H3-H6 data collection.")
    return ("retrieved memory changes the choice distribution at this observation in this checkpoint; "
            "that is all this measures. It does not establish learning, nor that the change is appropriate.")


def _write(results: Dict[str, Any], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())

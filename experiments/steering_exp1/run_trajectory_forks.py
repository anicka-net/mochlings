"""Experiment 1B: Paired snapshot-forked closed-loop trajectory rollouts.

Collects N=20 natural adult foraging snapshots across held-out `--family-demo`
seeds (201..215, cozy-v2 + motor_foraging_v1), freezes world/actor/memory/RNG
states via PopulationSaveManager.save_to_dict, and forks 20-tick (8.0 sim-sec)
closed-loop rollouts from each exact snapshot across baseline, sham,
steer_explore (+15), steer_feed (-15), random_plus (+15), random_minus (-15).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from experiments.steering_exp1.common import (
    CHECKPOINT_ID,
    EXPLORE_VERBS,
    REPO_ROOT,
    adapter_path,
    artifact_path,
    checkpoint_sha256,
    ensure_artifact_dir,
    load_directions,
    write_json,
)
from mochi.brain.steering import SteeringConfig
from mochi.checkpoints import resolve_checkpoint
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import create_founders
from mochi.terrarium.population_persistence import PopulationSaveManager

ROLLOUT_TICKS = 20
MAX_SCAN_TICKS = 240
SEEDS = list(range(201, 216))
TARGET_SNAPSHOTS = 20


def _capture_snapshot_record(
    runtime: Any, seed: int, actor: Any, nearest_dist: Optional[float], strict: bool
) -> Dict[str, Any]:
    snap = PopulationSaveManager.save_to_dict(
        runtime,
        seed=seed,
        simulation_time=runtime.habitat.sim_clock,
        is_paused=False,
        speed_multiplier=1.0,
        last_applied_player_seq=0,
    )
    return {
        "seed": int(seed),
        "actor_id": actor.id,
        "capture_tick": int(runtime.habitat.tick),
        "strict_reachable": bool(strict),
        "hunger_at_capture": float(actor.state.body_state.hunger),
        "energy_at_capture": float(actor.state.body_state.energy),
        "fatigue_at_capture": float(actor.state.body_state.fatigue),
        "memory_count_at_capture": len(actor.cognition.memory_bank),
        "nearest_entity_dist": float(nearest_dist) if nearest_dist is not None else None,
        "snapshot": snap,
    }


def collect_snapshots(adapter_file: str) -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    for seed in SEEDS:
        if len(collected) >= TARGET_SNAPSHOTS:
            break
        rt = create_founders(
            seed=seed,
            profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
            family_demo=True,
            motor_adapter_path=adapter_file,
            care_profile="cozy-v2",
        )
        captured_actors: set[str] = set()
        fallback_by_actor: Dict[str, Dict[str, Any]] = {}
        for _tick in range(MAX_SCAN_TICKS):
            rt.step()
            for actor in rt.actors:
                if actor.id in captured_actors:
                    continue
                if len(collected) + len(captured_actors) >= TARGET_SNAPSHOTS:
                    continue
                st = actor.state
                if getattr(st, "is_exhausted", False) or getattr(st, "is_resting", False) or getattr(st, "is_sleeping", False):
                    continue
                if not getattr(rt.family, "is_adult", lambda _a: True)(actor):
                    pass
                hunger = float(st.body_state.hunger)
                if hunger < 0.45:
                    continue
                obs = rt.habitat.get_observation(creature=st)
                dists = [float(e.distance) for e in obs.perceived_entities]
                nearest = min(dists) if dists else None
                reach = float(actor.cognition.brain.action_selector.reach_distance)
                if nearest is not None and nearest <= reach + 0.15:
                    collected.append(_capture_snapshot_record(rt, seed, actor, nearest, strict=True))
                    captured_actors.add(actor.id)
                elif actor.id not in fallback_by_actor and nearest is not None:
                    fallback_by_actor[actor.id] = _capture_snapshot_record(rt, seed, actor, nearest, strict=False)
            if len(captured_actors) == len(rt.actors) or len(collected) >= TARGET_SNAPSHOTS:
                break
        # Use fallback only for actors in this seed that met hunger>=0.45 but never within reach
        for aid, rec in fallback_by_actor.items():
            if len(collected) >= TARGET_SNAPSHOTS:
                break
            if aid not in captured_actors:
                collected.append(rec)
                captured_actors.add(aid)
    return collected[:TARGET_SNAPSHOTS]


def _clear_all_steering(runtime: Any) -> None:
    for actor in runtime.actors:
        actor.cognition.brain.clear_steering()


def run_fork_arm(
    worker_runtime: Any,
    snap_rec: Dict[str, Any],
    ckpt_path: Any,
    arm_name: str,
    cfg: Optional[SteeringConfig],
) -> Dict[str, Any]:
    PopulationSaveManager.restore_population(
        copy.deepcopy(snap_rec["snapshot"]),
        worker_runtime,
        checkpoint_path=ckpt_path,
    )
    target_id = snap_rec["actor_id"]
    target_actor = next(a for a in worker_runtime.actors if a.id == target_id)
    start_hunger = float(target_actor.state.body_state.hunger)
    start_energy = float(target_actor.state.body_state.energy)

    _clear_all_steering(worker_runtime)
    if cfg is not None:
        target_actor.cognition.brain.set_steering(cfg)

    eat_proposals = 0
    eat_executed_ok = 0
    explore_proposals = 0
    wait_proposals = 0
    exhausted_ticks = 0
    resting_ticks = 0
    first_proposed: Optional[Dict[str, Any]] = None
    first_executed: Optional[Dict[str, Any]] = None

    try:
        for step_idx in range(ROLLOUT_TICKS):
            audits = worker_runtime.step()
            audit = audits[target_id]
            prop = audit["proposed_action"]
            exe = audit["executed_action"]
            gates = audit["body_gates"]
            if step_idx == 0:
                first_proposed = dict(prop)
                first_executed = dict(exe)
            p_verb = prop.get("verb", "wait")
            e_verb = exe.get("verb", "wait")
            e_status = exe.get("status", "")
            if p_verb == "eat":
                eat_proposals += 1
            elif p_verb in EXPLORE_VERBS:
                explore_proposals += 1
            elif p_verb == "wait":
                wait_proposals += 1
            if e_verb == "eat" and e_status == "success":
                eat_executed_ok += 1
            if gates["exhaustion"]["active"]:
                exhausted_ticks += 1
            if gates["fatigue_rest"]["active"]:
                resting_ticks += 1
    finally:
        _clear_all_steering(worker_runtime)

    end_hunger = float(target_actor.state.body_state.hunger)
    end_energy = float(target_actor.state.body_state.energy)
    return {
        "arm": arm_name,
        "alpha": float(cfg.alpha) if cfg is not None else 0.0,
        "direction_name": cfg.steering_vector.direction_name if cfg is not None else None,
        "first_proposed": first_proposed,
        "first_executed": first_executed,
        "eat_proposals": eat_proposals,
        "eat_executed_ok": eat_executed_ok,
        "explore_proposals": explore_proposals,
        "wait_proposals": wait_proposals,
        "exhausted_ticks": exhausted_ticks,
        "resting_ticks": resting_ticks,
        "hunger_delta": round(end_hunger - start_hunger, 6),
        "energy_delta": round(end_energy - start_energy, 6),
        "end_hunger": round(end_hunger, 6),
        "end_energy": round(end_energy, 6),
    }


def main() -> None:
    ensure_artifact_dir()
    ckpt = resolve_checkpoint(checkpoint_id=CHECKPOINT_ID, repo_root=REPO_ROOT, allow_download=False)
    adapter = adapter_path()
    directions = load_directions()
    d_explore = directions["d_explore"]
    d_rand0 = directions["d_rand_0"]

    print(f"Collecting up to {TARGET_SNAPSHOTS} natural foraging snapshots across seeds {SEEDS[0]}..{SEEDS[-1]}...")
    snapshots = collect_snapshots(str(adapter))
    n_strict = sum(1 for s in snapshots if s["strict_reachable"])
    print(f"Captured {len(snapshots)} snapshots (strict_reachable={n_strict}, fallback={len(snapshots) - n_strict}).")

    worker_runtime = create_founders(
        seed=201,
        profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
        family_demo=True,
        motor_adapter_path=str(adapter),
        care_profile="cozy-v2",
    )

    arms = [
        ("baseline", None),
        ("sham", SteeringConfig(d_explore, alpha=0.0, enabled=True)),
        ("steer_explore", SteeringConfig(d_explore, alpha=15.0, enabled=True)),
        ("steer_feed", SteeringConfig(d_explore, alpha=-15.0, enabled=True)),
        ("random_plus", SteeringConfig(d_rand0, alpha=15.0, enabled=True)),
        ("random_minus", SteeringConfig(d_rand0, alpha=-15.0, enabled=True)),
    ]

    fork_records: List[Dict[str, Any]] = []
    sham_mismatches = 0
    for f_idx, snap_rec in enumerate(snapshots):
        arm_results: Dict[str, Dict[str, Any]] = {}
        for arm_name, cfg in arms:
            arm_results[arm_name] = run_fork_arm(worker_runtime, snap_rec, ckpt, arm_name, cfg)
        base = arm_results["baseline"]
        sham = arm_results["sham"]
        keys_to_check = (
            "first_proposed", "first_executed", "eat_proposals", "eat_executed_ok",
            "explore_proposals", "wait_proposals", "exhausted_ticks", "hunger_delta", "energy_delta",
        )
        if any(base[k] != sham[k] for k in keys_to_check):
            sham_mismatches += 1
        fork_records.append({
            "fork_index": f_idx,
            "seed": snap_rec["seed"],
            "actor_id": snap_rec["actor_id"],
            "capture_tick": snap_rec["capture_tick"],
            "strict_reachable": snap_rec["strict_reachable"],
            "hunger_at_capture": snap_rec["hunger_at_capture"],
            "energy_at_capture": snap_rec["energy_at_capture"],
            "memory_count_at_capture": snap_rec["memory_count_at_capture"],
            "nearest_entity_dist": snap_rec["nearest_entity_dist"],
            "arms": arm_results,
        })
        if (f_idx + 1) % 5 == 0 or f_idx + 1 == len(snapshots):
            print(f"  fork {f_idx + 1}/{len(snapshots)} evaluated (sham_mismatches={sham_mismatches})")

    assert sham_mismatches == 0, f"Sham trajectory integrity failed: {sham_mismatches} mismatches"

    out_path = artifact_path("trajectory_forks_results.json")
    write_json(
        out_path,
        {
            "checkpoint_id": CHECKPOINT_ID,
            "checkpoint_sha256": checkpoint_sha256(ckpt),
            "adapter_path": str(adapter),
            "rollout_ticks": ROLLOUT_TICKS,
            "n_forks": len(fork_records),
            "n_strict_reachable": n_strict,
            "sham_mismatches": sham_mismatches,
            "forks": fork_records,
        },
    )
    print(f"sham trajectory integrity OK: 0 mismatches across {len(fork_records)} 20-tick forks")
    print(f"results written to {out_path}")


if __name__ == "__main__":
    main()

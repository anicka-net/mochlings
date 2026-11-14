"""Paired single-decision counterfactual battery (held-out eval split, N=48).

CPU-only, offline. Loads the live brain + adapter and the steering directions
derived by ``derive_direction`` (``d_explore``, ``d_explore_block4``,
``d_rand_0..4``), builds 48 held-out observations strictly from ``EVAL_CUES``
(8 cues x 3 distance configs x 2 memory states), and evaluates every arm with
matched per-observation selector seeds so ``exploration_fired`` is identical
across arms.

Records ``get_action_probabilities`` AND ``decide`` plus full pipeline
telemetry per ``(arm, obs)`` into ``artifacts/single_decision_results.json``.
Asserts the sham arm (alpha=0.0) matches baseline bit-identically.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from experiments.steering_exp1.common import (
    CHECKPOINT_ID,
    DEFAULT_ANCESTOR,
    EVAL_CUES,
    artifact_path,
    checkpoint_sha256,
    ensure_artifact_dir,
    fresh_memory_bank,
    load_directions,
    load_live_brain_and_adapter,
    make_entity_slot,
    make_observation,
    write_json,
)
from mochi.brain.steering import SteeringConfig

N_OBS = 48
EVAL_DISTANCES = (0.45, 0.85, 1.80)  # 0.45/0.85 reachable (EAT valid), 1.80 distant
SELECTOR_SEED_BASE = 5000
HUNGERS = (0.40, 0.65)
CURIOSITIES = (0.35, 0.70)
ACTORS = (("mochi-1", 101), ("mochi-2", 102))


def build_eval_observations() -> List[Dict[str, Any]]:
    """48 held-out observations: 8 eval cues x 3 distances x 2 memory states."""
    out: List[Dict[str, Any]] = []
    for idx in range(N_OBS):
        cue_idx = idx // 6
        dist_cfg = (idx // 2) % 3
        memory_on = bool(idx % 2)
        swapped = (idx % 4) >= 2
        hunger = HUNGERS[0] if (idx % 8) < 4 else HUNGERS[1]
        curiosity = CURIOSITIES[0] if (idx % 16) < 8 else CURIOSITIES[1]
        actor_id, actor_seed = ACTORS[0] if (idx % 32) < 16 else ACTORS[1]

        dist = EVAL_DISTANCES[dist_cfg]
        shape_a, color_a = EVAL_CUES[cue_idx]
        shape_b, color_b = EVAL_CUES[(cue_idx + 3) % len(EVAL_CUES)]
        e0 = make_entity_slot(f"eval{idx}_e0", shape_a, color_a, dist)
        e1 = make_entity_slot(f"eval{idx}_e1", shape_b, color_b, dist)
        entities = [e1, e0] if swapped else [e0, e1]
        obs = make_observation(entities, hunger=hunger, curiosity=curiosity)
        out.append(
            {
                "index": idx,
                "cue_idx": cue_idx,
                "cues": [[e.shape.name, e.color.name] for e in entities],
                "distance": dist,
                "dist_cfg": dist_cfg,
                "reachable_eat": dist <= 1.0,
                "memory_on": memory_on,
                "swapped": swapped,
                "hunger": hunger,
                "curiosity": curiosity,
                "actor_id": actor_id,
                "actor_seed": actor_seed,
                "selector_seed": SELECTOR_SEED_BASE + idx,
                "memory_target": entities[0],
                "obs": obs,
            }
        )
    return out


def build_arms(directions: Dict[str, Any]) -> List[Tuple[str, Optional[SteeringConfig], bool]]:
    """(arm_name, steering config or None, motor_adapter_on)."""
    d_explore = directions["d_explore"]
    d_block4 = directions["d_explore_block4"]
    arms: List[Tuple[str, Optional[SteeringConfig], bool]] = [
        ("baseline", None, True),
        ("sham", SteeringConfig(d_explore, alpha=0.0), True),
    ]
    for a in (5.0, 10.0, 15.0):
        arms.append((f"steer_p{int(a)}", SteeringConfig(d_explore, alpha=a), True))
        arms.append((f"steer_m{int(a)}", SteeringConfig(d_explore, alpha=-a), True))
    arms.append(("block4_p15", SteeringConfig(d_block4, alpha=15.0), True))
    arms.append(("block4_m15", SteeringConfig(d_block4, alpha=-15.0), True))
    for k in range(5):
        arms.append((f"rand_{k}_p15", SteeringConfig(directions[f"d_rand_{k}"], alpha=15.0), True))
        arms.append((f"rand_{k}_m15", SteeringConfig(directions[f"d_rand_{k}"], alpha=-15.0), True))
    arms.append(("adapter_off_baseline", None, False))
    arms.append(("adapter_off_p15", SteeringConfig(d_explore, alpha=15.0), False))
    arms.append(("adapter_off_m15", SteeringConfig(d_explore, alpha=-15.0), False))
    arms.append(("adapter_off_rand0_p15", SteeringConfig(directions["d_rand_0"], alpha=15.0), False))
    arms.append(("adapter_off_rand0_m15", SteeringConfig(directions["d_rand_0"], alpha=-15.0), False))
    return arms


def _logit_diff(a: Dict[str, Any], b: Dict[str, Any], key: str) -> float:
    da, db = a.get(key), b.get(key)
    if da is None or db is None:
        return 0.0
    if isinstance(da, dict) and isinstance(db, dict):
        keys = set(da) | set(db)
        return max((abs(float(da.get(k, 0.0)) - float(db.get(k, 0.0))) for k in keys), default=0.0)
    if isinstance(da, list) and isinstance(db, list):
        return max((abs(float(x) - float(y)) for x, y in zip(da, db)), default=0.0)
    return 0.0


def main() -> None:
    brain, ckpt, adapter = load_live_brain_and_adapter()
    ckpt_sha = checkpoint_sha256(ckpt)
    directions = load_directions()
    ensure_artifact_dir()
    arms = build_arms(directions)
    observations = build_eval_observations()
    n_reachable = sum(1 for o in observations if o["reachable_eat"])
    print(f"brain sha256={ckpt_sha[:16]}... | arms={len(arms)} | obs={len(observations)} "
          f"(reachable={n_reachable}, distant={len(observations) - n_reachable})")

    brain.record_pipeline_telemetry = True
    records: List[Dict[str, Any]] = []
    for entry in observations:
        idx = entry["index"]
        obs = entry["obs"]
        selector_seed = entry["selector_seed"]
        for arm_name, cfg, adapter_on in arms:
            brain.context.clear()
            brain.attach_memory_bank(
                fresh_memory_bank(entry["memory_on"], obs, entry["memory_target"])
            )
            brain.action_selector.rng.seed(selector_seed)
            if cfg is None:
                brain.clear_steering()
            else:
                brain.set_steering(cfg)
            prev_enabled = brain.motor_adapter.enabled.clone()
            if not adapter_on:
                brain.motor_adapter.enabled.fill_(False)
            try:
                probs = brain.get_action_probabilities(obs)
                probs_telemetry = brain.get_last_pipeline_telemetry()
                brain.action_selector.rng.seed(selector_seed)  # match exploration_fired across arms
                action = brain.decide(obs)
                decide_telemetry = brain.get_last_pipeline_telemetry()
                selection = brain.get_last_selection_telemetry()
            finally:
                brain.motor_adapter.enabled.copy_(prev_enabled)
                brain.clear_steering()
            records.append(
                {
                    "obs_index": idx,
                    "arm": arm_name,
                    "adapter_on": adapter_on,
                    "selector_seed": selector_seed,
                    "alpha": float(cfg.alpha) if cfg is not None else 0.0,
                    "direction_name": (
                        cfg.steering_vector.direction_name if cfg is not None else None
                    ),
                    "steering_sha256": (
                        cfg.steering_vector.sha256 if cfg is not None else None
                    ),
                    "probabilities": probs,
                    "probabilities_telemetry": probs_telemetry,
                    "decided_action": action.to_dict(),
                    "selection_telemetry": selection,
                    "decide_telemetry": decide_telemetry,
                }
            )
        if (idx + 1) % 8 == 0:
            print(f"  obs {idx + 1}/{len(observations)} done ({len(records)} records)")

    # Sham integrity: sham (alpha=0.0) must be bit-identical to baseline.
    by_key = {(r["obs_index"], r["arm"]): r for r in records}
    max_abs_logit_diff = 0.0
    action_mismatches = 0
    for entry in observations:
        idx = entry["index"]
        base = by_key[(idx, "baseline")]
        sham = by_key[(idx, "sham")]
        for tel_key in ("probabilities_telemetry", "decide_telemetry"):
            for logit_key in ("base_verb_logits", "post_adapter_verb_logits",
                              "base_target_logits", "post_adapter_target_logits"):
                max_abs_logit_diff = max(
                    max_abs_logit_diff,
                    _logit_diff(sham[tel_key] or {}, base[tel_key] or {}, logit_key),
                )
        if sham["decided_action"] != base["decided_action"]:
            action_mismatches += 1
    assert max_abs_logit_diff == 0.0, (
        f"sham != baseline: max_abs_logit_diff={max_abs_logit_diff}"
    )
    assert action_mismatches == 0, f"sham action mismatches: {action_mismatches}"
    print(f"sham integrity OK: max_abs_logit_diff == 0.0 across all {len(observations)} obs, "
          f"0 action mismatches")

    payload = {
        "checkpoint_id": CHECKPOINT_ID,
        "checkpoint_sha256": ckpt_sha,
        "ancestor_model": DEFAULT_ANCESTOR,
        "adapter_path": str(adapter),
        "n_observations": len(observations),
        "n_reachable": n_reachable,
        "n_distant": len(observations) - n_reachable,
        "selector_seed_base": SELECTOR_SEED_BASE,
        "arms": [
            {"name": name, "adapter_on": adapter_on,
             "alpha": float(cfg.alpha) if cfg is not None else 0.0,
             "direction_name": cfg.steering_vector.direction_name if cfg is not None else None,
             "steering_sha256": cfg.steering_vector.sha256 if cfg is not None else None}
            for name, cfg, adapter_on in arms
        ],
        "observations": [
            {k: v for k, v in e.items() if k not in ("obs", "memory_target")}
            for e in observations
        ],
        "sham_integrity": {
            "max_abs_logit_diff": max_abs_logit_diff,
            "action_mismatches": action_mismatches,
            "n_observations": len(observations),
        },
        "records": records,
    }
    out_path = artifact_path("single_decision_results.json")
    write_json(out_path, payload)
    print(f"results written to {out_path} ({len(records)} records)")


if __name__ == "__main__":
    main()

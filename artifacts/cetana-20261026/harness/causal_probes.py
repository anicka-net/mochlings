"""Causal probes for the cetanā study (protocol §6).

Each probe is either a *frozen-snapshot* probe (the same observation is scored
under an intervention; the controller, its weights and its inputs are otherwise
identical) or a *trajectory* probe (a full re-run with one layer changed). The two
are reported separately and never mixed into a single claim.

Usage:
    python causal_probes.py 50 51 52
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import metrics  # noqa: E402

DECISIONS = 200
SAMPLE_EVERY = 10
PROBE_ACTORS = 3


def slot_mapping(brain, observation) -> list:
    batch = brain.encoder.encode([observation])
    return list(batch.slot_to_entity_id[0])


def distribution_over_ids(result: dict, slots: list) -> dict[str, float]:
    """Aggregate slot probabilities by entity id (slot 0 is the null target)."""
    probs = result["target_probabilities"]
    out: dict[str, float] = {}
    for index, probability in enumerate(probs):
        if index == 0:
            out["<null>"] = out.get("<null>", 0.0) + float(probability)
            continue
        if index - 1 < len(slots) and slots[index - 1] is not None:
            target = slots[index - 1]
            out[target] = out.get(target, 0.0) + float(probability)
    return out


def kl_divergence(first: dict[str, float], second: dict[str, float]) -> float:
    """KL(first || second) with a floor on the reference probability (nats)."""
    total = 0.0
    for key in set(first) | set(second):
        p = float(first.get(key, 0.0))
        q = float(second.get(key, 0.0))
        if p > 0:
            total += p * math.log(p / max(q, 1e-12))
    return max(0.0, total)


def top_target(distribution: dict[str, float]) -> str | None:
    if not distribution:
        return None
    candidates = {k: v for k, v in distribution.items() if k != "<null>"}
    if not candidates:
        return "<null>"
    return max(candidates.items(), key=lambda item: item[1])[0]


def capture_and_probe(seed: int, actor_limit: int = PROBE_ACTORS) -> dict:
    """Re-run one seed, freezing and scoring each sampled observation in place.

    The probe runs *at* the sampled decision, against the brain state the organism
    actually had at that moment (memory bank included), rather than afterwards. The
    scoring path is read-only (`get_action_probabilities` consumes no RNG and
    retrieves memory with `reinforce=False`), and the integrity check below proves
    the trajectory was not disturbed: the recorded proposal stream must be identical
    to the stored trajectory artefact for this seed.
    """
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    birth = common.prepare_family(session)
    actors = [a.id for a in session.actors][:actor_limit]
    brains = {a.id: a.cognition.brain for a in session.actors}
    frames: dict[str, list[dict]] = {actor: [] for actor in actors}
    stream: dict[str, list[tuple]] = {actor: [] for actor in actors}
    for index in range(DECISIONS):
        session.step(force_step=True)
        audits = session.runtime.last_step_audits
        for actor in actors:
            if actor not in audits:
                continue
            audit = audits[actor]
            stream[actor].append((audit["proposed_action"]["verb"],
                                  audit["proposed_action"]["target_id"],
                                  audit["executed_action"]["status"]))
            if index % SAMPLE_EVERY == 0:
                frames[actor].append({
                    "index": index,
                    "observation": audit["observation"],
                    "proposed": audit["proposed_action"],
                    "probe": probe_frame(brains[actor], audit["observation"]),
                })
    stored = json.loads(
        (common.ARTIFACT_DIR / "trajectories" / f"seed-{seed}.json").read_text())
    integrity = {}
    for actor in actors:
        expected = [(r["pv"], r["pt"], r["st"]) for r in stored["streams"][actor]]
        integrity[actor] = {"stream_identical": expected == stream[actor],
                            "proposals_checked": len(stream[actor])}
    return {"seed": seed, "birth": birth, "actors": actors, "frames": frames,
            "probe_integrity": integrity,
            "checkpoint": session.actors[0].cognition.brain.checkpoint_identity}


def probe_frame(brain, observation_dict: dict) -> dict:
    """Run every frozen-snapshot probe against one frozen observation."""
    from mochi.perception.observation import Observation

    observation = Observation.from_dict(observation_dict)
    slots = slot_mapping(brain, observation)

    baseline = distribution_over_ids(brain.get_action_probabilities(observation), slots)
    baseline_repeat = distribution_over_ids(
        brain.get_action_probabilities(observation), slots)

    # 2. memory ablation
    memory_off = distribution_over_ids(
        brain.get_action_probabilities(observation, memory_mode="none"), slots)

    # 3. rolling-context ablation, with a positive control proving the path exists
    token_backup = list(brain.context.token_ids)
    brain.context.clear()
    context_off = distribution_over_ids(brain.get_action_probabilities(observation), slots)
    brain.context.token_ids = [101, 102, 103]
    context_injected = distribution_over_ids(
        brain.get_action_probabilities(observation), slots)
    brain.context.token_ids = token_backup
    context_restored = distribution_over_ids(
        brain.get_action_probabilities(observation), slots)

    # 4. cue counterfactual: swap the observable cues of the two most-favoured ids
    ranking = sorted(((k, v) for k, v in baseline.items() if k != "<null>"),
                     key=lambda item: -item[1])
    cue_swap = None
    if len(ranking) >= 2:
        first_id, second_id = ranking[0][0], ranking[1][0]
        first_entity = next((e for e in observation.perceived_entities
                             if e.id == first_id), None)
        second_entity = next((e for e in observation.perceived_entities
                              if e.id == second_id), None)
        if first_entity is not None and second_entity is not None:
            modified = dataclasses.replace(
                observation,
                perceived_entities=[
                    dataclasses.replace(e, shape=second_entity.shape,
                                        color=second_entity.color)
                    if e.id == first_id else
                    dataclasses.replace(e, shape=first_entity.shape,
                                        color=first_entity.color)
                    if e.id == second_id else e
                    for e in observation.perceived_entities],
            )
            swapped = distribution_over_ids(
                brain.get_action_probabilities(modified), slots)
            cue_swap = {
                "swapped_ids": [first_id, second_id],
                "before": {"first": baseline.get(first_id, 0.0),
                           "second": baseline.get(second_id, 0.0)},
                "after": {"first": swapped.get(first_id, 0.0),
                          "second": swapped.get(second_id, 0.0)},
                "kl": kl_divergence(baseline, swapped),
                "top_before": top_target(baseline),
                "top_after": top_target(swapped),
                "mass_moved_with_cue": bool(
                    swapped.get(second_id, 0.0) > baseline.get(second_id, 0.0)),
            }

    # 5. drive perturbation
    drive_results = {}
    for label, energy, hunger in (("starving", 0.02, 0.98),
                                  ("sated", 0.98, 0.02)):
        modified = dataclasses.replace(
            observation,
            body_state=dataclasses.replace(observation.body_state,
                                           energy=energy, hunger=hunger),
        )
        perturbed = distribution_over_ids(
            brain.get_action_probabilities(modified), slots)
        drive_results[label] = {
            "kl": kl_divergence(baseline, perturbed),
            "top_before": top_target(baseline),
            "top_after": top_target(perturbed),
            "changed": top_target(baseline) != top_target(perturbed),
        }

    return {
        "deterministic": baseline == baseline_repeat,
        "baseline_top": top_target(baseline),
        "baseline_distribution": {k: round(v, 5) for k, v in baseline.items()},
        "memory": {"kl": kl_divergence(baseline, memory_off),
                   "changed": top_target(baseline) != top_target(memory_off)},
        "context": {
            "tokens_before": len(token_backup),
            "kl_ablated": kl_divergence(baseline, context_off),
            "changed_ablated": top_target(baseline) != top_target(context_off),
            "positive_control_kl": kl_divergence(baseline, context_injected),
            "positive_control_changed": top_target(baseline) != top_target(context_injected),
            "restored_exactly": context_restored == baseline,
        },
        "cue_counterfactual": cue_swap,
        "drive": drive_results,
    }


def trajectory_probe(seed: int) -> dict:
    """Selector ablation: the same seed with bounded exploration disabled."""
    baseline = json.loads(
        (common.ARTIFACT_DIR / "trajectories" / f"seed-{seed}.json").read_text())
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    for actor in session.actors:
        selector = actor.cognition.brain.action_selector
        selector.p_max = 0.0
        selector.p_base = 0.0
        selector.w_curiosity = 0.0
        selector.w_hunger = 0.0
    common.prepare_family(session)
    actors = [a.id for a in session.actors]
    records = common.collect(session, DECISIONS, actors)
    import analyze  # local import: analyze imports metrics/common only

    def full_record(row: dict) -> dict:
        return {
            "tick": row["tick"],
            "proposed_verb": row["proposed_verb"],
            "proposed_target": row["proposed_target"],
            "executed_verb": row["executed_verb"],
            "executed_target": row["executed_target"],
            "status": row["status"],
            "source": row["source"],
            "entity_count": row["entity_count"],
            "body_gate": row["body_gate"],
            "explore": row["exploration_fired"],
            "position": {"x": round(float(row["position"].get("x", 0.0)), 3),
                         "y": round(float(row["position"].get("y", 0.0)), 3)},
            "pt_cue": next((f"{e['shape']}/{e['color']}" for e in row["entities"]
                            if e["id"] == row["proposed_target"]), None),
            "entities": [{"id": e["id"], "distance": e["distance"]}
                         for e in row["entities"]],
        }

    comparison = {}
    for actor in actors:
        base_stream = baseline["streams"][actor]
        base_records = metrics.exclude_warmup_and_overrides(
            analyze.to_records(base_stream), analyze.WARMUP)
        probe_records = metrics.exclude_warmup_and_overrides(
            [full_record(r) for r in records[actor]], analyze.WARMUP)
        base_targets = [r["proposed_target"] for r in base_records]
        probe_targets = [r["proposed_target"] for r in probe_records]
        same = sum(1 for a, b in zip(base_targets, probe_targets) if a == b)
        comparison[actor] = {
            "baseline": {"mean_run": metrics.mean_run_length(base_records),
                         "exploration_fired": sum(1 for r in base_records if r["explore"]),
                         "switch_after_failure": metrics.switch_rate_after(
                             base_records, metrics.FAILURE_STATUSES)},
            "no_exploration": {"mean_run": metrics.mean_run_length(probe_records),
                               "exploration_fired_expected": 0,
                               "switch_after_failure": metrics.switch_rate_after(
                                   probe_records, metrics.FAILURE_STATUSES)},
            "proposals_same_rate": same / len(base_targets) if base_targets else None,
            "proposals_identical": base_targets == probe_targets,
        }
    return {"seed": seed, "actors": comparison}


def main() -> None:
    seeds = [int(arg) for arg in sys.argv[1:]]
    if not seeds:
        raise SystemExit("give at least one seed")
    output = {"protocol": "docs/CETANA-PROTOCOL-20261026.md",
              "sample_every": SAMPLE_EVERY, "seeds": {}}
    for seed in seeds:
        captured = capture_and_probe(seed)
        trajectory = trajectory_probe(seed)
        frame_results = captured["frames"]
        output["seeds"][str(seed)] = {
            "checkpoint": captured["checkpoint"],
            "probe_integrity": captured["probe_integrity"],
            "frames": frame_results,
            "trajectory_probe": trajectory,
        }
        summary = summarize_seed(frame_results, trajectory)
        summary["probe_integrity"] = captured["probe_integrity"]
        output["seeds"][str(seed)]["summary"] = summary
        print(json.dumps({str(seed): summary}, indent=1))
    common.write_json(common.ARTIFACT_DIR / "causal-probes.json", output)


def summarize_seed(frame_results: dict, trajectory: dict) -> dict:
    frames = [frame["probe"] for actor_frames in frame_results.values()
              for frame in actor_frames]
    cue_frames = [probe["cue_counterfactual"] for probe in frames
                  if probe["cue_counterfactual"] is not None]
    memory_changed = sum(1 for probe in frames if probe["memory"]["changed"])
    context_changed = sum(1 for probe in frames if probe["context"]["changed_ablated"])
    drive_changed = {
        label: sum(1 for probe in frames if probe["drive"][label]["changed"])
        for label in ("starving", "sated")
    }
    return {
        "frames": len(frames),
        "deterministic_all": all(probe["deterministic"] for probe in frames),
        "memory_kl_mean": round(sum(p["memory"]["kl"] for p in frames) / max(1, len(frames)), 5),
        "memory_argmax_changed": memory_changed,
        "context_tokens_observed": sorted({p["context"]["tokens_before"] for p in frames}),
        "context_ablation_kl_mean": round(
            sum(p["context"]["kl_ablated"] for p in frames) / max(1, len(frames)), 5),
        "context_argmax_changed": context_changed,
        "context_positive_control_kl_mean": round(
            sum(p["context"]["positive_control_kl"] for p in frames) / max(1, len(frames)), 5),
        "context_positive_control_changed": sum(
            1 for p in frames if p["context"]["positive_control_changed"]),
        "context_restored_exactly_all": all(p["context"]["restored_exactly"] for p in frames),
        "cue_swap_frames": len(cue_frames),
        "cue_swap_kl_mean": round(
            sum(c["kl"] for c in cue_frames) / max(1, len(cue_frames)), 5),
        "cue_swap_argmax_changed": sum(
            1 for c in cue_frames if c["top_before"] != c["top_after"]),
        "cue_swap_mass_followed_cue": sum(
            1 for c in cue_frames if c["mass_moved_with_cue"]),
        "drive_argmax_changed": drive_changed,
        "trajectory_probe": {
            actor: {
                "proposals_identical": detail["proposals_identical"],
                "proposals_same_rate": round(detail["proposals_same_rate"], 3),
                "baseline_mean_run": round(detail["baseline"]["mean_run"], 3),
                "no_exploration_mean_run": round(detail["no_exploration"]["mean_run"], 3),
                "baseline_exploration_fired": detail["baseline"]["exploration_fired"],
                "baseline_switch_after_failure": round(
                    detail["baseline"]["switch_after_failure"]["rate"], 3),
                "no_exploration_switch_after_failure": round(
                    detail["no_exploration"]["switch_after_failure"]["rate"], 3),
            } for actor, detail in trajectory["actors"].items()
        },
    }


if __name__ == "__main__":
    main()

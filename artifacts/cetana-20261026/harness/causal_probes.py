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
                    "probe": probe_frame(brains[actor], audit["observation"],
                                         audit["model_inputs"]),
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


KL_FLOOR = 5e-5   # half of the 4-decimal quantization step used by
                  # `get_action_probabilities`, i.e. the midpoint of the interval a
                  # rounded zero stands for.


def quantized_kl(first: dict[str, float], second: dict[str, float],
                 floor: float = KL_FLOOR) -> float:
    """KL over the QUANTIZED distributions actually returned by the brain.

    `MochiCausalBrain.get_action_probabilities` rounds every target probability to
    four decimals, so a "zero" in that dict means "below 0.00005". A naive KL with a
    1e-12 floor therefore measures the floor, not the model, and can inflate the
    result by orders of magnitude. This function uses the quantization midpoint as
    the floor and the result is labelled a quantized approximation everywhere it is
    reported. The discrete metrics (selected action changes) are the primary evidence.
    """
    total = 0.0
    for key in set(first) | set(second):
        p = max(float(first.get(key, 0.0)), floor)
        q = max(float(second.get(key, 0.0)), floor)
        total += p * math.log(p / q)
    return max(0.0, total)


def replay_memories(brain, audit_inputs: dict) -> dict:
    """Fetch the engrams the brain actually retrieved on the audited decision.

    Probing happens after `session.step()` has already written that decision's
    experience engram, so a plain `memory_mode=full` baseline would retrieve one
    engram more than the recorded proposal saw. To keep every scoring path on the
    same memory set, the audited retrieval list is replayed explicitly.
    """
    audited_ids = [m.get("id") for m in (audit_inputs.get("memories_retrieved") or [])]
    bank = getattr(brain, "memory_bank", None)
    engrams = []
    missing = []
    for memory_id in audited_ids:
        match = next((e for e in getattr(bank, "engrams", []) if e.id == memory_id), None)
        if match is None:
            missing.append(memory_id)
        else:
            engrams.append(match)
    return {"audited_ids": audited_ids, "replayed": len(engrams), "missing": missing,
            "bank_size": len(bank) if bank is not None else 0}


def probe_frame(brain, observation_dict: dict, audit_inputs: dict) -> dict:
    """Run every frozen-snapshot probe against one frozen observation.

    Scoring always passes the audited pre-decision memory set explicitly, so the
    memory-on baseline is the same memory the recorded proposal saw. The primary
    outcome measure is the SELECTED (verb, target) — the proposal the selector emits
    after validity masking — not the raw pointer argmax, which is reported separately
    as a neural-input effect.
    """
    from mochi.perception.observation import Observation

    observation = Observation.from_dict(observation_dict)
    slots = slot_mapping(brain, observation)
    memory_info = replay_memories(brain, audit_inputs)
    # Replay in RETRIEVAL-RANK order, the order the acting controller consumed. The
    # bank's own insertion order happens to contain the same members but a different
    # sequence, so filtering the bank reconstructs a different input than the recorded
    # proposal saw. An earlier version did exactly that.
    bank = getattr(brain, "memory_bank", None)
    by_id = {engram.id: engram for engram in getattr(bank, "engrams", [])}
    replayed = [by_id[memory_id] for memory_id in memory_info["audited_ids"]
                if memory_id in by_id]
    assert [e.id for e in replayed] == [i for i in memory_info["audited_ids"]
                                        if i in by_id]

    def score(obs=None, **kwargs):
        target = observation if obs is None else obs
        return brain.get_action_probabilities(target, explicit_memories=replayed, **kwargs)

    def selection(result):
        return (result.get("selected_verb"), result.get("selected_target_id"))

    baseline_result = score(memory_mode="full")
    baseline = distribution_over_ids(baseline_result, slots)
    repeat = distribution_over_ids(score(memory_mode="full"), slots)

    # 2. memory ablation (both neural prefix and external gating off)
    memory_off_result = score(memory_mode="none")
    memory_off = distribution_over_ids(memory_off_result, slots)

    # 3. rolling-context ablation, with a positive control proving the path exists
    token_backup = list(brain.context.token_ids)
    brain.context.clear()
    context_off_result = score(memory_mode="full")
    context_off = distribution_over_ids(context_off_result, slots)
    brain.context.token_ids = [101, 102, 103]
    context_injected_result = score(memory_mode="full")
    context_injected = distribution_over_ids(context_injected_result, slots)
    brain.context.token_ids = token_backup
    context_restored = distribution_over_ids(score(memory_mode="full"), slots)

    def compare(result, distribution) -> dict:
        return {
            "kl_quantized": quantized_kl(baseline, distribution),
            "selected_changed": selection(result) != selection(baseline_result),
            "raw_pointer_argmax_changed":
                top_target(distribution) != top_target(baseline),
        }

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
            swapped_result = score(obs=modified, memory_mode="full")
            swapped = distribution_over_ids(swapped_result, slots)
            cue_swap = {
                "swapped_ids": [first_id, second_id],
                "before": {"first": baseline.get(first_id, 0.0),
                           "second": baseline.get(second_id, 0.0)},
                "after": {"first": swapped.get(first_id, 0.0),
                          "second": swapped.get(second_id, 0.0)},
                "kl_quantized": quantized_kl(baseline, swapped),
                "selected_before": selection(baseline_result),
                "selected_after": selection(swapped_result),
                "selected_changed": selection(swapped_result) != selection(baseline_result),
                # Identity of the raw-argmax target, measured where both full
                # distributions exist. Comparing the two maximum probabilities
                # (previous version) counts a confidence change as an identity change.
                "raw_argmax_changed": top_target(swapped) != top_target(baseline),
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
        perturbed_result = score(obs=modified, memory_mode="full")
        perturbed = distribution_over_ids(perturbed_result, slots)
        drive_results[label] = {**compare(perturbed_result, perturbed),
                                "selected_before": selection(baseline_result),
                                "selected_after": selection(perturbed_result)}

    return {
        "deterministic": baseline == repeat,
        "memory_replay": memory_info,
        "baseline_selected": selection(baseline_result),
        "baseline_raw_argmax": top_target(baseline),
        "baseline_distribution": {k: round(v, 5) for k, v in baseline.items()},
        "memory": {**compare(memory_off_result, memory_off),
                   "selected_before": selection(baseline_result),
                   "selected_after": selection(memory_off_result)},
        "context": {
            "tokens_before": len(token_backup),
            "kl_quantized_ablated": quantized_kl(baseline, context_off),
            "selected_changed_ablated": selection(context_off_result) != selection(baseline_result),
            "kl_quantized_positive_control": quantized_kl(baseline, context_injected),
            "selected_changed_positive_control":
                selection(context_injected_result) != selection(baseline_result),
            "restored_exactly": context_restored == baseline,
        },
        "cue_counterfactual": cue_swap,
        "drive": drive_results,
    }


def _disable_exploration(session) -> None:
    """Zero the selector for EVERY current actor, including newborns.

    A newborn is constructed mid-episode with fresh selector defaults, so applying
    the intervention once at the start silently re-enables exploration for later
    actors. This runs before every decision and is asserted by the telemetry check.
    """
    for actor in session.actors:
        selector = actor.cognition.brain.action_selector
        selector.p_max = 0.0
        selector.p_base = 0.0
        selector.w_curiosity = 0.0
        selector.w_hunger = 0.0


def trajectory_probe(seed: int) -> dict:
    """Selector ablation: the same seed with bounded exploration disabled."""
    baseline = json.loads(
        (common.ARTIFACT_DIR / "trajectories" / f"seed-{seed}.json").read_text())
    session = common.make_session(seed, care_profile=common.BASELINE_PROFILE)
    _disable_exploration(session)
    common.prepare_family(session)
    baseline_actors = sorted(baseline["streams"])
    records: dict[str, list[dict]] = {}
    for _ in range(DECISIONS):
        _disable_exploration(session)   # newborns get the intervention too
        # force_step is required: without it a paused session does not advance and
        # `last_step_audits` replays the same decision, which silently produced
        # duplicate rows and zero shared ticks in an earlier version.
        session.step(force_step=True)
        for actor, audit in session.runtime.last_step_audits.items():
            records.setdefault(actor, []).append(common.decision_record(audit))
    actors = [actor for actor in baseline_actors if actor in records]
    exploration_fired = sum(1 for stream in records.values()
                            for row in stream if row["exploration_fired"])
    duplicate_ticks = {actor: len(stream) - len({row["tick"] for row in stream})
                       for actor, stream in records.items()}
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
        base_records = analyze.to_records(baseline["streams"][actor])
        probe_records = [full_record(r) for r in records[actor]]
        # Compare proposals on the SAME ticks, from the UNFILTERED streams, and on
        # (verb, target) pairs rather than targets alone. The previous zipped
        # comparison ran after independent filtering of the two streams, so it could
        # line up different decisions and still report a "same rate".
        base_by_tick = {r["tick"]: (r["proposed_verb"], r["proposed_target"])
                        for r in base_records}
        probe_by_tick = {r["tick"]: (r["proposed_verb"], r["proposed_target"])
                         for r in probe_records}
        shared_ticks = sorted(set(base_by_tick) & set(probe_by_tick))
        same = sum(1 for tick in shared_ticks
                   if base_by_tick[tick] == probe_by_tick[tick])
        base_exec = metrics.exclude_warmup_and_overrides(base_records, analyze.WARMUP)
        probe_exec = metrics.exclude_warmup_and_overrides(probe_records, analyze.WARMUP)
        comparison[actor] = {
            "baseline": {"mean_run": metrics.mean_run_length(base_exec),
                         "exploration_fired": sum(1 for r in base_records if r["explore"]),
                         "switch_after_failure": metrics.switch_rate_after(
                             base_exec, metrics.FAILURE_STATUSES)},
            "no_exploration": {"mean_run": metrics.mean_run_length(probe_exec),
                               "exploration_fired": sum(1 for r in probe_records
                                                        if r["explore"]),
                               "switch_after_failure": metrics.switch_rate_after(
                                   probe_exec, metrics.FAILURE_STATUSES)},
            "ticks_compared": len(shared_ticks),
            "proposals_same_rate_on_shared_ticks":
                same / len(shared_ticks) if shared_ticks else None,
            "proposals_identical_on_shared_ticks":
                all(base_by_tick[t] == probe_by_tick[t] for t in shared_ticks),
        }
    return {"seed": seed,
            "duplicate_ticks": duplicate_ticks,
            "exploration_fired_total": exploration_fired,
            "intervention_verified": exploration_fired == 0,
            "actors": comparison}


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


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 5)


def summarize_seed(frame_results: dict, trajectory: dict) -> dict:
    frames = [frame["probe"] for actor_frames in frame_results.values()
              for frame in actor_frames]
    cue_frames = [probe["cue_counterfactual"] for probe in frames
                  if probe["cue_counterfactual"] is not None]
    return {
        "frames": len(frames),
        "deterministic_all": all(probe["deterministic"] for probe in frames),
        "memory_replay_missing_total": sum(len(p["memory_replay"]["missing"])
                                           for p in frames),
        "memory_replay_sizes": sorted({p["memory_replay"]["replayed"] for p in frames}),
        "memory_kl_quantized_mean": _mean([p["memory"]["kl_quantized"] for p in frames]),
        "memory_selected_changed": sum(1 for p in frames if p["memory"]["selected_changed"]),
        "memory_raw_argmax_changed": sum(
            1 for p in frames if p["memory"]["raw_pointer_argmax_changed"]),
        "context_tokens_observed": sorted({p["context"]["tokens_before"] for p in frames}),
        "context_ablation_kl_quantized_mean": _mean(
            [p["context"]["kl_quantized_ablated"] for p in frames]),
        "context_selected_changed_ablated": sum(
            1 for p in frames if p["context"]["selected_changed_ablated"]),
        "context_positive_control_kl_quantized_mean": _mean(
            [p["context"]["kl_quantized_positive_control"] for p in frames]),
        "context_positive_control_selected_changed": sum(
            1 for p in frames if p["context"]["selected_changed_positive_control"]),
        "context_restored_exactly_all": all(p["context"]["restored_exactly"] for p in frames),
        "cue_swap_frames": len(cue_frames),
        "cue_swap_kl_quantized_mean": _mean([c["kl_quantized"] for c in cue_frames]),
        "cue_swap_selected_changed": sum(
            1 for c in cue_frames if c["selected_changed"]),
        "cue_swap_raw_argmax_changed": sum(
            1 for c in cue_frames if c["raw_argmax_changed"]),
        "cue_swap_mass_followed_cue": sum(
            1 for c in cue_frames if c["mass_moved_with_cue"]),
        "drive_selected_changed": {
            label: sum(1 for p in frames if p["drive"][label]["selected_changed"])
            for label in ("starving", "sated")},
        "drive_raw_argmax_changed": {
            label: sum(1 for p in frames
                       if p["drive"][label]["raw_pointer_argmax_changed"])
            for label in ("starving", "sated")},
        "trajectory_probe": {
            "intervention_verified": trajectory["intervention_verified"],
            "exploration_fired_total": trajectory["exploration_fired_total"],
            "actors": {
                actor: {
                    "ticks_compared": detail["ticks_compared"],
                    "proposals_identical_on_shared_ticks":
                        detail["proposals_identical_on_shared_ticks"],
                    "proposals_same_rate_on_shared_ticks": (
                        round(detail["proposals_same_rate_on_shared_ticks"], 3)
                        if detail["proposals_same_rate_on_shared_ticks"] is not None
                        else None),
                    "baseline_mean_run": round(detail["baseline"]["mean_run"], 3),
                    "no_exploration_mean_run": round(detail["no_exploration"]["mean_run"], 3),
                    "baseline_exploration_fired": detail["baseline"]["exploration_fired"],
                    "no_exploration_exploration_fired":
                        detail["no_exploration"]["exploration_fired"],
                    "baseline_switch_after_failure": round(
                        detail["baseline"]["switch_after_failure"]["rate"], 3),
                    "no_exploration_switch_after_failure": round(
                        detail["no_exploration"]["switch_after_failure"]["rate"], 3),
                } for actor, detail in trajectory["actors"].items()},
        },
    }


if __name__ == "__main__":
    main()

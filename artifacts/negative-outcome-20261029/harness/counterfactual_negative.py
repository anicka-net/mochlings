"""Read-only counterfactual: does the *recorded* negative outcome change the frozen model?

Captures come from arm B runs (one row per actor per 20-decision block, protocol amendment
A1). For each capture the recorded model input is replayed four times, changing nothing but
the `reward` field of the retrieved eat-rejection engrams:

    own      unchanged                      -> must reproduce the recorded probabilities
    reward0  those rewards set to 0.0       -> the control arm's value
    reward1  those rewards set to -1.0      -> a dose check, reported separately, never pooled

Verb probabilities and target probabilities are reported separately, because an effect at the
verb head with none at the target head is a different result from target-specific sensitivity.

This is a read-only measurement of causal sensitivity. It is not evidence of live behaviour
change; that is the arms.json comparison.

Usage:
    python counterfactual_negative.py 161 162 ... 168
"""

from __future__ import annotations

import copy
import gzip
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
REPO = Path("/tmp/wt-main")
sys.path.insert(0, str(REPO))

from mochi.brain.causal import MochiCausalBrain  # noqa: E402
from mochi.brain.selection import apply_target_validity_mask, within_contact  # noqa: E402
from mochi.memory.engram import Engram, EngramContent, EngramMetadata  # noqa: E402
from mochi.perception.encoder import EncodedSensoryBatch  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"


def load_captures(seed, arm="B"):
    path = ARTIFACT_DIR / "captures" / f"seed-{seed}-{arm}.json.gz"
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def build_batch(payload):
    def tensor(key, dtype):
        return torch.tensor(payload[key], dtype=dtype)

    return EncodedSensoryBatch(
        shape_ids=tensor("shape_ids", torch.long),
        color_ids=tensor("color_ids", torch.long),
        spatial_features=tensor("spatial_features", torch.float32),
        entity_mask=tensor("entity_mask", torch.bool),
        body_vector=tensor("body_vector", torch.float32),
        working_vector=tensor("working_vector", torch.float32),
        caretaker_vector=tensor("caretaker_vector", torch.float32),
        caretaker_mask=tensor("caretaker_mask", torch.bool),
        # The recorded field is BATCHED (`[[...]]`, one list per row). Replay always has a
        # single row, so the row-0 list is the flat slot map the selector uses. Passing the
        # batched list straight through silently produced a one-element slot map and made
        # every target slot invalid -- the source of the impossible exact-0.0 target delta.
        slot_to_entity_id=(payload.get("slot_to_entity_id") or [[]])[0],
    )


def build_engrams(memories):
    out = []
    for entry in memories:
        content = entry.get("content") or {}
        out.append(Engram(
            id=str(entry.get("id") or "probe"),
            key=list(entry.get("key") or []),
            content=EngramContent(
                perceptual_features=list(content.get("perceptual_features") or []),
                body_state_before=dict(content.get("body_state_before") or {}),
                action_verb=str(content.get("action_verb") or "wait"),
                outcome_delta=dict(content.get("outcome_delta") or {}),
                target_id=content.get("target_id"),
                social_context=content.get("social_context"),
            ),
            metadata=EngramMetadata(timestamp=int((entry.get("metadata") or {}).get("timestamp") or 0)),
        ))
    return out


def is_rejected_eat(entry):
    verb = str((entry.get("content") or {}).get("action_verb") or "").lower()
    status = str(((entry.get("content") or {}).get("outcome_delta") or {}).get("status") or "")
    return verb == "eat" and status == "rejected_not_edible"


def with_reward(memories, value):
    out = []
    for entry in memories:
        twin = copy.deepcopy(entry)
        if is_rejected_eat(entry):
            twin["content"]["outcome_delta"]["reward"] = value
        out.append(twin)
    return out


def forward(brain, batch, memories):
    engrams = build_engrams(memories)
    if engrams:
        embeds, mask = brain.memory_projector.project_engrams(
            [engrams], max_memories=brain.max_retrieved_memories, device="cpu")
    else:
        embeds, mask = None, None
    verb_logits, target_logits, _ = brain.forward_prefix_and_text(
        batch, memory_embeds=embeds, memory_mask=mask)
    verb_probs = torch.softmax(verb_logits[0].detach().cpu(), dim=-1)
    target_probs = torch.softmax(target_logits[0].detach().cpu(), dim=-1)
    return ({verb.value: float(verb_probs[i]) for i, verb in enumerate(brain.verb_list)},
            [float(value) for value in target_probs])


def masked_target_probs(brain, batch, target_probs, verb_value):
    """Target distribution after the runtime's own verb-dependent validity mask.

    Uses the runtime implementation (`apply_target_validity_mask`), not a re-implementation,
    so the replay cannot drift from the selector. Distances are recovered from the recorded
    spatial features exactly as the encoder wrote them.
    """
    from types import SimpleNamespace

    from mochi.actions import ActionVerb
    import torch.nn.functional as F

    verb = ActionVerb(verb_value)
    max_distance = brain.encoder.max_distance
    distances = (batch.spatial_features[0, :, 2] * max_distance).tolist()
    perceived = [SimpleNamespace(id=entity_id, distance=distances[slot])
                 for slot, entity_id in enumerate(batch.slot_to_entity_id) if entity_id]
    observation = SimpleNamespace(perceived_entities=perceived)

    logits = torch.log(torch.tensor(target_probs, dtype=torch.float32))
    masked = apply_target_validity_mask(verb, logits, observation,
                                        batch.slot_to_entity_id,
                                        brain.action_selector.contact_threshold,
                                        brain.action_selector.reach_distance)
    if verb != ActionVerb.WAIT and perceived:
        masked[0] = -1e9
    return [float(value) for value in F.softmax(masked, dim=-1)]


def argmax_of(probs):
    return max(range(len(probs)), key=lambda i: probs[i])


def main():
    seeds = [int(arg) for arg in sys.argv[1:] if not arg.startswith("--")]
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    from mochi.checkpoints import resolve_checkpoint
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity
    verb_list = [verb.value for verb in brain.verb_list]

    rows = []
    for seed in seeds:
        captures = load_captures(seed)
        for capture in captures:
            batch = build_batch(capture["batch"])
            memories = capture["memories"]
            if not any(is_rejected_eat(entry) for entry in memories):
                continue
            verbs, targets = forward(brain, batch, memories)
            recorded_raw = capture.get("recorded_raw") or {}
            recorded_targets = capture.get("recorded_target_probs") or []
            replay_error = max(abs(verbs[key] - float(recorded_raw.get(key, 0.0)))
                               for key in verbs)
            target_error = (max(abs(a - b) for a, b in zip(targets, recorded_targets))
                            if recorded_targets and len(recorded_targets) == len(targets) else None)

            arms = {"own": memories, "reward0": with_reward(memories, 0.0),
                    "reward1": with_reward(memories, -1.0)}
            out = {}
            for name, arm_memories in arms.items():
                v, t = forward(brain, batch, arm_memories)
                recorded_verb = str(capture.get("recorded_selected_verb") or "").lower()
                masked = masked_target_probs(brain, batch, t, recorded_verb or "wait")
                out[name] = {
                    "verbs": v, "targets": t, "masked_targets": masked,
                    "verb_argmax": max(v, key=lambda k: v[k]),
                    "target_argmax_raw": argmax_of(t),
                    "target_argmax_masked": argmax_of(masked),
                    "n_valid_slots": sum(1 for value in masked if value > 0.0),
                    "eat": v["eat"],
                }
            rejected_targets = {str((entry.get("content") or {}).get("target_id") or "")
                                for entry in memories if is_rejected_eat(entry)}
            # Where does the change land? The masked distribution's per-slot delta is
            # classified by what the slot holds, so a change concentrated on the rejected
            # entity is distinguishable from a uniform shift.
            slot_kinds = {}
            for slot, entity_id in enumerate(batch.slot_to_entity_id):
                if entity_id is None:
                    kind = "pad"
                elif entity_id in rejected_targets:
                    kind = "rejected"
                elif "berry" in entity_id or "herb" in entity_id:
                    kind = "food"
                elif entity_id.startswith("mochi"):
                    kind = "peer"
                else:
                    kind = "other"
                slot_kinds[slot + 1] = kind
            slot_deltas = {}
            for arm_name in ("reward0", "reward1"):
                for slot, kind in slot_kinds.items():
                    # Signed difference (arm - own) keeps the direction: own is arm B's
                    # -0.50 value, so a positive number is what *raising* the stored reward
                    # toward the control value 0.0 does to that slot.
                    delta = (out[arm_name]["masked_targets"][slot]
                             - out["own"]["masked_targets"][slot])
                    slot_deltas.setdefault(arm_name, {}).setdefault(kind, []).append(delta)
            rows.append({
                "seed": seed, "tick": capture.get("t"), "actor": capture.get("a"),
                "replay_error": replay_error, "target_replay_error": target_error,
                "recorded_verb": capture.get("recorded_selected_verb"),
                "rejected_targets": sorted(rejected_targets),
                "eat_own": out["own"]["eat"], "eat_reward0": out["reward0"]["eat"],
                "eat_reward1": out["reward1"]["eat"],
                "verb_argmax_own": out["own"]["verb_argmax"],
                "verb_argmax_reward0": out["reward0"]["verb_argmax"],
                "verb_argmax_reward1": out["reward1"]["verb_argmax"],
                "verb_flip_reward0": out["own"]["verb_argmax"] != out["reward0"]["verb_argmax"],
                "verb_flip_reward1": out["own"]["verb_argmax"] != out["reward1"]["verb_argmax"],
                # Raw target head: the target probabilities before any verb-dependent
                # validity mask. A masked view is kept too, but it is only meaningful
                # when more than one slot survives the mask.
                "target_raw_max_delta_reward0": max(
                    abs(a - b) for a, b in zip(out["own"]["targets"], out["reward0"]["targets"])),
                "target_raw_max_delta_reward1": max(
                    abs(a - b) for a, b in zip(out["own"]["targets"], out["reward1"]["targets"])),
                "target_argmax_raw_own": out["own"]["target_argmax_raw"],
                "target_raw_flip_reward0": out["own"]["target_argmax_raw"] != out["reward0"]["target_argmax_raw"],
                "target_raw_flip_reward1": out["own"]["target_argmax_raw"] != out["reward1"]["target_argmax_raw"],
                "n_valid_slots": out["own"]["n_valid_slots"],
                "target_argmax_own": out["own"]["target_argmax_masked"],
                "target_argmax_reward0": out["reward0"]["target_argmax_masked"],
                "target_flip_reward0": out["own"]["target_argmax_masked"] != out["reward0"]["target_argmax_masked"],
                "target_flip_reward1": out["own"]["target_argmax_masked"] != out["reward1"]["target_argmax_masked"],
                "target_slot_max_delta_reward0": max(
                    abs(a - b) for a, b in zip(out["own"]["masked_targets"],
                                               out["reward0"]["masked_targets"])),
                "target_slot_max_delta_reward1": max(
                    abs(a - b) for a, b in zip(out["own"]["masked_targets"],
                                               out["reward1"]["masked_targets"])),
                "slot_deltas_reward0": {kind: values for kind, values in slot_deltas.get("reward0", {}).items()},
                "slot_deltas_reward1": {kind: values for kind, values in slot_deltas.get("reward1", {}).items()},
                "eat_delta_reward0": out["reward0"]["eat"] - out["own"]["eat"],
                "eat_delta_reward1": out["reward1"]["eat"] - out["own"]["eat"],
            })

    def summary(subset):
        if not subset:
            return {}
        return {
            "rows": len(subset),
            "replay_error_max": round(max(r["replay_error"] for r in subset), 8),
            "target_replay_error_max": round(max(r["target_replay_error"] or 0.0 for r in subset), 8),
            "median_eat_own": round(statistics.median(r["eat_own"] for r in subset), 6),
            "median_abs_eat_delta_reward0": round(statistics.median(
                abs(r["eat_delta_reward0"]) for r in subset), 6),
            "max_abs_eat_delta_reward0": round(max(abs(r["eat_delta_reward0"]) for r in subset), 6),
            "share_verb_flip_reward0": round(sum(r["verb_flip_reward0"] for r in subset) / len(subset), 4),
            "share_target_flip_reward0": round(sum(r["target_flip_reward0"] for r in subset) / len(subset), 4),
            "median_abs_slot_delta_by_kind_reward0": {
                kind: round(statistics.median(
                    [abs(value) for r in subset for value in r["slot_deltas_reward0"].get(kind, [])]), 6)
                for kind in ("rejected", "peer", "food", "other", "pad")
                if any(r["slot_deltas_reward0"].get(kind) for r in subset)},
            "median_target_raw_max_delta_reward0": round(statistics.median(
                r["target_raw_max_delta_reward0"] for r in subset), 6),
            "max_target_raw_max_delta_reward0": round(max(
                r["target_raw_max_delta_reward0"] for r in subset), 6),
            "share_target_raw_flip_reward0": round(
                sum(r["target_raw_flip_reward0"] for r in subset) / len(subset), 4),
            "median_target_raw_max_delta_reward1": round(statistics.median(
                r["target_raw_max_delta_reward1"] for r in subset), 6),
            "share_target_raw_flip_reward1": round(
                sum(r["target_raw_flip_reward1"] for r in subset) / len(subset), 4),
            "median_signed_slot_delta_by_kind_reward0": {
                kind: round(statistics.median(
                    [value for r in subset for value in r["slot_deltas_reward0"].get(kind, [])]), 6)
                for kind in ("rejected", "peer", "food", "other", "pad")
                if any(r["slot_deltas_reward0"].get(kind) for r in subset)},
            "rows_with_multiple_valid_target_slots": sum(1 for r in subset if r["n_valid_slots"] > 1),
            "median_target_slot_max_delta_reward0_multi_slot": (
                round(statistics.median(r["target_slot_max_delta_reward0"] for r in subset
                                        if r["n_valid_slots"] > 1), 6)
                if any(r["n_valid_slots"] > 1 for r in subset) else None),
            "share_target_flip_reward0_multi_slot": (
                round(sum(r["target_flip_reward0"] for r in subset if r["n_valid_slots"] > 1)
                      / sum(1 for r in subset if r["n_valid_slots"] > 1), 4)
                if any(r["n_valid_slots"] > 1 for r in subset) else None),
            "median_target_slot_max_delta_reward0": round(statistics.median(
                r["target_slot_max_delta_reward0"] for r in subset), 6),
            "median_abs_eat_delta_reward1": round(statistics.median(
                abs(r["eat_delta_reward1"]) for r in subset), 6),
            "share_verb_flip_reward1": round(sum(r["verb_flip_reward1"] for r in subset) / len(subset), 4),
            "share_target_flip_reward1": round(sum(r["target_flip_reward1"] for r in subset) / len(subset), 4),
            "median_target_slot_max_delta_reward1": round(statistics.median(
                r["target_slot_max_delta_reward1"] for r in subset), 6),
        }

    payload = {
        "checkpoint": identity, "verb_list": verb_list, "seeds": seeds,
        "summary_all": summary(rows),
        "per_seed": {str(seed): summary([r for r in rows if r["seed"] == seed]) for seed in seeds},
        "rows": rows,
    }
    (ARTIFACT_DIR / "counterfactual.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(json.dumps(payload["summary_all"], indent=1, sort_keys=True))
    print("wrote", ARTIFACT_DIR / "counterfactual.json")


if __name__ == "__main__":
    main()

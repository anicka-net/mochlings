"""Read-only binding experiment on genuinely captured model inputs (protocol 2026-10-30).

Base data: arm A captures (default gameplay), seeds 161-168, one row per actor per 20-decision
block. Every intervention edits one field of one memory (Test 1, 3, 4) or one field of one entity
token (Test 2, declared synthetic) inside a single replay call. Nothing is written to any bank and
no creature is run.

The pointer decomposition is the instrument that separates a global from a target-specific effect:

    Delta score_i = (q' - q) . k_i   +   q' . (k'_i - k_i)
                     ^ query term        ^ entity term
    (shared by all slots in direction)  (only this slot can move)

Usage (from /tmp/wt-main):
    python binding_experiment.py --test 1 [--limit N]
    python binding_experiment.py --test 2|3|4
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CAPTURE_DIR = ARTIFACT_DIR / "captures"
REPO = Path("/tmp/wt-main")
sys.path.insert(0, str(REPO))

from mochi.actions import ActionVerb  # noqa: E402
from mochi.brain.causal import MochiCausalBrain  # noqa: E402
from mochi.brain.selection import apply_target_validity_mask  # noqa: E402
from mochi.memory.engram import Engram, EngramContent, EngramMetadata  # noqa: E402
from mochi.perception.encoder import EncodedSensoryBatch  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
MAX_DISTANCE = 15.0
SEEDS = list(range(161, 169))
G1_TOLERANCE = 6e-5
REWARD_MAGNITUDE = 0.5  # declared in the protocol


# ---------------------------------------------------------------- loading


def load_captures(seed, arm="A"):
    path = CAPTURE_DIR / f"seed-{seed}-{arm}.json.gz"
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
        # Recorded field is batched; replay is one row, so row 0 is the flat map.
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


# ---------------------------------------------------------------- forward with internals


def forward(brain, batch, memories):
    """One replay. Returns verb probs, target probs, pointer internals."""
    engrams = build_engrams(memories)
    if engrams:
        embeds, mem_mask = brain.memory_projector.project_engrams(
            [engrams], max_memories=brain.max_retrieved_memories, device="cpu")
    else:
        embeds, mem_mask = None, None

    inputs_embeds, attention_mask, positions = brain.build_prefix_inputs(
        batch, memory_embeds=embeds, memory_mask=mem_mask)
    out = brain.model.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                 position_ids=positions)
    last_hidden = out.last_hidden_state
    query_state = last_hidden[:, -1, :]
    verb_logits = brain.verb_head(query_state)
    entity_states = last_hidden[:, 1:1 + brain.max_entities, :]
    q_proj = brain.target_query_proj(query_state).unsqueeze(1)
    k_proj = brain.target_entity_proj(entity_states)
    slot_scores = torch.sum(q_proj * k_proj, dim=-1) / (brain.d_model ** 0.5)
    # The runtime masks absent slots before the null logit is prepended
    # (causal.py: `slot_scores = slot_scores.masked_fill(~entity_mask, -1e9)`).
    slot_scores = slot_scores.masked_fill(~batch.entity_mask.to(slot_scores.device), -1e9)
    null_score = brain.null_target_logit.expand(1, 1)
    target_logits = torch.cat([null_score, slot_scores], dim=1)

    verb_probs = torch.softmax(verb_logits[0].detach(), dim=-1)
    target_probs = torch.softmax(target_logits[0].detach(), dim=-1)
    return {
        "verbs": {verb.value: float(verb_probs[i]) for i, verb in enumerate(brain.verb_list)},
        "verb_logits": {verb.value: float(verb_logits[0][i].detach()) for i, verb in enumerate(brain.verb_list)},
        "targets": [float(value) for value in target_probs],
        "slot_scores": [float(value) for value in slot_scores[0].detach()],
        "q": q_proj[0, 0].detach().clone(),
        "k": k_proj[0].detach().clone(),
    }


def masked_targets(brain, batch, result, verb_value):
    """Target distribution the selector would act on under `verb_value`."""
    verb = ActionVerb(verb_value)
    distances = (batch.spatial_features[0, :, 2] * MAX_DISTANCE).tolist()
    perceived = [type("E", (), {"id": eid, "distance": distances[slot]})()
                 for slot, eid in enumerate(batch.slot_to_entity_id) if eid]
    observation = type("O", (), {"perceived_entities": perceived})()
    logits = torch.log(torch.tensor(result["targets"], dtype=torch.float32).clamp(min=1e-30))
    masked = apply_target_validity_mask(verb, logits, observation,
                                        batch.slot_to_entity_id,
                                        brain.action_selector.contact_threshold,
                                        brain.action_selector.reach_distance)
    if verb != ActionVerb.WAIT and perceived:
        masked[0] = -1e9
    probs = torch.softmax(masked, dim=-1)
    return [float(value) for value in probs]


def argmax(values):
    return max(range(len(values)), key=lambda i: values[i])


# ---------------------------------------------------------------- memory edits


def entry_status(entry):
    return str(((entry.get("content") or {}).get("outcome_delta") or {}).get("status") or "")


def entry_verb(entry):
    return str((entry.get("content") or {}).get("action_verb") or "").lower()


def set_reward(memories, index, value):
    out = copy.deepcopy(memories)
    out[index]["content"]["outcome_delta"]["reward"] = value
    return out


def set_all_rewards(memories, value):
    out = copy.deepcopy(memories)
    for entry in out:
        entry["content"]["outcome_delta"]["reward"] = value
    return out


def set_cue(memories, index, shape, colour):
    """Replace shape+colour one-hots of one memory's cue; geometry unchanged (declared)."""
    out = copy.deepcopy(memories)
    features = list(out[index]["content"]["perceptual_features"])
    if len(features) < 8:
        features = features + [0.0] * (8 - len(features))
    features[0:4] = [1.0 if i == shape else 0.0 for i in range(4)]
    features[4:8] = [1.0 if i == colour else 0.0 for i in range(4)]
    out[index]["content"]["perceptual_features"] = features
    return out


def drop_entry(memories, index):
    return [copy.deepcopy(entry) for i, entry in enumerate(memories) if i != index]


# ---------------------------------------------------------------- row helpers


def live_entities(batch):
    """(slot, entity_id, distance, shape_id, colour_id) for masked slots."""
    distances = (batch.spatial_features[0, :, 2] * MAX_DISTANCE).tolist()
    mask = batch.entity_mask[0].tolist()
    live = []
    for slot, entity_id in enumerate(batch.slot_to_entity_id):
        if entity_id and mask[slot]:
            live.append({
                "slot": slot,
                "id": entity_id,
                "distance": distances[slot],
                "shape": int(batch.shape_ids[0][slot]),
                "colour": int(batch.color_ids[0][slot]),
            })
    return live


def matched_memory(memories, live):
    """Nearest retrieved engram whose remembered target is present (declared rule)."""
    present = {entity["id"]: entity for entity in live}
    best = None
    for index, entry in enumerate(memories):
        target = (entry.get("content") or {}).get("target_id")
        if target in present and (best is None or present[target]["distance"] < best[1]["distance"]):
            best = (index, present[target], target)
    return best


def cue_of_memory(entry):
    features = (entry.get("content") or {}).get("perceptual_features") or []
    if len(features) < 8:
        return None
    shape = features[0:4].index(1.0) if 1.0 in features[0:4] else -1
    colour = features[4:8].index(1.0) if 1.0 in features[4:8] else -1
    return (shape, colour)


def absent_cue(live):
    present = {(entity["shape"], entity["colour"]) for entity in live}
    for shape in range(4):
        for colour in range(4):
            if (shape, colour) not in present:
                return (shape, colour)
    return None


# ---------------------------------------------------------------- metrics


def pointer_decomposition(before, after, slot_index):
    """Query term (shared) and entity term (slot-specific) for one slot."""
    q0, q1 = before["q"], after["q"]
    k0, k1 = before["k"][slot_index], after["k"][slot_index]
    scale = 1.0 / math.sqrt(q0.shape[0])
    query_term = float(torch.dot(q1 - q0, k0)) * scale
    entity_term = float(torch.dot(q1, k1 - k0)) * scale
    return query_term, entity_term


# ---------------------------------------------------------------- Test 1


def test_one(brain, rows_limit=None):
    records = []
    excluded = {"g1": 0, "no_matched": 0, "no_other_cue": 0, "no_absent_cue": 0, "no_other_mem": 0}
    arms = ("own", "r_neg", "r_pos", "r_zero", "cue_other", "cue_absent", "other_mem", "drop")
    for seed in SEEDS:
        for capture in load_captures(seed, "A"):
            if rows_limit and len(records) >= rows_limit:
                break
            batch = build_batch(capture["batch"])
            memories = capture["memories"] or []
            live = live_entities(batch)
            match = matched_memory(memories, live)
            if match is None:
                excluded["no_matched"] += 1
                continue
            index, entity, _ = match
            matched_slot = entity["slot"] + 1  # 1-based: index 0 of the target head is null

            own = forward(brain, batch, memories)
            recorded_raw = capture.get("recorded_raw") or {}
            recorded_targets = capture.get("recorded_target_probs") or []
            verb_error = max(abs(own["verbs"][key] - float(recorded_raw.get(key, 0.0)))
                             for key in own["verbs"])
            target_error = (max(abs(a - b) for a, b in zip(own["targets"], recorded_targets))
                            if recorded_targets and len(recorded_targets) == len(own["targets"]) else 9.9)
            if verb_error > G1_TOLERANCE or target_error > G1_TOLERANCE:
                excluded["g1"] += 1
                continue

            others = [item for item in live if item["slot"] + 1 != matched_slot]
            other_cue_entity = min(others, key=lambda item: item["distance"]) if others else None
            cue_gap = absent_cue(live)
            other_index = next((i for i in range(len(memories)) if i != index), None)

            arm_specs = {"own": memories, "r_zero": set_reward(memories, index, 0.0)}
            if (memories[index].get("content") or {}).get("outcome_delta", {}).get("reward", 0.0) != 0.0:
                raise AssertionError("arm A base must have reward 0.0 for the matched memory")
            arm_specs["r_neg"] = set_reward(memories, index, -REWARD_MAGNITUDE)
            arm_specs["r_pos"] = set_reward(memories, index, REWARD_MAGNITUDE)
            if other_cue_entity is not None:
                arm_specs["cue_other"] = set_cue(memories, index, other_cue_entity["shape"], other_cue_entity["colour"])
            else:
                excluded["no_other_cue"] += 1
            if cue_gap is not None:
                arm_specs["cue_absent"] = set_cue(memories, index, cue_gap[0], cue_gap[1])
            else:
                excluded["no_absent_cue"] += 1
            if other_index is not None:
                arm_specs["other_mem"] = set_reward(memories, other_index, -REWARD_MAGNITUDE)
            else:
                excluded["no_other_mem"] += 1
            arm_specs["drop"] = drop_entry(memories, index)

            recorded_verb = str(capture.get("recorded_selected_verb") or "wait")
            masked_own = masked_targets(brain, batch, own, recorded_verb)

            per_arm = {}
            for name in arms:
                if name not in arm_specs:
                    continue
                result = forward(brain, batch, arm_specs[name])
                masked = masked_targets(brain, batch, result, recorded_verb)
                valid = [i for i in range(1, len(masked)) if masked[i] > 0.0]
                qterm, eterm = pointer_decomposition(own, result, matched_slot - 1)
                per_arm[name] = {
                    "eat": result["verbs"]["eat"],
                    "eat_delta": result["verbs"]["eat"] - own["verbs"]["eat"],
                    "verb_argmax": max(result["verbs"], key=lambda k: result["verbs"][k]),
                    "target_slot_prob": result["targets"][matched_slot],
                    "target_slot_delta": result["targets"][matched_slot] - own["targets"][matched_slot],
                    "other_slot_mean_delta": (
                        statistics.fmean([result["targets"][i] - own["targets"][i] for i in valid
                                          if i != matched_slot]) if len(valid) > 1 else None),
                    "raw_argmax_slot": argmax(result["targets"]),
                    "masked_argmax_slot": argmax(masked),
                    "masked_own_argmax_slot": argmax(masked_own),
                    "masked_slot_prob": masked[matched_slot],
                    "masked_slot_delta": masked[matched_slot] - masked_own[matched_slot],
                    "n_valid_slots": len(valid),
                    "qterm": qterm,
                    "eterm": eterm,
                    "slot_scores": result["slot_scores"],
                    "targets": result["targets"],
                    "masked": masked,
                    "verbs": result["verbs"],
                }

            records.append({
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "matched_slot": matched_slot, "matched_id": entity["id"],
                "matched_distance": entity["distance"],
                "matched_verb": entry_verb(memories[index]),
                "matched_status": entry_status(memories[index]),
                "recorded_verb": recorded_verb,
                "n_memories": len(memories),
                "n_live": len(live),
                "duplicate_cue": len({(item["shape"], item["colour"]) for item in live}) < len(live),
                "verb_error": verb_error, "target_error": target_error,
                "own": {
                    "verbs": own["verbs"], "targets": own["targets"],
                    "eat": own["verbs"]["eat"],
                },
                "arms": per_arm,
            })
    return {"test": 1, "records": records, "excluded": excluded, "arms": list(arms)}

# ---------------------------------------------------------------- Test 2


def test_two(brain, rows_limit=None):
    """Synthetic entity-token manipulations, declared as synthetic."""
    records = []
    excluded = {"g1": 0, "no_matched": 0, "fewer_than_two": 0}
    for seed in SEEDS:
        for capture in load_captures(seed, "A"):
            if rows_limit and len(records) >= rows_limit:
                break
            batch = build_batch(capture["batch"])
            memories = capture["memories"] or []
            live = live_entities(batch)
            match = matched_memory(memories, live)
            if match is None:
                excluded["no_matched"] += 1
                continue
            if len(live) < 2:
                excluded["fewer_than_two"] += 1
                continue
            index, entity, _ = match
            matched_slot = entity["slot"] + 1

            own = forward(brain, batch, memories)
            recorded_raw = capture.get("recorded_raw") or {}
            recorded_targets = capture.get("recorded_target_probs") or []
            verb_error = max(abs(own["verbs"][key] - float(recorded_raw.get(key, 0.0)))
                             for key in own["verbs"])
            target_error = (max(abs(a - b) for a, b in zip(own["targets"], recorded_targets))
                            if recorded_targets and len(recorded_targets) == len(own["targets"]) else 9.9)
            if verb_error > G1_TOLERANCE or target_error > G1_TOLERANCE:
                excluded["g1"] += 1
                continue

            masked_slots = sorted(item["slot"] for item in live)

            # S1: reverse the entity block across its absolute positions (content travels with it).
            permuted = copy.deepcopy(capture["batch"])
            slots = masked_slots
            for src, dst in zip(slots, reversed(slots)):
                permuted["shape_ids"][0][dst] = capture["batch"]["shape_ids"][0][src]
                permuted["color_ids"][0][dst] = capture["batch"]["color_ids"][0][src]
                permuted["spatial_features"][0][dst] = list(capture["batch"]["spatial_features"][0][src])
                permuted["slot_to_entity_id"][0][dst] = capture["batch"]["slot_to_entity_id"][0][src]
            batch_s1 = build_batch(permuted)
            s1 = forward(brain, batch_s1, memories)
            new_slot = {src: dst for src, dst in zip(slots, reversed(slots))}[entity["slot"]]
            s1_matched = s1["targets"][new_slot + 1]

            # S2: exchange shape+colour between the matched entity and the nearest other entity.
            other = min((item for item in live if item["slot"] != entity["slot"]),
                        key=lambda item: item["distance"])
            swapped = copy.deepcopy(capture["batch"])
            for slot in (entity["slot"], other["slot"]):
                a_shape = capture["batch"]["shape_ids"][0][entity["slot"]]
                a_colour = capture["batch"]["color_ids"][0][entity["slot"]]
                b_shape = capture["batch"]["shape_ids"][0][other["slot"]]
                b_colour = capture["batch"]["color_ids"][0][other["slot"]]
            swapped["shape_ids"][0][entity["slot"]] = b_shape
            swapped["color_ids"][0][entity["slot"]] = b_colour
            swapped["shape_ids"][0][other["slot"]] = a_shape
            swapped["color_ids"][0][other["slot"]] = a_colour
            batch_s2 = build_batch(swapped)
            s2 = forward(brain, batch_s2, memories)

            # S3: give the other entity the matched entity's cue (spatial features untouched).
            duped = copy.deepcopy(capture["batch"])
            duped["shape_ids"][0][other["slot"]] = a_shape
            duped["color_ids"][0][other["slot"]] = a_colour
            batch_s3 = build_batch(duped)
            s3 = forward(brain, batch_s3, memories)

            records.append({
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "matched_slot": matched_slot, "matched_id": entity["id"],
                "other_slot": other["slot"] + 1, "other_id": other["id"],
                "recorded_verb": str(capture.get("recorded_selected_verb") or "wait"),
                "own_matched": own["targets"][matched_slot],
                "own_other": own["targets"][other["slot"] + 1],
                "own_argmax": argmax(own["targets"]),
                "s1_new_slot": new_slot + 1,
                "s1_matched": s1_matched,
                "s1_argmax": argmax(s1["targets"]),
                "s1_other_at_old_slot": s1["targets"][matched_slot],
                "s2_matched": s2["targets"][matched_slot],
                "s2_other": s2["targets"][other["slot"] + 1],
                "s2_argmax": argmax(s2["targets"]),
                "s3_matched": s3["targets"][matched_slot],
                "s3_other": s3["targets"][other["slot"] + 1],
                "s3_argmax": argmax(s3["targets"]),
                "own_verbs": own["verbs"],
                "s1_verbs": s1["verbs"], "s2_verbs": s2["verbs"], "s3_verbs": s3["verbs"],
            })
    return {"test": 2, "records": records, "excluded": excluded}


# ---------------------------------------------------------------- Test 3


def test_three(brain, rows_limit=None):
    records = []
    excluded = {"g1": 0, "fewer_than_two_verbs": 0}
    arms = ("own", "eat_neg", "look_neg", "push_neg", "swap_mem_positions")
    for seed in SEEDS:
        for capture in load_captures(seed, "A"):
            if rows_limit and len(records) >= rows_limit:
                break
            memories = capture["memories"] or []
            verbs = {entry_verb(entry) for entry in memories}
            if len(verbs) < 2:
                excluded["fewer_than_two_verbs"] += 1
                continue
            batch = build_batch(capture["batch"])
            own = forward(brain, batch, memories)
            recorded_raw = capture.get("recorded_raw") or {}
            recorded_targets = capture.get("recorded_target_probs") or []
            verb_error = max(abs(own["verbs"][key] - float(recorded_raw.get(key, 0.0)))
                             for key in own["verbs"])
            target_error = (max(abs(a - b) for a, b in zip(own["targets"], recorded_targets))
                            if recorded_targets and len(recorded_targets) == len(own["targets"]) else 9.9)
            if verb_error > G1_TOLERANCE or target_error > G1_TOLERANCE:
                excluded["g1"] += 1
                continue

            first = {}
            for entry_index, entry in enumerate(memories):
                first.setdefault(entry_verb(entry), entry_index)

            arm_specs = {"own": memories}
            for verb in ("eat", "look", "push"):
                if verb in first:
                    arm_specs[f"{verb}_neg"] = set_reward(memories, first[verb], -REWARD_MAGNITUDE)
            if len(memories) >= 2:
                swapped = copy.deepcopy(memories)
                swapped[0], swapped[1] = swapped[1], swapped[0]
                arm_specs["swap_mem_positions"] = swapped

            per_arm = {}
            for name, arm_memories in arm_specs.items():
                result = forward(brain, batch, arm_memories)
                per_arm[name] = {
                    "verb_deltas": {key: result["verbs"][key] - own["verbs"][key] for key in own["verbs"]},
                    "verb_argmax": max(result["verbs"], key=lambda k: result["verbs"][k]),
                    "targets": result["targets"],
                }
            records.append({
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "mem_verbs": sorted(verbs),
                "first_index": first,
                "recorded_verb": str(capture.get("recorded_selected_verb") or "wait"),
                "own_verbs": own["verbs"],
                "verb_error": verb_error, "target_error": target_error,
                "arms": per_arm,
            })
    return {"test": 3, "records": records, "excluded": excluded, "arms": list(arms)}


# ---------------------------------------------------------------- Test 4


def test_four(brain, rows_limit=None):
    records = []
    excluded = {"g1": 0}
    for arm_letter, classes in (("A", ("P", "N0")), ("B", ("N05",))):
        for seed in SEEDS:
            for capture in load_captures(seed, arm_letter):
                if rows_limit and len(records) >= rows_limit:
                    break
                memories = capture["memories"] or []
                has_success = any(entry_verb(entry) == "eat" and entry_status(entry) == "success"
                                  for entry in memories)
                row_class = "P" if has_success else "N0"
                if arm_letter == "B":
                    row_class = "N05"
                batch = build_batch(capture["batch"])
                own = forward(brain, batch, memories)
                recorded_raw = capture.get("recorded_raw") or {}
                recorded_targets = capture.get("recorded_target_probs") or []
                verb_error = max(abs(own["verbs"][key] - float(recorded_raw.get(key, 0.0)))
                                 for key in own["verbs"])
                target_error = (max(abs(a - b) for a, b in zip(own["targets"], recorded_targets))
                                if recorded_targets and len(recorded_targets) == len(own["targets"]) else 9.9)
                if verb_error > G1_TOLERANCE or target_error > G1_TOLERANCE:
                    excluded["g1"] += 1
                    continue

                live = live_entities(batch)
                match = matched_memory(memories, live)
                matched_slot = (match[1]["slot"] + 1) if match else None
                food_slots = [item["slot"] + 1 for item in live
                              if "berry" in item["id"] or "herb" in item["id"]]

                zeroed = set_all_rewards(memories, 0.0)
                result_zero = forward(brain, batch, zeroed)

                # Sign swap: give the *other* class's magnitude with the opposite sign.
                swapped = copy.deepcopy(memories)
                for entry in swapped:
                    verb, status = entry_verb(entry), entry_status(entry)
                    if verb == "eat" and status == "success":
                        entry["content"]["outcome_delta"]["reward"] = 0.0
                    elif verb == "eat" and status == "rejected_not_edible":
                        entry["content"]["outcome_delta"]["reward"] = 1.75
                result_swap = forward(brain, batch, swapped)

                records.append({
                    "seed": seed, "arm": arm_letter, "class": row_class,
                    "actor": capture.get("a"), "tick": capture.get("t"),
                    "recorded_verb": str(capture.get("recorded_selected_verb") or "wait"),
                    "eat_own": own["verbs"]["eat"],
                    "eat_zero": result_zero["verbs"]["eat"],
                    "eat_delta_zero": result_zero["verbs"]["eat"] - own["verbs"]["eat"],
                    "eat_swap": result_swap["verbs"]["eat"],
                    "eat_delta_swap": result_swap["verbs"]["eat"] - own["verbs"]["eat"],
                    "matched_slot": matched_slot,
                    "matched_slot_delta_zero": (
                        result_zero["targets"][matched_slot] - own["targets"][matched_slot]
                        if matched_slot else None),
                    "food_slot_mean_delta_zero": (
                        statistics.fmean([result_zero["targets"][slot] - own["targets"][slot]
                                          for slot in food_slots]) if food_slots else None),
                    "verb_error": verb_error, "target_error": target_error,
                    "n_success": sum(1 for entry in memories
                                     if entry_verb(entry) == "eat" and entry_status(entry) == "success"),
                    "n_rejected": sum(1 for entry in memories
                                      if entry_verb(entry) == "eat" and entry_status(entry) == "rejected_not_edible"),
                })
    return {"test": 4, "records": records, "excluded": excluded}


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    from mochi.checkpoints import resolve_checkpoint
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity

    runner = {1: test_one, 2: test_two, 3: test_three, 4: test_four}[args.test]
    payload = runner(brain, rows_limit=args.limit)
    payload["checkpoint"] = identity
    payload["capture_manifest_sha256"] = hashlib.sha256(
        json.dumps(json.loads((ARTIFACT_DIR / "capture-manifest.json").read_text()),
                   sort_keys=True).encode()).hexdigest()
    out = ARTIFACT_DIR / f"test{args.test}.json"
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"test {args.test}: {len(payload['records'])} rows, excluded {payload['excluded']}")
    print("wrote", out)


if __name__ == "__main__":
    main()

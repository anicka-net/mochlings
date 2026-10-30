"""Declared in protocol amendment A3: slot-index preference versus cue preference.

Synthetic input editing, read-only, explicitly not a creature's experience.

S4a  cues as recorded, geometry made uniform across live slots   -> reference distribution
S4b  cues permuted across live slots, geometry still uniform     -> slot index vs cue?
S4c  recorded geometry restored, cues permuted                   -> same question with the
                                                                    distance order broken

Interpretation rule (fixed in A3): slot-index preference if S4b keeps the argmax SLOT INDEX in the
majority of rows while the cue contents move; cue preference if the argmax index follows the cue.

Usage:
    python slot_bias_probe.py [--rows N]
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CAPTURE_DIR = ARTIFACT_DIR / "captures"
REPO = Path("/tmp/wt-main")
sys.path.insert(0, str(REPO))

from mochi.brain.causal import MochiCausalBrain  # noqa: E402
from mochi.memory.engram import Engram, EngramContent, EngramMetadata  # noqa: E402
from mochi.perception.encoder import EncodedSensoryBatch  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
SEEDS = list(range(161, 169))


def build_batch(payload):
    def tensor(key, dtype):
        return torch.tensor(payload[key], dtype=dtype)

    return EncodedSensoryBatch(
        shape_ids=tensor("shape_ids", torch.long), color_ids=tensor("color_ids", torch.long),
        spatial_features=tensor("spatial_features", torch.float32),
        entity_mask=tensor("entity_mask", torch.bool),
        body_vector=tensor("body_vector", torch.float32),
        working_vector=tensor("working_vector", torch.float32),
        caretaker_vector=tensor("caretaker_vector", torch.float32),
        caretaker_mask=tensor("caretaker_mask", torch.bool),
        slot_to_entity_id=(payload.get("slot_to_entity_id") or [[]])[0],
    )


def build_engrams(memories):
    out = []
    for entry in memories:
        content = entry.get("content") or {}
        out.append(Engram(
            id=str(entry.get("id") or "probe"), key=list(entry.get("key") or []),
            content=EngramContent(
                perceptual_features=list(content.get("perceptual_features") or []),
                body_state_before=dict(content.get("body_state_before") or {}),
                action_verb=str(content.get("action_verb") or "wait"),
                outcome_delta=dict(content.get("outcome_delta") or {}),
                target_id=content.get("target_id"),
                social_context=content.get("social_context")),
            metadata=EngramMetadata(timestamp=0)))
    return out


def forward(brain, batch, memories):
    engrams = build_engrams(memories)
    emb, mem_mask = (brain.memory_projector.project_engrams([engrams], max_memories=4, device="cpu")
                     if engrams else (None, None))
    inputs_embeds, attention_mask, positions = brain.build_prefix_inputs(
        batch, memory_embeds=emb, memory_mask=mem_mask)
    hidden = brain.model.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                    position_ids=positions).last_hidden_state
    q = brain.target_query_proj(hidden[:, -1, :]).unsqueeze(1)
    k = brain.target_entity_proj(hidden[:, 1:1 + brain.max_entities, :])
    scores = torch.sum(q * k, dim=-1) / (brain.d_model ** 0.5)
    scores = scores.masked_fill(~batch.entity_mask.to(scores.device), -1e9)
    logits = torch.cat([brain.null_target_logit.expand(1, 1), scores], dim=1)
    probs = torch.softmax(logits[0].detach(), dim=-1)
    return [float(value) for value in probs]


def argmax(values):
    return max(range(len(values)), key=lambda i: values[i])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=120)
    args = parser.parse_args()

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    from mochi.checkpoints import resolve_checkpoint
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity

    rows = []
    for seed in SEEDS:
        with gzip.open(CAPTURE_DIR / f"seed-{seed}-A.json.gz", "rt") as handle:
            captures = json.load(handle)
        for capture in captures:
            if len(rows) >= args.rows:
                break
            base = capture["batch"]
            slot_map = (base.get("slot_to_entity_id") or [[]])[0]
            mask = base["entity_mask"][0]
            live = [slot for slot in range(8) if mask[slot] and slot_map[slot]]
            if len(live) < 3:
                continue
            memories = capture["memories"] or []

            # uniform geometry: every live slot gets slot-0's spatial features
            uniform = copy.deepcopy(base)
            reference_features = list(base["spatial_features"][0][live[0]])
            for slot in live:
                uniform["spatial_features"][0][slot] = reference_features
            # permuted cues: reverse the cue assignment across live slots only
            permuted_cues = copy.deepcopy(uniform)
            for src, dst in zip(live, reversed(live)):
                permuted_cues["shape_ids"][0][dst] = base["shape_ids"][0][src]
                permuted_cues["color_ids"][0][dst] = base["color_ids"][0][src]
            permuted_cues_natural = copy.deepcopy(base)
            for src, dst in zip(live, reversed(live)):
                permuted_cues_natural["shape_ids"][0][dst] = base["shape_ids"][0][src]
                permuted_cues_natural["color_ids"][0][dst] = base["color_ids"][0][src]

            probs_a = forward(brain, build_batch(uniform), memories)
            probs_b = forward(brain, build_batch(permuted_cues), memories)
            probs_c = forward(brain, build_batch(permuted_cues_natural), memories)
            probs_natural = forward(brain, build_batch(base), memories)

            cue_of = {}
            for slot in live:
                cue_of[slot] = (int(base["shape_ids"][0][slot]), int(base["color_ids"][0][slot]))
            # slot that now holds the cue that used to sit in the argmax slot
            argmax_a = argmax(probs_a)
            target_cue = cue_of.get(argmax_a - 1) if 1 <= argmax_a <= 8 else None
            moved_slot = None
            if target_cue is not None:
                for slot, dst in zip(live, reversed(live)):
                    if dst + 1 <= 8 and permuted_cues["shape_ids"][0][dst] == target_cue[0] \
                            and permuted_cues["color_ids"][0][dst] == target_cue[1]:
                        moved_slot = dst + 1
                        break

            rows.append({
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "live_slots": [slot + 1 for slot in live],
                "n_live": len(live),
                "natural_argmax": argmax(probs_natural),
                "s4a_argmax": argmax_a,
                "s4a_probs": [round(p, 5) for p in probs_a],
                "s4b_argmax": argmax(probs_b),
                "s4b_probs": [round(p, 5) for p in probs_b],
                "s4b_prob_at_s4a_argmax": probs_b[argmax_a],
                "s4c_argmax": argmax(probs_c),
                "cue_moved_to_slot": moved_slot,
                "s4b_prob_at_moved_cue_slot": probs_b[moved_slot] if moved_slot else None,
            })

    # aggregate
    same_index_b = sum(1 for row in rows if row["s4b_argmax"] == row["s4a_argmax"])
    followed_cue = sum(1 for row in rows if row["cue_moved_to_slot"] and row["s4b_argmax"] == row["cue_moved_to_slot"])
    same_index_c = sum(1 for row in rows if row["s4c_argmax"] == row["natural_argmax"])
    # per-slot preference in the uniform-geometry reference: mean prob by slot index
    by_slot = {}
    for row in rows:
        for slot in row["live_slots"]:
            by_slot.setdefault(slot, []).append(row["s4a_probs"][slot])
    payload = {
        "checkpoint": identity,
        "note": ("Declared exploratory in protocol amendment A3. Synthetic input editing: geometry made "
                 "uniform, cues permuted. Not a creature's experience."),
        "rows": len(rows),
        "s4a_argmax_slot_counts": {str(k): sum(1 for r in rows if r["s4a_argmax"] == k)
                                   for k in sorted({r["s4a_argmax"] for r in rows})},
        "share_same_slot_index_s4b": round(same_index_b / len(rows), 4),
        "share_follows_cue_s4b": round(followed_cue / len(rows), 4),
        "share_same_slot_index_s4c": round(same_index_c / len(rows), 4),
        "mean_prob_by_slot_uniform_geometry": {str(slot): round(statistics.fmean(values), 5)
                                               for slot, values in sorted(by_slot.items())},
        "median_prob_at_s4a_argmax_after_permutation": round(statistics.median(
            row["s4b_prob_at_s4a_argmax"] for row in rows), 5),
        "records": rows,
    }
    (ARTIFACT_DIR / "slot_bias.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=1))
    print("wrote", ARTIFACT_DIR / "slot_bias.json")


if __name__ == "__main__":
    main()

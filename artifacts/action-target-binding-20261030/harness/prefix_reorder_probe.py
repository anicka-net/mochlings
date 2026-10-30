"""Exploratory probe declared in protocol amendment A1: does the causal channel open if the
memory block is moved BEFORE the entity block?

This is NOT a behaviour claim. The frozen weights were trained with memory AFTER the entity
block, so reordering also moves every later token's absolute position and any probability
change mixes "the channel opened" with "position embeddings no longer match". The only question
this probe answers is whether the entity term stops being identically zero, i.e. whether the
entity tokens can attend to memory at all once the order permits it.

Usage:
    python prefix_reorder_probe.py [--rows N]
"""

from __future__ import annotations

import argparse
import gzip
import json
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


def prefix_blocks(brain, batch, memories):
    """The runtime's own blocks, before concatenation."""
    body = brain.body_projector(batch.body_vector.to(brain.device))
    entities = brain.entity_projector(batch.shape_ids.to(brain.device),
                                     batch.color_ids.to(brain.device),
                                     batch.spatial_features.to(brain.device))
    caretaker = brain.caretaker_projector(batch.caretaker_vector.to(brain.device))
    working = brain.working_projector(batch.working_vector.to(brain.device))
    engrams = build_engrams(memories)
    if engrams:
        mem, mem_mask = brain.memory_projector.project_engrams([engrams], max_memories=4, device=brain.device)
    else:
        mem = torch.zeros((1, 4, brain.d_model), dtype=body.dtype, device=brain.device)
        mem_mask = torch.zeros((1, 4), dtype=torch.bool, device=brain.device)
    query = brain.action_query_embed.expand(1, 1, -1)
    return {
        "body": (body, torch.ones((1, 1), dtype=torch.bool)),
        "entities": (entities, batch.entity_mask.to(brain.device)),
        "caretaker": (caretaker, batch.caretaker_mask.to(brain.device)),
        "working": (working, torch.ones((1, 1), dtype=torch.bool)),
        "memory": (mem, mem_mask),
        "query": (query, torch.ones((1, 1), dtype=torch.bool)),
    }


def run_order(brain, batch, memories, order, entity_start_index):
    blocks = prefix_blocks(brain, batch, memories)
    embeds = torch.cat([blocks[name][0] for name in order], dim=1)
    mask = torch.cat([blocks[name][1] for name in order], dim=1).long()
    positions = torch.arange(embeds.size(1), device=brain.device).expand(embeds.size(0), -1).clone()
    hidden = brain.model.base_model(inputs_embeds=embeds, attention_mask=mask,
                                    position_ids=positions).last_hidden_state
    q = brain.target_query_proj(hidden[:, -1, :]).unsqueeze(1)
    k = brain.target_entity_proj(hidden[:, entity_start_index:entity_start_index + brain.max_entities, :])
    scale = brain.d_model ** 0.5
    scores = torch.sum(q * k, dim=-1) / scale
    return q, k, scores, hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=60)
    args = parser.parse_args()

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    from mochi.checkpoints import resolve_checkpoint
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity

    original = ["body", "entities", "caretaker", "working", "memory", "query"]
    reordered = ["body", "memory", "entities", "caretaker", "working", "query"]
    rows = []
    for seed in SEEDS:
        with gzip.open(CAPTURE_DIR / f"seed-{seed}-A.json.gz", "rt") as handle:
            captures = json.load(handle)
        for capture in captures:
            if len(rows) >= args.rows:
                break
            batch = build_batch(capture["batch"])
            memories = capture["memories"] or []

            for label, order, entity_index in (("original", original, 1), ("reordered", reordered, 5)):
                q_full, k_full, scores_full, _ = run_order(brain, batch, memories, order, entity_index)
                q_none, k_none, scores_none, _ = run_order(brain, batch, [], order, entity_index)
                entity_term = float((k_full - k_none).abs().max())
                query_term = float((q_full - q_none).abs().max())
                slot_delta = float((scores_full - scores_none).abs().max())
                rows.append({
                    "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                    "order": label,
                    "k_proj_max_delta": entity_term,
                    "q_proj_max_delta": query_term,
                    "slot_score_max_delta": slot_delta,
                })
    payload = {"checkpoint": identity, "rows": rows,
               "note": ("Exploratory (protocol amendment A1). Reordering the prefix moves every later "
                        "token's absolute position, so probability changes mix the opened channel with "
                        "position-embedding mismatch. Only the entity-term question is interpretable.")}
    (ARTIFACT_DIR / "prefix_reorder.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    for label in ("original", "reordered"):
        subset = [row for row in rows if row["order"] == label]
        worst_k = max(row["k_proj_max_delta"] for row in subset)
        nonzero = sum(1 for row in subset if row["k_proj_max_delta"] > 1e-9)
        print(f"{label:10s} rows={len(subset)} max|dk|={worst_k:.6f} rows_with_dk_nonzero={nonzero} "
              f"max|dq|={max(row['q_proj_max_delta'] for row in subset):.6f} "
              f"max|dscore|={max(row['slot_score_max_delta'] for row in subset):.6f}")
    print("wrote", ARTIFACT_DIR / "prefix_reorder.json")


if __name__ == "__main__":
    main()

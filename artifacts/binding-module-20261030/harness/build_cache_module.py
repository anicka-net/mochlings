"""Cache the frozen activations and the honest retrieval set for the bounded binding module.

One frozen forward per captured row — the creature's own retrieval, unmodified. For each row we store
what the module may see, and separately what only the evaluator may see.

Module-visible:
  entity_states (8,512)   frozen entity tokens, memory-independent (verified in the frozen study)
  query_state   (512)     frozen query for this row's genuine retrieval
  ent_features  (8,11)    shape one-hot, colour one-hot, rel_x, rel_y, distance -- encoder slots only
  entity_mask   (8)
  memories[]    vector (24) = EngramContent.to_vector(), verb, reward

Evaluator-only:
  eval_only.slot_ids / slot_classes / slot_cues, memories[].target_id, memories[].status

`target_id` stays out of the module's input path on purpose: the previous study preselected the
relevant memory by id, which the organism cannot do. Here a memory can only bind to an entity whose
**observable appearance** matches its remembered cue.

Nothing is trained here. Usage: python build_cache_module.py [--seeds 161 162 ...]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CAPTURE_DIR = ARTIFACT_DIR / "captures"


def repo_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "mochi").is_dir():
            return candidate
    raise RuntimeError("repository root not found: no `mochi` package above this file")


REPO = repo_root()
sys.path.insert(0, str(REPO))

from mochi.brain.causal import MochiCausalBrain  # noqa: E402
from mochi.checkpoints import resolve_checkpoint  # noqa: E402
from mochi.memory.engram import Engram, EngramContent, EngramMetadata  # noqa: E402
from mochi.perception.encoder import EncodedSensoryBatch  # noqa: E402

CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
SEEDS = list(range(161, 169))
MAX_DISTANCE = 15.0
FOODISH = ("berry", "star", "mote")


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


def run_frozen(brain, batch, memories):
    """Entity states (memory-independent) and the query state for this retrieval set."""
    engrams = build_engrams(memories)
    emb, mem_mask = (brain.memory_projector.project_engrams([engrams], max_memories=4, device="cpu")
                     if engrams else (None, None))
    inputs_embeds, attention_mask, positions = brain.build_prefix_inputs(
        batch, memory_embeds=emb, memory_mask=mem_mask)
    hidden = brain.model.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                    position_ids=positions).last_hidden_state
    entity_states = hidden[:, 1:1 + brain.max_entities, :].detach().clone()
    query_state = hidden[:, -1, :].detach().clone()
    return entity_states[0], query_state[0]


def memory_vector(content):
    features = list(content.get("perceptual_features") or [])
    while len(features) < 11:
        features.append(0.0)
    outcome = content.get("outcome_delta") or {}
    return EngramContent(
        perceptual_features=features[:11],
        body_state_before=dict(content.get("body_state_before") or {}),
        action_verb=str(content.get("action_verb") or "wait"),
        outcome_delta={"delta_energy": float(outcome.get("delta_energy", 0.0) or 0.0),
                       "delta_hunger": float(outcome.get("delta_hunger", 0.0) or 0.0),
                       "reward": float(outcome.get("reward", 0.0) or 0.0)},
        target_id=content.get("target_id"),
    ).to_vector()


def slot_class(entity_id):
    if entity_id is None:
        return "pad"
    if any(token in entity_id for token in FOODISH):
        return "food"
    if entity_id.startswith("mochi"):
        return "peer"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False,
                                                   repo_root=REPO))
    assert (getattr(brain, "checkpoint_identity", None) or {}).get("sha256") == CHECKPOINT

    records = []
    audit = {"rows": 0, "memories": 0, "memories_reward_nonzero": 0,
             "memories_success": 0, "memories_rejected": 0,
             "rows_positive_cue_match": 0, "rows_negative_cue_match": 0, "rows_conflict": 0}
    per_seed = {}
    for seed in args.seeds:
        with gzip.open(CAPTURE_DIR / f"seed-{seed}-A.json.gz", "rt") as handle:
            captures = json.load(handle)
        seed_rows = 0
        for capture in captures:
            batch = build_batch(capture["batch"])
            memories = capture.get("memories") or []
            entity_states, query_state = run_frozen(brain, batch, memories)

            ent_features = torch.zeros((8, 11), dtype=torch.float32)
            present_cues = set()
            for slot in range(8):
                if not bool(batch.entity_mask[0, slot]):
                    continue
                shape = int(batch.shape_ids[0, slot])
                colour = int(batch.color_ids[0, slot])
                ent_features[slot, shape] = 1.0
                ent_features[slot, 4 + colour] = 1.0
                ent_features[slot, 8:11] = batch.spatial_features[0, slot]
                present_cues.add((shape, colour))

            memory_entries = []
            cue_signs = {}
            for entry in memories:
                content = entry.get("content") or {}
                outcome = content.get("outcome_delta") or {}
                vector = memory_vector(content)
                shape = int(vector[0:4].argmax())
                colour = int(vector[4:8].argmax())
                status = str(outcome.get("status") or "")
                reward = float(outcome.get("reward", 0.0) or 0.0)
                memory_entries.append({
                    "vector": vector.half(),
                    "verb": str(content.get("action_verb") or "wait"),
                    "reward": reward,
                    "cue": (shape, colour),
                    "status": status,
                    "target_id": content.get("target_id"),
                })
                audit["memories"] += 1
                audit["memories_reward_nonzero"] += int(reward != 0.0)
                audit["memories_success"] += int(status == "success")
                audit["memories_rejected"] += int(status.startswith("rejected"))
                if (shape, colour) in present_cues:
                    sign = ("positive" if (status == "success" and reward > 0.0)
                            else "negative" if status.startswith("rejected") else "neutral")
                    cue_signs.setdefault((shape, colour), set()).add(sign)

            has_positive = any("positive" in signs for signs in cue_signs.values())
            has_negative = any("negative" in signs for signs in cue_signs.values())
            has_conflict = any({"positive", "negative"} <= signs for signs in cue_signs.values())
            audit["rows"] += 1
            audit["rows_positive_cue_match"] += int(has_positive)
            audit["rows_negative_cue_match"] += int(has_negative)
            audit["rows_conflict"] += int(has_conflict)
            seed_rows += 1

            slot_ids = list(capture["batch"].get("slot_to_entity_id", [[]])[0])
            records.append({
                "seed": seed,
                "actor": int(capture.get("actor", 0)),
                "tick": int(capture.get("tick", 0)),
                "entity_states": entity_states.half(),
                "query_state": query_state.half(),
                "entity_mask": batch.entity_mask[0].bool(),
                "ent_features": ent_features,
                "memories": memory_entries,
                "eval_only": {
                    "slot_ids": slot_ids,
                    "slot_classes": [slot_class(slot_ids[slot]) if slot < len(slot_ids) else "pad"
                                     for slot in range(8)],
                    "slot_cues": [(int(batch.shape_ids[0, slot]), int(batch.color_ids[0, slot]))
                                  if bool(batch.entity_mask[0, slot]) else None for slot in range(8)],
                },
            })
        per_seed[str(seed)] = seed_rows

    out_dir = ARTIFACT_DIR / "cache"
    out_dir.mkdir(exist_ok=True)
    torch.save(records, out_dir / "records.pt")
    digest = hashlib.sha256((out_dir / "records.pt").read_bytes()).hexdigest()
    manifest = {
        "checkpoint": {"id": "mvp-0.11", "sha256": CHECKPOINT},
        "base_model": "qyxu1994/instanton-childes-heavy",
        "captures": str(CAPTURE_DIR.relative_to(REPO)),
        "seeds": args.seeds,
        "rows": len(records),
        "per_seed_rows": per_seed,
        "cache_sha256_records": digest,
        "splits": {"train": [161, 162, 163, 164, 165], "val": [166], "test": [167, 168]},
        "audit": audit,
        "module_may_access": ["entity_states", "query_state", "ent_features", "entity_mask",
                              "memories[].vector", "memories[].verb", "memories[].reward"],
        "evaluator_only": ["eval_only.slot_ids", "eval_only.slot_classes", "eval_only.slot_cues",
                           "memories[].target_id", "memories[].status"],
    }
    (ARTIFACT_DIR / "cache-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(records), "cache_sha256_records": digest, "audit": audit}, indent=1))
    print("wrote", out_dir / "records.pt")


if __name__ == "__main__":
    main()

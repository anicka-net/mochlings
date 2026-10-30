"""Build the frozen-representation cache and audit the available genuine examples.

Nothing is trained here. For every captured row this script runs the frozen backbone once per memory
variant and stores ONLY the frozen activations the trainable heads will consume:

  entity_states   (8, 512)   frozen, memory-independent (verified in the binding study)
  query_state     (512)      frozen, per memory variant
  memory metadata            verb, reward, status, cue, target id, per memory slot

The cache is written under artifacts/binding-training-20261030/cache/ and is NOT committed (it is tens
of megabytes); the regeneration command and the manifest hashes are.

Variants (declared in the protocol):
  own        the recorded retrieval set, unchanged
  flip       the matched memory's reward set to +1.75 and status to "success" (counterfactual outcome)
  cue_swap   the matched memory's cue replaced by another present entity's cue
  drop       the matched memory removed from the retrieval set
  permute    entity block reversed across slots (E6); entity states are memory-independent, so this is
             produced by permuting the cached entity tensor, no forward pass needed

Usage:
    python build_cache.py [--seeds 161 162 ...] [--out cache]
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
CAPTURE_DIR = ARTIFACT_DIR / "captures"
def repo_root() -> Path:
    """Locate the repository root portably: the nearest ancestor holding the `mochi` package.

    Works from any checkout or git worktree; no absolute path is baked into the harness.
    """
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
VERBS = ("look", "approach", "retreat", "eat", "push", "wait")
FOODISH = ("berry", "herb")


def load_captures(seed, arm="A"):
    with gzip.open(CAPTURE_DIR / f"seed-{seed}-{arm}.json.gz", "rt") as handle:
        return json.load(handle)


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
    """Frozen activations only: entity states (memory-independent) and the query state."""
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


def live_entities(batch):
    distances = (batch.spatial_features[0, :, 2] * MAX_DISTANCE).tolist()
    mask = batch.entity_mask[0].tolist()
    live = []
    for slot, entity_id in enumerate(batch.slot_to_entity_id):
        if entity_id and mask[slot]:
            live.append({"slot": slot, "id": entity_id, "distance": distances[slot],
                         "shape": int(batch.shape_ids[0][slot]), "colour": int(batch.color_ids[0][slot])})
    return live


def matched_memory(memories, live):
    present = {entity["id"]: entity for entity in live}
    best = None
    for index, entry in enumerate(memories):
        target = (entry.get("content") or {}).get("target_id")
        if target in present and (best is None or present[target]["distance"] < best[1]["distance"]):
            best = (index, present[target], target)
    return best


def status_of(entry):
    return str(((entry.get("content") or {}).get("outcome_delta") or {}).get("status") or "")


def reward_of(entry):
    return float((((entry.get("content") or {}).get("outcome_delta") or {}).get("reward")) or 0.0)


def cue_of(entry):
    features = (entry.get("content") or {}).get("perceptual_features") or []
    if len(features) < 8:
        return None
    shape = features[0:4].index(1.0) if 1.0 in features[0:4] else 0
    colour = features[4:8].index(1.0) if 1.0 in features[4:8] else 0
    return (shape, colour)


def label_of(entry):
    """Outcome class from what the creature recorded, not from the simulator."""
    status = status_of(entry)
    if status == "success" and reward_of(entry) > 0:
        return "positive"
    if status.startswith("rejected"):
        return "negative"
    return "neutral"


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
    parser.add_argument("--out", default="cache")
    args = parser.parse_args()

    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False, repo_root=REPO))
    identity = getattr(brain, "checkpoint_identity", None) or {}
    assert identity.get("sha256") == CHECKPOINT, identity

    out_dir = ARTIFACT_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    audit = Counter()
    per_seed = {}
    for seed in args.seeds:
        seed_counts = Counter()
        for capture in load_captures(seed):
            batch = build_batch(capture["batch"])
            memories = capture["memories"] or []
            live = live_entities(batch)
            match = matched_memory(memories, live)
            if match is None:
                seed_counts["skipped_no_match"] += 1
                continue
            index, entity, target_id = match
            matched_slot = entity["slot"]
            entry = memories[index]

            entity_states, query_own = run_frozen(brain, batch, memories)

            # cue_swap: another present entity's cue
            others = [item for item in live if item["slot"] != matched_slot]
            other = min(others, key=lambda item: item["distance"]) if others else None

            def mem_vector(entry_value, reward, status):
                """The 24-dim content vector the creature's own engram projects to."""
                content = EngramContent(
                    perceptual_features=list(entry_value["content"].get("perceptual_features") or []),
                    body_state_before=dict(entry_value["content"].get("body_state_before") or {}),
                    action_verb=str(entry_value["content"].get("action_verb") or "wait"),
                    outcome_delta={"delta_energy": float((entry_value["content"].get("outcome_delta") or {}).get("delta_energy", 0.0)),
                                   "delta_hunger": float((entry_value["content"].get("outcome_delta") or {}).get("delta_hunger", 0.0)),
                                   "reward": float(reward)},
                    target_id=entry_value["content"].get("target_id"))
                return content.to_vector()

            def status_flag(status):
                if status == "success":
                    return 1.0
                if status.startswith("rejected"):
                    return -1.0
                return 0.0

            variants = {}
            variants["own"] = {"query": query_own, "label": label_of(entry),
                               "cue": cue_of(entry), "verb": entry["content"]["action_verb"],
                               "reward": reward_of(entry), "status": status_of(entry),
                               "target_slot": matched_slot, "target_id": target_id,
                               "mem_vector": mem_vector(entry, reward_of(entry), status_of(entry)),
                               "mem_verb": entry["content"]["action_verb"],
                               "mem_status_flag": status_flag(status_of(entry))}
            # flip: counterfactual favourable outcome on the same memory
            flipped = copy.deepcopy(memories)
            flipped[index]["content"]["outcome_delta"]["reward"] = 1.75
            flipped[index]["content"]["outcome_delta"]["status"] = "success"
            _, query_flip = run_frozen(brain, batch, flipped)
            variants["flip"] = {"query": query_flip, "label": "positive",
                                "cue": cue_of(entry), "verb": entry["content"]["action_verb"],
                                "reward": 1.75, "status": "success",
                                "target_slot": matched_slot, "target_id": target_id,
                               "mem_vector": mem_vector(flipped[index], 1.75, "success"),
                               "mem_verb": entry["content"]["action_verb"],
                               "mem_status_flag": 1.0}
            # cue_swap: same outcome attached to a different perceptual cue
            if other is not None:
                swapped = copy.deepcopy(memories)
                features = list(swapped[index]["content"]["perceptual_features"])
                while len(features) < 11:
                    features.append(0.0)
                features[0:4] = [1.0 if i == other["shape"] else 0.0 for i in range(4)]
                features[4:8] = [1.0 if i == other["colour"] else 0.0 for i in range(4)]
                swapped[index]["content"]["perceptual_features"] = features
                _, query_swap = run_frozen(brain, batch, swapped)
                variants["cue_swap"] = {"query": query_swap, "label": label_of(entry),
                                        "cue": (other["shape"], other["colour"]),
                                        "verb": entry["content"]["action_verb"],
                                        "reward": reward_of(entry), "status": status_of(entry),
                                        "target_slot": other["slot"], "target_id": other["id"],
                                        "mem_vector": mem_vector(swapped[index], reward_of(entry), status_of(entry)),
                                        "mem_verb": entry["content"]["action_verb"],
                                        "mem_status_flag": status_flag(status_of(entry))}
            # drop: matched memory removed
            dropped = [copy.deepcopy(item) for i, item in enumerate(memories) if i != index]
            _, query_drop = run_frozen(brain, batch, dropped)
            variants["drop"] = {"query": query_drop, "label": "neutral",
                                "cue": None, "verb": None, "reward": 0.0, "status": "",
                                "target_slot": None, "target_id": None,
                                "mem_vector": torch.zeros(24),
                                "mem_verb": "wait", "mem_status_flag": 0.0}

            cue_ids = torch.tensor([[
                int(batch.shape_ids[0, slot]) * 4 + int(batch.color_ids[0, slot])
                if batch.entity_mask[0, slot] else -1
                for slot in range(8)]], dtype=torch.long)[0]
            # Observable per-slot features for the binding adapter's entity side:
            # shape one-hot, colour one-hot, rel_x, rel_y, distance -- exactly what the encoder
            # gives the creature. No simulator truth.
            ent_features = torch.zeros((8, 11), dtype=torch.float32)
            for slot in range(8):
                if not batch.entity_mask[0, slot]:
                    continue
                shape = int(batch.shape_ids[0, slot])
                colour = int(batch.color_ids[0, slot])
                ent_features[slot, shape] = 1.0
                ent_features[slot, 4 + colour] = 1.0
                ent_features[slot, 8:11] = batch.spatial_features[0, slot]
            records.append({
                "seed": seed, "actor": capture.get("a"), "tick": capture.get("t"),
                "entity_states": entity_states.half(),          # fp16 to halve the cache
                "entity_mask": batch.entity_mask[0],
                "cue_ids": cue_ids,
                "ent_features": ent_features,
                "distances": (batch.spatial_features[0, :, 2] * MAX_DISTANCE),
                "slots": [item["id"] for item in live],
                "slot_classes": [slot_class(item["id"]) for item in live],
                "variants": {name: {"query": value["query"].half(),
                                    "label": value["label"], "cue": value["cue"],
                                    "verb": value["verb"], "reward": value["reward"],
                                    "status": value["status"], "target_slot": value["target_slot"],
                                    "target_id": value["target_id"],
                                    "mem_vector": value["mem_vector"],
                                    "mem_verb": value["mem_verb"],
                                    "mem_status_flag": value["mem_status_flag"]}
                             for name, value in variants.items()},
            })

            seed_counts[f"rows"] += 1
            seed_counts[f"label_{variants['own']['label']}"] += 1
            seed_counts[f"verb_{variants['own']['verb']}"] += 1
            seed_counts[f"class_{slot_class(entity['id'])}"] += 1
            if "cue_swap" in variants:
                seed_counts["has_cue_swap"] += 1
            audit["rows"] += 1
            audit[f"label_{variants['own']['label']}"] += 1
            audit[f"verb_{variants['own']['verb']}"] += 1
            audit[f"class_{slot_class(entity['id'])}"] += 1
            audit["n_live_sum"] += len(live)
            audit["n_competing_slots_sum"] += max(0, len(live) - 1)
        per_seed[str(seed)] = dict(seed_counts)

    torch.save(records, out_dir / "records.pt")
    manifest = {
        "checkpoint": identity,
        "base_commit": "591297a",
        "captures_source": "artifacts/negative-outcome-20261029/captures (PR #34, commit b212187, unmerged)",
        "seeds": args.seeds,
        "rows": len(records),
        "audit": dict(audit),
        "per_seed": per_seed,
        "variants": ["own", "flip", "cue_swap", "drop", "permute(logical)"],
        "splits": {"train": [161, 162, 163, 164, 165], "val": [166], "test": [167, 168]},
        "cache_sha256_records": hashlib.sha256((out_dir / "records.pt").read_bytes()).hexdigest(),
    }
    (ARTIFACT_DIR / "cache-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "per_seed"}, indent=1, sort_keys=True))
    print("wrote", out_dir / "records.pt", "and", ARTIFACT_DIR / "cache-manifest.json")


if __name__ == "__main__":
    main()

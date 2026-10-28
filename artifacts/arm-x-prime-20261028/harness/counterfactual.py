"""X' level-2 counterfactual: read-only replay of the child's eat decisions.

Level 2 of `docs/ARM-X-PRIME-PROTOCOL-20261028.md` §5: when the X' newborn makes an `eat`
decision that retrieved a positive eating engram, re-run that exact recorded input through
the same frozen checkpoint with **only the numeric reward field** of the eat engrams changed
to the real failure value (0.0). Nothing about the organism is touched: no live session, no
memory write, no reward change.

The `own` replay must reproduce the recorded raw probabilities before any flipped number is
believed; a mismatch is reported, not explained away.

Usage:
    python counterfactual.py traces/            # reads arm-X/seed-*.json.gz
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from mochi.brain.causal import MochiCausalBrain
from mochi.memory.engram import Engram, EngramContent, EngramMetadata
from mochi.perception.encoder import EncodedSensoryBatch


def build_batch(payload: Dict[str, Any]) -> EncodedSensoryBatch:
    def tensor(key: str, dtype: torch.dtype) -> torch.Tensor:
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
        slot_to_entity_id=payload.get("slot_to_entity_id") or [],
    )


def build_engrams(memories: List[Dict[str, Any]]) -> List[Engram]:
    out: List[Engram] = []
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


def verb_probabilities(brain: MochiCausalBrain, batch: EncodedSensoryBatch,
                       memories: List[Engram]) -> Dict[str, float]:
    if memories:
        embeds, mask = brain.memory_projector.project_engrams(
            [memories], max_memories=brain.max_retrieved_memories, device="cpu")
    else:
        embeds, mask = None, None
    verb_logits, _, _ = brain.forward_prefix_and_text(
        batch, memory_embeds=embeds, memory_mask=mask)
    probs = torch.softmax(verb_logits[0].detach().cpu(), dim=-1)
    return {verb.value: round(float(probs[i]), 6)
            for i, verb in enumerate(brain.verb_list)}


def make_brain() -> MochiCausalBrain:
    from mochi.checkpoints import resolve_checkpoint
    checkpoint = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(checkpoint)
    return brain


def is_eat(entry: Dict[str, Any]) -> bool:
    return str((entry.get("content") or {}).get("action_verb") or "").lower() == "eat"


def eat_reward(entry: Dict[str, Any]) -> float:
    return float(((entry.get("content") or {}).get("outcome_delta") or {}).get("reward") or 0.0)


def flip_reward(memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy the memory set, flipping only the numeric reward of eat engrams to failure."""
    out = json.loads(json.dumps(memories))
    for entry in out:
        if is_eat(entry):
            delta = entry.setdefault("content", {}).setdefault("outcome_delta", {})
            delta["reward"] = 0.0
    return out


def load_traces(directory: Path) -> List[Dict[str, Any]]:
    payloads = []
    for path in sorted(directory.glob("arm-X/seed-*.json.gz")):
        payloads.append(json.loads(gzip.decompress(path.read_bytes()).decode()))
    return payloads


def analyse(payloads: List[Dict[str, Any]], brain: MochiCausalBrain) -> Dict[str, Any]:
    rows = []
    for payload in payloads:
        for capture in payload.get("captures") or []:
            batch = build_batch(capture["batch"])
            own = build_engrams(capture["memories"])
            flipped = build_engrams(flip_reward(capture["memories"]))
            probs_own = verb_probabilities(brain, batch, own)
            probs_flip = verb_probabilities(brain, batch, flipped)
            recorded = capture.get("recorded_raw") or {}
            replay_error = max((abs(float(probs_own.get(k, 0.0)) - float(recorded.get(k, 0.0)))
                                for k in recorded), default=None)
            rows.append({
                "seed": payload["seed"],
                "tick": capture["t"],
                "actor": capture["a"],
                "eat_memories": sum(1 for m in capture["memories"] if is_eat(m)),
                "recorded_raw": recorded,
                "replay_error": round(replay_error, 8) if replay_error is not None else None,
                "eat_prob_own": probs_own.get("eat"),
                "eat_prob_reward_flip": probs_flip.get("eat"),
                "eat_delta": round(float(probs_flip.get("eat") or 0.0)
                                   - float(probs_own.get("eat") or 0.0), 6),
                "approach_prob_own": probs_own.get("approach"),
                "approach_prob_reward_flip": probs_flip.get("approach"),
            })
    return {"rows": rows}


def summarise(analysis: Dict[str, Any]) -> Dict[str, Any]:
    rows = analysis["rows"]
    if not rows:
        return {"captured_rows": 0, "note": "no child eat decision retrieved a positive eating engram"}
    deltas = [abs(row["eat_delta"]) for row in rows]
    return {
        "captured_rows": len(rows),
        "seeds": sorted({row["seed"] for row in rows}),
        "replay_error_max": max((row["replay_error"] for row in rows
                                 if row["replay_error"] is not None), default=None),
        "rows_moving_eat_by_more_than_0_01": sum(1 for d in deltas if d > 0.01),
        "median_abs_eat_delta": round(sorted(deltas)[len(deltas) // 2], 6),
        "max_abs_eat_delta": round(max(deltas), 6),
        "rows_where_flip_lowers_eat": sum(1 for row in rows if row["eat_delta"] < -0.01),
        "rows_where_flip_raises_eat": sum(1 for row in rows if row["eat_delta"] > 0.01),
        "rows": len(rows),
    }


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else
                     Path(__file__).resolve().parent.parent / "traces")
    payloads = load_traces(directory)
    if not payloads:
        raise SystemExit(f"no arm-X traces under {directory}")
    brain = make_brain()
    analysis = analyse(payloads, brain)
    summary = summarise(analysis)
    out = directory.parent / "counterfactual.json"
    out.write_text(json.dumps({"summary": summary, "rows": analysis["rows"]},
                              indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

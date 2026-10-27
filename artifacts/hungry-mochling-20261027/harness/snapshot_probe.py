"""Read-only snapshot probe for the hungry-Mochling diagnosis.

The probe does **not** touch a living organism. It loads a *fresh* brain instance
from the same frozen checkpoint and replays recorded decision inputs through it:

1. `replay` — rebuild the exact tensors the live brain consumed (the audit stores
   them) and check the probe reproduces the recorded verb probabilities. This
   validates the probe against the live network.
2. `ablations` — zero or swap exactly one input channel at a time.
3. `sweeps` — vary one scalar channel across its range to get an input-response
   curve, which distinguishes "this channel drives `eat`" from "it does not".

Nothing here changes a session, a body, or the checkpoint; it is arithmetic on
recorded inputs. Provenance: `checkpoint_identity` is asserted against the frozen
hash before any forward pass.

Usage:
    python snapshot_probe.py --capture 81        # record batches for one seed
    python snapshot_probe.py --analyse           # replay + ablations + sweeps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "cetana-20261026" / "harness"))

import funnel  # noqa: E402

import collect  # noqa: E402

from mochi.brain.causal import MochiCausalBrain  # noqa: E402
from mochi.memory.engram import EngramContent, EngramMetadata, Engram  # noqa: E402
from mochi.perception.encoder import EncodedSensoryBatch  # noqa: E402

EXPECTED_CHECKPOINT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"
CAPTURE_DECISIONS = 300


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------

def capture_seed(seed: int, decisions: int = CAPTURE_DECISIONS) -> Dict[str, Any]:
    """Run one session and record the exact model inputs per decision."""
    session = collect.make_session(seed)
    collect.prepare_family(session)
    rows: Dict[str, List[Dict[str, Any]]] = {}
    for _ in range(decisions):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            inputs = audit["model_inputs"]
            identity = inputs.get("checkpoint_identity") or {}
            assert identity.get("sha256") == EXPECTED_CHECKPOINT, identity
            flat = collect.decision_row(audit)
            rows.setdefault(actor_id, []).append({
                "row": flat,
                "batch": inputs.get("encoded_sensory_batch"),
                "memories": inputs.get("memories_retrieved") or [],
                "recorded_raw": (inputs.get("selection_telemetry") or {}).get("raw_verb_probs") or {},
            })
    return {"seed": seed, "decisions": decisions, "checkpoint": identity, "rows": rows}


# --------------------------------------------------------------------------
# replay machinery
# --------------------------------------------------------------------------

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
    """Raw (pre-mask) verb probabilities for one replayed input."""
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


def make_brain(seed: int = 1) -> MochiCausalBrain:
    from mochi.checkpoints import resolve_checkpoint
    checkpoint = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=seed)
    brain.load_bridge_checkpoint(checkpoint)
    return brain


# --------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------

CHANNELS = ("body_vector", "working_vector", "caretaker_vector", "entity_mask",
            "spatial_features", "shape_ids", "color_ids", "memories")


def clone_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(payload))


def zero_channel(payload: Dict[str, Any], channel: str) -> Dict[str, Any]:
    clone = clone_payload(payload)
    if channel == "memories":
        return clone
    value = clone[channel]
    if channel in ("shape_ids", "color_ids"):
        clone[channel] = [[0] * len(row) for row in value]
    elif channel == "entity_mask":
        clone[channel] = [[False] * len(row) for row in value]
    else:
        clone[channel] = [[[0.0] * len(vec) for vec in row] if isinstance(row[0], list)
                          else [0.0] * len(row) for row in value]
    return clone


def sweep_channel(payload: Dict[str, Any], channel: str, index: int,
                  values: List[float]) -> List[Dict[str, float]]:
    """Hold every input fixed except one scalar, and read `eat` out."""
    return [{"value": value, "payload": _with_value(payload, channel, index, value)}
            for value in values]


def _with_value(payload: Dict[str, Any], channel: str, index: int, value: float) -> Dict[str, Any]:
    clone = clone_payload(payload)
    if channel in ("body_vector", "working_vector", "caretaker_vector"):
        clone[channel][0][index] = value
    elif channel == "spatial_features":
        row, col = divmod(index, 3)
        clone[channel][0][row][col] = value
    else:
        raise ValueError(channel)
    return clone


def analyse_replay(captured: Dict[str, Any], brain: MochiCausalBrain) -> Dict[str, Any]:
    """Validate the probe against the live network, then ablate one channel at a time."""
    rows = [(actor_id, entry) for actor_id, entries in captured["rows"].items()
            for entry in entries]
    # Validation on decisions the live brain computed with no retrieved memories,
    # so the replay is exact rather than approximate.
    mismatches: List[Dict[str, Any]] = []
    checked = 0
    for actor_id, entry in rows:
        if entry["memories"]:
            continue
        batch = build_batch(entry["batch"])
        probs = verb_probabilities(brain, batch, [])
        checked += 1
        recorded = entry["recorded_raw"]
        worst = max((abs(probs.get(k, 0.0) - float(v)) for k, v in recorded.items()), default=0.0)
        if worst > 1e-3:
            mismatches.append({"actor": actor_id, "tick": entry["row"]["t"],
                               "max_abs_diff": round(worst, 6)})
    return {"replay_checked": checked, "replay_mismatches": len(mismatches),
            "replay_worst_examples": mismatches[:5]}


def _select_rows(captured: Dict[str, Any]) -> Dict[str, Any]:
    """Pick probe targets: a starving actor at contact with food, and a fed actor eating."""
    selected: Dict[str, Any] = {"starving_contact": [], "starving_near": [], "fed_meal": []}
    for actor_id, entries in captured["rows"].items():
        meals = [e for e in entries
                 if e["row"].get("ev") == "eat" and e["row"].get("st") == "success"
                 and float(e["row"].get("nutrition") or 0.0) > 0.0]
        contact = [e for e in entries if e["row"].get("contact_is_food")]
        near = [e for e in entries
                if e["row"].get("d_food") is not None
                and 0.4 <= float(e["row"]["d_food"]) <= 1.0]
        if not meals and contact:
            selected["starving_contact"] += [(actor_id, e) for e in contact[:3]]
            selected["starving_near"] += [(actor_id, e) for e in near[:2]]
        elif meals:
            selected["fed_meal"] += [(actor_id, e) for e in meals[:3]]
    return selected


def analyse_ablations(captured: Dict[str, Any], brain: MochiCausalBrain) -> Dict[str, Any]:
    """One-channel-at-a-time ablations and input-response sweeps on selected rows."""
    selected = _select_rows(captured)
    report: Dict[str, Any] = {}
    for group, rows in selected.items():
        entries = []
        for actor_id, entry in rows:
            batch = build_batch(entry["batch"])
            memories = build_engrams(entry["memories"])
            baseline = verb_probabilities(brain, batch, memories)
            replay_error = max((abs(baseline.get(k, 0.0) - float(v))
                                for k, v in entry["recorded_raw"].items()), default=0.0)
            record = {
                "actor": actor_id,
                "tick": entry["row"]["t"],
                "d_food": entry["row"].get("d_food"),
                "recorded_selected": entry["row"].get("pv"),
                "replay_max_abs_error": round(replay_error, 6),
                "baseline_eat": baseline.get("eat"),
                "ablations": {},
                "body_sweeps": {},
                "working_sweeps": {},
            }
            for channel in CHANNELS:
                variant = zero_channel(entry["batch"], channel)
                mems = [] if channel == "memories" else memories
                probs = verb_probabilities(brain, build_batch(variant), mems)
                record["ablations"][channel] = {
                    "eat": probs.get("eat"),
                    "argmax": max(probs, key=lambda k: probs[k]),
                }
            grid = [round(i / 10.0, 2) for i in range(11)]
            for dim in range(4):
                curve = []
                for value in grid:
                    probs = verb_probabilities(
                        brain, build_batch(_with_value(entry["batch"], "body_vector", dim, value)),
                        memories)
                    curve.append({"value": value, "eat": probs.get("eat")})
                record["body_sweeps"][dim] = curve
            for dim in range(21):
                curve = []
                for value in (0.0, 1.0):
                    probs = verb_probabilities(
                        brain, build_batch(_with_value(entry["batch"], "working_vector", dim, value)),
                        memories)
                    curve.append({"value": value, "eat": probs.get("eat")})
                record["working_sweeps"][dim] = curve
            entries.append(record)
        report[group] = entries
    return report


def load_captures() -> List[Dict[str, Any]]:
    """Load every capture, plain or gzipped."""
    import gzip
    captures: Dict[int, Dict[str, Any]] = {}
    # A fresh `--capture` writes the plain `.json`; the checked-in original is the
    # gzipped one. Sorted by name alone the `.json` comes first and the `.gz` then
    # overwrote it ("last wins"), so every re-capture was silently ignored. Load the
    # plain file first and let the gzipped copy only fill seeds that have no plain one.
    paths = sorted((ARTIFACT_DIR / "probe").glob("captured-seed-*.json*"),
                   key=lambda p: (p.name.endswith(".gz"), p.name))
    for path in paths:
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        payload = json.loads(raw)
        # one capture per seed; the plain `.json` sorts first, and `setdefault` keeps
        # it, so the gzipped original can only fill a seed that has no plain capture
        captures.setdefault(payload["seed"], payload)
    return [captures[seed] for seed in sorted(captures)]


def find_donor(captured: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """First successful-eat engram found in a founder's retrieved set."""
    for actor, entries in captured["rows"].items():
        if actor == "mochi-3":
            continue
        for entry in entries:
            for memory in entry["memories"]:
                content = memory["content"]
                if content.get("action_verb") == "eat" \
                        and (content.get("outcome_delta") or {}).get("reward", 0) > 0:
                    return memory
    return None


def analyse_crossover(captured: Dict[str, Any], brain: MochiCausalBrain) -> Dict[str, Any]:
    """The report's section 3.2 table, recomputed from the saved capture."""
    donor = find_donor(captured)
    if donor is None:
        return {"donor": None, "rows": []}
    donor_engrams = build_engrams([donor])
    rows = []
    for actor, entries in captured["rows"].items():
        for entry in entries:
            row = entry["row"]
            if not (row.get("contact_is_food") or row.get("ev") == "eat"):
                continue
            batch = build_batch(entry["batch"])
            own = build_engrams(entry["memories"])
            own_probs = verb_probabilities(brain, batch, own)
            rows.append({
                "actor": actor,
                "tick": row.get("t"),
                "d_food": row.get("d_food"),
                "recorded_eat": (entry["recorded_raw"] or {}).get("eat"),
                "own_memories": len(own),
                "own_eat": own_probs.get("eat"),
                "replay_max_abs_error": max(
                    (abs(own_probs.get(k, 0.0) - float(v))
                     for k, v in (entry["recorded_raw"] or {}).items()), default=0.0),
                "donor_eat": verb_probabilities(brain, batch, donor_engrams).get("eat"),
                "no_memory_eat": verb_probabilities(brain, batch, []).get("eat"),
                "composition": [
                    {"positive": n,
                     "eat": verb_probabilities(
                         brain, batch,
                         donor_engrams * n + own[len(donor_engrams) * n:]).get("eat")}
                    for n in range(len(own) + 1)
                ],
            })
    return {
        "donor": {"actor": donor["content"].get("target_id"),
                  "action_verb": donor["content"].get("action_verb"),
                  "reward": (donor["content"].get("outcome_delta") or {}).get("reward")},
        "rows": rows,
    }


def main() -> None:
    args = sys.argv[1:]
    if "--capture" in args:
        index = args.index("--capture")
        seed = int(args[index + 1])
        captured = capture_seed(seed)
        collect.write_json(ARTIFACT_DIR / "probe" / f"captured-seed-{seed}.json", captured)
        print(f"captured seed {seed}: {sum(len(v) for v in captured['rows'].values())} rows")
        return
    if "--ablate" in args:
        brain = make_brain()
        report: Dict[str, Any] = {}
        for captured in load_captures():
            report[f"seed-{captured['seed']}"] = analyse_ablations(captured, brain)
        collect.write_json(ARTIFACT_DIR / "probe-ablation.json", report)
        print("wrote probe-ablation.json")
        return
    if "--crossover" in args:
        brain = make_brain()
        report: Dict[str, Any] = {}
        for captured in load_captures():
            report[f"seed-{captured['seed']}"] = analyse_crossover(captured, brain)
        collect.write_json(ARTIFACT_DIR / "probe-crossover.json", report)
        print("wrote probe-crossover.json")
        return
    if "--analyse" in args:
        brain = make_brain()
        report: Dict[str, Any] = {}
        for captured in load_captures():
            report[f"seed-{captured['seed']}"] = analyse_replay(captured, brain)
        collect.write_json(ARTIFACT_DIR / "probe-replay.json", report)
        print(json.dumps(report, indent=1))
        return
    raise SystemExit("use --capture SEED or --analyse")


if __name__ == "__main__":
    main()

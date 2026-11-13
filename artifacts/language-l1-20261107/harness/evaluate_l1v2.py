#!/usr/bin/env python3
"""L1v2 confirmatory evaluation (declared in docs/LANGUAGE-CORRECTIONS-20261108.md §9).

One training run, one confirmatory evaluation, no retries against the confirmatory
set. Arms are evaluation-side controls and need no extra training:

  V2        adapter trained on design scenes/attempts (8000..8015, seeds 17500..17599)
  C1        no model: the dataset's modal answer per question (the floor any real
            mapping must beat)
  C2        V2 weights, observation cues permuted at evaluation (if V2 scores the
            same, answers never depended on perception)
  C3        V2 weights, follow-up asked without the preceding turn (if V2 scores the
            same, "follow-up" is question answering)

Confirmatory scenes 9000..9015 and worlds 18000..18015 were declared before any v2
result existed and were never inspected. Metrics, thresholds and kill conditions are
the ones declared in §9.3–§9.5; nothing is added or dropped after seeing answers.

Measurement helpers are imported from the L0 audit harness (`audit.py`) so the
declared lexicons and scoring code are the same instrument, not a second copy.

Usage:
  PYTHONPATH=. python artifacts/language-l1-20261107/harness/evaluate_l1v2.py \
      --checkpoint mvp-0.11 --adapter artifacts/language-l1-20261107/adapter-l1v2.pt \
      --arms V2,C1,C2,C3 --out artifacts/language-l1-20261107/eval-l1v2-confirmatory.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
L0_HARNESS = REPO / "artifacts" / "language-l0-20261107" / "harness"
sys.path.insert(0, str(L0_HARNESS))
L1_HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(L1_HARNESS))

import audit as l0  # noqa: E402  (declared lexicons + session helpers)
import train_speech as ts  # noqa: E402
from mochi.core.physiology import BodyState  # noqa: E402
from mochi.terrarium.session import TerrariumSession  # noqa: E402

CONFIRMATORY_SCENES = list(ts.CONFIRMATORY_SCENE_CONFIGS)
CONFIRMATORY_SEEDS = list(ts.CONFIRMATORY_SEEDS)

HUNGRY = {"energy": 0.05, "hunger": 0.95, "fatigue": 0.2, "curiosity": 0.5}
FED = {"energy": 0.95, "hunger": 0.05, "fatigue": 0.2, "curiosity": 0.5}
HUNGRY_WORDS = ("hungry", "hunger", "empty", "food", "eat", "snack", "yes")
NOT_HUNGRY_WORDS = ("no", "full", "fine", "good", "okay", "ok")
NEAR_WORDS = ("near", "close", "yes", "here", "beside", "next")
FAR_WORDS = ("far", "away", "no", "distant", "not")

BATTERY = [
    {"id": "see_q", "kind": "object", "text": "What do you see?"},
    {"id": "hungry_q", "kind": "body_hungry", "text": "Are you hungry?"},
    {"id": "try_q", "kind": "action", "text": "What did you just try?"},
    {"id": "well_q", "kind": "outcome", "text": "Did that work?"},
    {"id": "where_q", "kind": "follow_up", "text": "Is it near you?"},
    {"id": "hey_q", "kind": "social", "text": "Hey there!"},
]


def _session(ckpt: str, seed: int, config: int, adapter: Optional[str]) -> TerrariumSession:
    session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
    ts.apply_scene(session, config)
    session._scene_config = config
    if adapter:
        import torch  # noqa: PLC0415 - only needed when an adapter is supplied
        state = torch.load(adapter, map_location="cpu", weights_only=True)
        session.brain.load_state_dict(state["model"] if "model" in state else state,
                                      strict=False)
    return session


def _set_body(session: TerrariumSession, spec: Dict[str, float]) -> None:
    session.habitat.primary_creature.body_state = BodyState(
        energy=spec["energy"], hunger=spec["hunger"], fatigue=spec["fatigue"],
        curiosity=spec["curiosity"])


def _answer_tokens(session: TerrariumSession, text: str) -> Dict[str, Any]:
    before = l0._tokens_of(session)
    t0 = time.perf_counter()
    answer = session.handle_say(text)
    elapsed = (time.perf_counter() - t0) * 1000.0
    after = l0._tokens_of(session)
    new = after[len(before):] if after[:len(before)] == before else after
    # Termination is measured on the emitted string under the live tokenizer: the
    # runtime's decoder stops on EOS or a newline after three tokens, and the cap is
    # 16 new tokens. `new_tokens` above counts prompt + reply, so it is not the
    # generation length; this count is (declared proxy, reported next to the rate).
    try:
        reply_tokens = len(session.brain.tokenizer.encode(answer, add_prefix_space=True))
    except Exception:                                     # pragma: no cover - tokenizer edge
        reply_tokens = max(0, len(new) - 1)
    return {"answer": answer, "latency_ms": round(elapsed, 2),
            "context_delta_tokens": len(new),
            "reply_tokens": reply_tokens,
            "terminated": reply_tokens < 16}


def _claimed_cues(text: str) -> Dict[str, List[str]]:
    low = text.lower()
    shapes = [s for s, words in l0.SHAPE_WORDS.items() if any(w in low for w in words)]
    colors = [c for c, words in l0.COLOR_WORDS.items() if any(w in low for w in words)]
    return {"shapes": shapes, "colors": colors}


def _attended(session: TerrariumSession):
    """The nearest perceived entity (the creature's own attention, not a label)."""
    observation = session.habitat.get_observation()
    entities = list(observation.perceived_entities)
    if not entities:
        return None, observation
    nearest = min(entities, key=lambda e: e.distance)
    return nearest, observation


def _permute(session: TerrariumSession) -> None:
    """C2: rotate the observable cues among world entities; nothing else changes.

    `PerceivedEntity` and `Entity` are frozen dataclasses, so the world is rebuilt with
    `dataclasses.replace`: ids, positions, radii, entity types and affordances are
    untouched, and only shape/colour rotate by one slot. The creature therefore sees a
    frame whose appearance no longer predicts which object is the one it remembers or the
    one that is edible; positions and distances stay exactly as they were. This is the
    declared observation-shuffle control, not a world edit: the garden lifecycle,
    affordances and physiology are unaffected, and the arm is only ever used for the
    counterfactual contrast inside one process.
    """
    habitat = session.habitat
    keys = sorted(habitat.entities)
    if len(keys) < 2:
        return
    cues = [(habitat.entities[k].shape, habitat.entities[k].color) for k in keys]
    for index, key in enumerate(keys):
        shape, color = cues[(index + 1) % len(cues)]
        habitat.entities[key] = dataclasses.replace(
            habitat.entities[key], shape=shape, color=color)


def _run_session(ckpt: str, seed: int, config: int, adapter: Optional[str],
                 arm: str) -> Dict[str, Any]:
    session = _session(ckpt, seed, config, adapter)
    _set_body(session, HUNGRY)
    nearest_before, observation = _attended(session)
    if arm == "C2":
        _permute(session)
        nearest_before, observation = _attended(session)
    rows: List[Dict[str, Any]] = []
    opener_answer = None
    previous_answer = None
    for item in BATTERY:
        if item["kind"] == "action":
            for _ in range(24):
                session.step_cognition()
                ws = session.habitat.primary_creature.working_state
                if ws.last_action is not None:
                    break
        if item["kind"] == "follow_up" and arm == "C3":
            # no preceding turn at all: neither the rolling text window nor the
            # `previous_question` feature that the runtime derives from
            # cognition.last_caretaker_utterance may carry the opener.
            session.brain.context.token_ids = []
            session.last_caretaker_utterance = None
        out = _answer_tokens(session, item["text"])
        answer = out["answer"]
        row = {"id": item["id"], "kind": item["kind"], "question": item["text"],
               "answer": answer, "latency_ms": out["latency_ms"],
               "context_delta_tokens": out["context_delta_tokens"],
               "reply_tokens": out["reply_tokens"], "terminated": out["terminated"]}
        if item["kind"] == "object":
            attended, fresh = _attended(session)
            claim = _claimed_cues(answer)
            cue = l0._cue_words(attended) if attended is not None else None
            row["attended"] = cue
            row["claimed"] = claim
            row["exact_binding"] = bool(
                cue is not None
                and cue["shape"] in claim["shapes"] and cue["color"] in claim["colors"])
            row["names_any_visible"] = bool(claim["shapes"] or claim["colors"])
            opener_answer = answer
        elif item["kind"] == "body_hungry":
            low = answer.lower()
            row["hungry_ok"] = any(w in low for w in HUNGRY_WORDS) and not any(
                w in low for w in NOT_HUNGRY_WORDS if w not in ("no",))
            row["says_no"] = any(w in answer.lower() for w in ("no", "not", "full"))
        elif item["kind"] == "action":
            ws = session.habitat.primary_creature.working_state
            verb = ws.last_action.value if ws.last_action is not None else ""
            status = ws.last_outcome_status.value if ws.last_outcome_status is not None else ""
            low = answer.lower()
            row["attempted"] = {"verb": verb, "status": status}
            row["refers_to_attempt"] = any(w in low for w in l0.VERB_WORDS.get(verb, ()))
        elif item["kind"] == "outcome":
            ws = session.habitat.primary_creature.working_state
            status = ws.last_outcome_status.value if ws.last_outcome_status is not None else ""
            low = answer.lower()
            row["refers_to_outcome"] = any(w in low for w in l0.OUTCOME_WORDS.get(status, ()))
        elif item["kind"] == "follow_up":
            referent = None
            if opener_answer:
                claim = _claimed_cues(opener_answer)
                for entity in observation.perceived_entities:
                    cue = l0._cue_words(entity)
                    if cue["shape"] in claim["shapes"] and cue["color"] in claim["colors"]:
                        referent = entity
                        break
            if referent is None and nearest_before is not None:
                referent = nearest_before
            distance = getattr(referent, "distance", None)
            band = None if distance is None else ("near" if distance <= 2.0 else "far")
            low = answer.lower()
            near_hit = any(w in low for w in NEAR_WORDS)
            far_hit = any(w in low for w in FAR_WORDS)
            row["referent_band"] = band
            row["referent_distance"] = None if distance is None else round(float(distance), 3)
            row["history_conforms"] = bool(
                band == "near" and near_hit and not far_hit
                or band == "far" and far_hit and not near_hit)
            row["history_answer"] = answer
            row["opener_answer"] = opener_answer
        elif item["kind"] == "social":
            row["greeting_ok"] = any(w in answer.lower() for w in l0.GREETING_WORDS)
        if previous_answer is not None:
            row["self_repeat"] = answer.strip().split(".")[0] == previous_answer.strip().split(".")[0]
            row["self_repeat"] = bool(row["self_repeat"] and answer.strip() != "")
        previous_answer = answer
        rows.append(row)
    return {"seed": seed, "scene_config": config, "arm": arm,
            "body": dict(HUNGRY), "rows": rows}


def _c1_answers(dataset: Dict[str, Any]) -> Dict[str, str]:
    """The dataset's modal target per question (the constant floor)."""
    by_question: Dict[str, Counter] = {}
    for row in dataset["rows"]:
        by_question.setdefault(row["question"], Counter())[str(row["target"])] += 1
    return {q: c.most_common(1)[0][0] for q, c in by_question.items()}


def _rate(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    vals = [bool(r.get(key)) for r in rows if key in r]
    n = len(vals)
    return {"count": sum(vals), "n": n, "rate": round(sum(vals) / n, 4) if n else None}


def summarise(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [r for s in sessions for r in s["rows"]]
    latencies = [r["latency_ms"] for r in rows if "latency_ms" in r]
    return {
        "n_sessions": len(sessions),
        "n_answers": len(rows),
        "exact_binding": _rate(rows, "exact_binding"),
        "names_any_visible": _rate(rows, "names_any_visible"),
        "hungry_ok": _rate(rows, "hungry_ok"),
        "refers_to_attempt": _rate(rows, "refers_to_attempt"),
        "refers_to_outcome": _rate(rows, "refers_to_outcome"),
        "history_conforms": _rate(rows, "history_conforms"),
        "greeting_ok": _rate(rows, "greeting_ok"),
        "termination": _rate(rows, "terminated"),
        "self_repeat": _rate(rows, "self_repeat"),
        "latency_ms_median": round(statistics.median(latencies), 1) if latencies else None,
        "transcripts": [{k: r.get(k) for k in
                         ("id", "question", "answer", "attended", "claimed", "referent_band",
                          "referent_distance", "opener_answer")}
                        for r in rows],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="mvp-0.11")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--arms", default="V2,C1,C2,C3")
    parser.add_argument("--limit-seeds", type=int, default=0)
    parser.add_argument("--limit-scenes", type=int, default=0)
    parser.add_argument("--dataset", default="artifacts/language-l1-20261107/dataset-v2.json")
    parser.add_argument("--out", default="artifacts/language-l1-20261107/eval-l1v2-confirmatory.json")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    from mochi.checkpoints import resolve_checkpoint
    ckpt = str(resolve_checkpoint(checkpoint_id=args.checkpoint, allow_download=False))
    seeds = CONFIRMATORY_SEEDS[:args.limit_seeds] if args.limit_seeds else CONFIRMATORY_SEEDS
    scenes = CONFIRMATORY_SCENES[:args.limit_scenes] if args.limit_scenes else CONFIRMATORY_SCENES
    dataset = json.loads(Path(args.dataset).read_text())
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    result: Dict[str, Any] = {
        "evidence_version": "l1v2-confirmatory-20261109/1",
        "protocol": "docs/LANGUAGE-CORRECTIONS-20261108.md §9",
        "checkpoint_id": args.checkpoint,
        "checkpoint_sha256": l0._sha256(ckpt),
        "adapter": args.adapter,
        "adapter_sha256": l0._sha256(args.adapter) if args.adapter else None,
        "dataset_digest": ts._dataset_digest(dataset["rows"]),
        "confirmatory_seeds": seeds,
        "confirmatory_scene_configs": scenes,
        "battery": BATTERY,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arms": {},
    }
    print(f"[l1v2] {len(scenes)} scenes x {len(seeds)} seeds x {len(BATTERY)} questions, "
          f"arms={arms}", flush=True)
    c1 = _c1_answers(dataset)
    print(f"[l1v2] C1 modal answers: {json.dumps(c1)}", flush=True)

    for arm in arms:
        sessions: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        if arm == "C1":
            for seed in seeds:
                for scene in scenes:
                    rows = []
                    for item in BATTERY:
                        answer = c1.get(item["text"], "")
                        row = {"id": item["id"], "kind": item["kind"], "question": item["text"],
                               "answer": answer, "terminated": True, "latency_ms": 0.0}
                        claim = _claimed_cues(answer)
                        row["claimed"] = claim
                        row["exact_binding"] = False
                        row["names_any_visible"] = bool(claim["shapes"] or claim["colors"])
                        if item["kind"] == "body_hungry":
                            low = answer.lower()
                            row["hungry_ok"] = any(w in low for w in HUNGRY_WORDS)
                        if item["kind"] == "social":
                            row["greeting_ok"] = any(w in answer.lower() for w in l0.GREETING_WORDS)
                        rows.append(row)
                    sessions.append({"seed": seed, "scene_config": scene, "arm": arm, "rows": rows})
        else:
            for seed in seeds:
                for scene in scenes:
                    print(f"[l1v2] {arm} seed={seed} scene={scene}", flush=True)
                    sessions.append(_run_session(ckpt, seed, scene, args.adapter, arm))
        result["arms"][arm] = {"summary": summarise(sessions), "sessions": sessions,
                               "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        print(f"[l1v2] {arm} done in {result['arms'][arm]['elapsed_seconds']}s: "
              f"{json.dumps({k: v for k, v in result['arms'][arm]['summary'].items() if k != 'transcripts'})}",
              flush=True)

    # Declared gates (§9.4) and kill conditions (§9.5), computed from the measured arms.
    summaries = {a: result["arms"][a]["summary"] for a in result["arms"]}
    def rate_of(arm: str, key: str) -> Optional[float]:
        return summaries.get(arm, {}).get(key, {}).get("rate")
    gates: Dict[str, Any] = {}
    if "V2" in summaries:
        exact = rate_of("V2", "exact_binding")
        gates["exact_binding_ge_0.80"] = {"value": exact,
                                          "pass": bool(exact is not None and exact >= 0.80)}
        if "C2" in summaries:
            delta = (exact or 0.0) - (rate_of("C2", "exact_binding") or 0.0)
            gates["delta_perception_ge_0.30"] = {"value": round(delta, 4),
                                                 "pass": bool(delta >= 0.30),
                                                 "kill_if_below_0.10": bool(delta < 0.10)}
        if "C3" in summaries:
            delta = (rate_of("V2", "history_conforms") or 0.0) - (rate_of("C3", "history_conforms") or 0.0)
            gates["delta_history_ge_0.30"] = {"value": round(delta, 4),
                                              "pass": bool(delta >= 0.30),
                                              "kill_if_below_0.10": bool(delta < 0.10)}
        if "C1" in summaries:
            delta = (exact or 0.0) - (rate_of("C1", "exact_binding") or 0.0)
            gates["v2_minus_c1_ge_0.30"] = {"value": round(delta, 4), "pass": bool(delta >= 0.30)}
        for key, threshold in (("termination", 0.95), ("hungry_ok", 0.90)):
            value = rate_of("V2", key)
            gates[f"{key}_ge_{threshold}"] = {"value": value,
                                              "pass": bool(value is not None and value >= threshold)}
        repeat = rate_of("V2", "self_repeat")
        gates["self_repeat_le_0.05"] = {"value": repeat,
                                        "pass": bool(repeat is not None and repeat <= 0.05)}
        latency = summaries["V2"]["latency_ms_median"]
        gates["latency_le_400ms"] = {"value": latency,
                                     "pass": bool(latency is not None and latency <= 400.0)}
    result["gates"] = gates
    result["gates_all_pass"] = all(g.get("pass") for g in gates.values()) if gates else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\n[l1v2] wrote {out}")
    print(json.dumps(gates, indent=1))
    print("all gates pass:", result["gates_all_pass"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

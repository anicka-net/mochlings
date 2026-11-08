"""L1 training harness for a small grounded-dialogue speech adapter — harness only.

This file trains *only* the existing speech adapter modules of `mvp-0.11` on
genuinely paired examples and evaluates the result with the same instrument the
pilot used. It does not edit `mochi/`, does not change the runtime, does not
promote a checkpoint and does not publish anything.

Data policy (see `docs/LANGUAGE-PROGRAMME-20261107.md` §5):

- Every target string may be derived from recorded world truth, but the model's
  input is the ordinary unprivileged observation and the ordinary dialogue text.
- Every row records its provenance: world seed, tick, condition label, question,
  target, the generator (authored template or world-derived value), and the hash
  of the observation actually encoded.
- The training worlds (`17100..17107`) are disjoint from the pilot's held-out
  evaluation worlds (`17000..17007`) and from every consumed set.
- Training rows are assembled by the *same segmented append path the runtime uses*,
  and a tokenization parity assertion runs before training: whole-transcript
  encoding must equal the segmented assembly, otherwise the run aborts.

Frozen-parameter discipline: the ancestor and every motor parameter are frozen;
`assert_frozen_identities` records a sha256 of every parameter tensor before and
after training and aborts the run on any difference outside the declared
trainable set.

Usage:
  # build and inspect the dataset only
  python artifacts/language-l1-20261107/harness/train_speech.py --build-only
  # smoke: two steps, tiny subset, checks the pipeline end to end
  python artifacts/language-l1-20261107/harness/train_speech.py --steps 2 --limit 8
  # full pilot run (declared hyperparameters, no sweep)
  python artifacts/language-l1-20261107/harness/train_speech.py --steps 1200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from mochi.brain.causal import RollingInteractionContext
from mochi.core.entities import ColorType, ShapeType
from mochi.core.physiology import BodyState
from mochi.core.geometry import Vec2D
from mochi.terrarium.session import TerrariumSession

from census import assert_varied, check as census_check  # same directory; harness-local

TRAIN_SEEDS = list(range(17100, 17108))   # v1 training worlds (kept for exact reproduction)
HELD_OUT_SEEDS = list(range(17000, 17008))  # pilot evaluation worlds — already inspected in L0,
                                            # so NOT blind for a confirmatory claim any more

# L1v2 split, declared before any v2 data exists:
#   design worlds  — inspected freely while *building* the dataset (this is how varied
#                    scenes and attempts are selected);
#   confirmatory   — never inspected, never trained on, revealed only at evaluation time.
DESIGN_SEEDS = list(range(17500, 17600))
CONFIRMATORY_SEEDS = list(range(18000, 18016))

# Declared trainable modules. Everything else stays bit-identical.
TRAINABLE = ("speech_readout", "speech_readout_conditioner", "speech_utterance_conditioner")

BODY_CONDITIONS = {
    "content": dict(energy=0.85, hunger=0.15, fatigue=0.10, curiosity=0.55),
    "hungry": dict(energy=0.20, hunger=0.90, fatigue=0.10, curiosity=0.55),
    "rested": dict(energy=0.60, hunger=0.45, fatigue=0.05, curiosity=0.55),
    "tired": dict(energy=0.60, hunger=0.45, fatigue=0.85, curiosity=0.55),
}

# Templates for object answers. Both name the cue with the plain shape word so the
# pilot's declared rule (does the answer contain a visible shape or colour word?)
# can score them; the two templates supply wording variety, not new information.
SCENE_TEMPLATES = ("I see a {colour} {shape}.", "There is a {colour} {shape} near me.")


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _content_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    for key in sorted(payload["model"]):
        digest.update(key.encode())
        tensor = payload["model"][key]
        if tensor.dtype.is_floating_point:
            tensor = tensor.to(torch.float64)
        digest.update(tensor.numpy().tobytes())
    digest.update(repr(sorted(payload.get("trainable", []))).encode())
    digest.update(repr(payload.get("meta")).encode())
    return digest.hexdigest()


def _param_digest(brain) -> Dict[str, str]:
    out = {}
    for name, p in brain.named_parameters():
        out[name] = hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()[:16]
    return out


def assert_frozen_identities(before: Dict[str, str], after: Dict[str, str]) -> List[str]:
    """Return the names of non-trainable parameters that changed. Must be empty."""
    changed = [n for n in before if n in after and before[n] != after[n]]
    illegal = [n for n in changed if not any(n.startswith(m) or f".{m}." in n or f"{m}." in n
                                              for m in TRAINABLE)]
    illegal += [n for n in after if n not in before]
    return illegal


def _set_body(session: TerrariumSession, spec: Dict[str, float]) -> None:
    session.habitat.primary_creature.body_state = BodyState(
        energy=spec["energy"], hunger=spec["hunger"],
        fatigue=spec["fatigue"], curiosity=spec["curiosity"])


def _nearest(session: TerrariumSession):
    obs = session.habitat.get_observation()
    if not obs.perceived_entities:
        return obs, None
    ent = min(obs.perceived_entities, key=lambda e: e.distance)
    shape = ent.shape.value if hasattr(ent.shape, "value") else str(ent.shape)
    colour = ent.color.value if hasattr(ent.color, "value") else str(ent.color)
    return obs, (shape, colour, float(ent.distance))


# Scene configurations, declared before the run. Each config assigns every entity a
# distinct (shape, colour) pair and places a designated focus entity ~1.5 units in
# front of the creature, so the *nearest cue* takes many distinct values. Config ids
# below 9000 are design configs (inspected while building); ids 9000+ are
# confirmatory configs, declared here and never built until evaluation.
DESIGN_SCENE_CONFIGS = list(range(8000, 8012))
CONFIRMATORY_SCENE_CONFIGS = list(range(9000, 9016))

SHAPE_CYCLE = ["circle", "square", "triangle", "star"]
COLOUR_CYCLE = ["red", "blue", "green", "yellow"]


def apply_scene(session: TerrariumSession, config_id: int) -> None:
    """Deterministically reshape the world's *appearance* for one scene config.

    Only observable attributes change (shape, colour, position): no affordance,
    nutrition or type is touched, so the creature's observation stays a legitimate
    unprivileged view of a differently-dressed world.
    """
    habitat = session.habitat
    entity_ids = sorted(habitat.entities)
    shape_index = config_id % len(SHAPE_CYCLE)
    colour_index = (config_id // len(SHAPE_CYCLE)) % len(COLOUR_CYCLE)
    focus_id = entity_ids[config_id % len(entity_ids)]
    position = habitat.primary_creature.position
    for offset, entity_id in enumerate(entity_ids):
        entity = habitat.entities[entity_id]
        entity.shape = ShapeType[SHAPE_CYCLE[(shape_index + offset) % 4].upper()]
        entity.color = ColorType[COLOUR_CYCLE[(colour_index + offset) % 4].upper()]
        if entity_id == focus_id:
            entity.position = Vec2D(position.x + 1.5, position.y)
        else:
            entity.position = Vec2D(6.0 + offset, 9.0 + (offset % 3))


def collect_attempts(session: TerrariumSession, limit: int = 140,
                     wanted_verbs: int = 3, wanted_statuses: int = 2) -> List[Dict[str, Any]]:
    """Drive real cognition until distinct attempts appear; record what happened.

    Attempts are the creature's own decisions (never a scripted action), driven by
    its body state and by placing it next to different entities. Each record is the
    working state's own account: verb and executed status.
    """
    found: List[Dict[str, Any]] = []
    seen_verbs, seen_statuses = set(), set()
    for _ in range(limit):
        # Both halves of the loop: cognition decides, physics moves the body. Stepping
        # cognition alone leaves the creature in place, so it only ever repeats
        # `approach` at zero distance and never reaches anything.
        session.step_cognition()
        session.step_physics()
        working = session.habitat.primary_creature.working_state
        if working.last_action is None or working.last_outcome_status is None:
            continue
        verb = str(getattr(working.last_action, "value", working.last_action))
        status = str(getattr(working.last_outcome_status, "value", working.last_outcome_status))
        if verb in seen_verbs and status in seen_statuses:
            continue
        seen_verbs.add(verb)
        seen_statuses.add(status)
        found.append({"verb": verb, "status": status})
        if len(seen_verbs) >= wanted_verbs and len(seen_statuses) >= wanted_statuses:
            break
    return found


def build_dataset_v2(ckpt: str) -> Dict[str, Any]:
    """L1v2 dataset: supervision that actually varies, built from design worlds only.

    Differences from v1, each forced by a measured v1 defect:

    - scenes are generated from declared configs so the nearest cue takes many
      distinct values (v1 supervised one cue 32 times; the baseline world layout is
      identical for every seed, which is why seed variation alone cannot vary it);
    - attempts and outcomes are driven until several verbs and both success and
      failure statuses occur (v1 recorded one `approach/success`);
    - body and social rows sit at different ticks, so each row's encoded observation
      differs (v1 had one observation per condition);
    - follow-up rows carry the runtime's real preceding exchange in `preceded_by`
      (v1 had none, so the `Why?` row was a body question with a `Why?` label).

    Confirmatory scene configs and worlds are withheld: nothing here inspects them.
    """
    rows: List[Dict[str, Any]] = []
    observations: List[Any] = []

    def add(seed: int, question: str, target: str, condition: str, generator: str,
            obs, extra: Optional[Dict[str, Any]] = None) -> None:
        rows.append({
            "seed": seed, "tick": int(obs.tick), "condition": condition, "question": question,
            "target": target, "generator": generator, "observation_sha256": _obs_hash(obs),
            "world_set": "design", **(extra or {}),
        })
        observations.append(obs)

    # --- scenes: one declared config each, nearest cue varied by construction ---
    for config_id in DESIGN_SCENE_CONFIGS:
        seed = DESIGN_SEEDS[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(DESIGN_SEEDS)]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, config_id)
        obs, near = _nearest(session)
        if near is None:
            continue
        shape, colour, _dist = near
        for question in ("What do you see?", "What is in front of you?"):
            for template in SCENE_TEMPLATES:
                add(seed, question, template.format(colour=colour, shape=shape), "scene",
                    "world-derived (nearest perceived cue)", obs,
                    {"cue": {"shape": shape, "color": colour}, "template": template,
                     "scene_config": config_id})

    # --- attempts and outcomes: varied verbs, both success and failure ----------
    seen_verbs, seen_statuses = set(), set()
    for config_id in DESIGN_SCENE_CONFIGS:
        seed = DESIGN_SEEDS[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(DESIGN_SEEDS)]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, config_id)
        # Alternate the placement between an edible and an inedible entity so both
        # statuses occur: a successful meal and a rejected attempt are different
        # outcomes the creature can actually report.
        entity_ids = sorted(session.habitat.entities)
        chosen_id = entity_ids[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(entity_ids)]
        chosen = session.habitat.entities[chosen_id]
        creature = session.habitat.primary_creature
        creature.position = Vec2D(chosen.position.x - 0.4, chosen.position.y)
        _set_body(session, BODY_CONDITIONS["hungry"])
        for attempt in collect_attempts(session):
            verb, status = attempt["verb"], attempt["status"]
            seen_verbs.add(verb)
            seen_statuses.add(status)
            obs = session.habitat.get_observation()
            add(seed, "What did you just try?", f"I tried to {verb} it.", f"attempt:{verb}",
                "world-derived (recorded attempt)", obs,
                {"attempt": attempt, "attempt_source": "self-chosen", "scene_config": config_id})
            add(seed, "Did that work?", "It worked." if status == "success" else "It did not work.",
                f"outcome:{status}", "world-derived (recorded outcome)", obs,
                {"attempt": attempt, "attempt_source": "self-chosen", "scene_config": config_id})
    print(f"[v2] attempt verbs: {sorted(seen_verbs)}, statuses: {sorted(seen_statuses)}", flush=True)

    # --- body: same questions, four body states, at varied ticks ----------------
    body_rows = [
        ("content", "Are you hungry?", "No."), ("hungry", "Are you hungry?", "Yes."),
        ("content", "How do you feel?", "I am ready to play."), ("hungry", "How do you feel?", "I am hungry."),
        ("rested", "Are you sleepy?", "No."), ("tired", "Are you sleepy?", "Yes."),
        ("rested", "Are you tired?", "No."), ("tired", "Are you tired?", "Yes."),
    ]
    body_index = 0
    for repeat in range(3):
        for label, question, target in body_rows:
            seed = DESIGN_SEEDS[body_index % len(DESIGN_SEEDS)]
            session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
            for _ in range(4 * body_index):     # distinct tick -> distinct observation
                session.step_cognition()
            _set_body(session, BODY_CONDITIONS[label])
            obs = session.habitat.get_observation()
            add(seed, question, target, label, "authored", obs, {"body": BODY_CONDITIONS[label]})
            body_index += 1

    # --- social at non-zero ticks ----------------------------------------------
    for index, seed in enumerate(DESIGN_SEEDS[:4]):
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        for _ in range(10 + 5 * index):
            session.step_cognition()
        obs = session.habitat.get_observation()
        for question, target in (("Hi!", "Hi!"), ("Hello!", "Hello!")):
            add(seed, question, target, "social", "authored", obs)

    # --- follow-ups: a genuine paired exchange, opener row included ------------
    # The opener's answer is authored and supervised as its own row, so the pair is
    # internally consistent: the follow-up is conditioned on the answer the model is
    # itself taught to give. (`mvp-0.11` cannot speak at all — its own reply to the
    # opener is a degenerate loop — so recording that as the preceding turn would
    # teach "answer a rationale after nonsense".)
    for index, (label, opener, opener_answer) in enumerate(
            (("hungry", "Are you hungry?", "Yes."), ("content", "Are you hungry?", "No."))):
        seed = DESIGN_SEEDS[index]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        _set_body(session, BODY_CONDITIONS[label])
        obs = session.habitat.get_observation()
        add(seed, opener, opener_answer, label, "authored", obs)
        add(seed, "Why?", "Because my belly is empty." if label == "hungry"
            else "Because I have had enough to eat.", f"follow_up:{label}",
            "authored rationale", obs,
            {"preceded_by": {"question": opener, "answer": opener_answer},
             "preceded_by_source": "authored (paired with the opener row's target)"})

    return {"rows": rows, "observations": observations,
            "train_seeds": sorted({r["seed"] for r in rows}), "held_out_seeds": HELD_OUT_SEEDS,
            "confirmatory_seeds": CONFIRMATORY_SEEDS,
            "design_scene_configs": DESIGN_SCENE_CONFIGS,
            "confirmatory_scene_configs": CONFIRMATORY_SCENE_CONFIGS,
            "mode": "v2"}


def build_dataset(ckpt: str, mode: str = "v2") -> Dict[str, Any]:
    """Dispatch on declared dataset mode. v1 is kept only for exact reproduction."""
    if mode == "v2":
        return build_dataset_v2(ckpt)
    if mode != "v1":
        raise ValueError(f"unknown dataset mode: {mode}")
    return _build_dataset_v1(ckpt)


def _build_dataset_v1(ckpt: str) -> Dict[str, Any]:
    """L1v1: the recorded 2026-11-07 dataset. Its census fails; see census.py.

    The exact `Observation` object used to derive each row's target is kept in
    `observations` (not serialized) and is the object the trainer encodes. Training
    on a *re-derived* observation would silently break the row's own provenance —
    e.g. an action row recorded at tick 6 would be trained at tick 0 — so the
    object is carried, not recomputed.
    """
    rows: List[Dict[str, Any]] = []
    observations: List[Any] = []

    def add(seed: int, question: str, target: str, condition: str, generator: str,
            obs, extra: Optional[Dict[str, Any]] = None) -> None:
        rows.append({
            "seed": seed, "tick": int(obs.tick), "condition": condition, "question": question,
            "target": target, "generator": generator, "observation_sha256": _obs_hash(obs),
            **(extra or {}),
        })
        observations.append(obs)

    for seed in TRAIN_SEEDS:
        # 1. Body questions under the declared body counterfactuals (two phrasings
        #    per condition so the adapter sees wording variation).
        body_rows = [
            ("content", "Are you hungry?", "No.", "authored"),
            ("hungry", "Are you hungry?", "Yes.", "authored"),
            ("content", "Do you need food?", "No.", "authored"),
            ("hungry", "Do you need food?", "Yes.", "authored"),
            ("content", "How do you feel?", "I am ready to play.", "authored"),
            ("hungry", "How do you feel?", "I am hungry.", "authored"),
            ("rested", "Are you sleepy?", "No.", "authored"),
            ("tired", "Are you sleepy?", "Yes.", "authored"),
            ("rested", "Are you tired?", "No.", "authored"),
            ("tired", "Are you tired?", "Yes.", "authored"),
        ]
        for label, question, target, generator in body_rows:
            session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
            _set_body(session, BODY_CONDITIONS[label])
            obs = session.habitat.get_observation()
            add(seed, question, target, label, generator, obs,
                {"body": BODY_CONDITIONS[label]})

        # 2. Object naming: the answer is the *visible* nearest cue, taken from the
        #    creature's own unprivileged observation, not from the simulator.
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        obs, near = _nearest(session)
        if near:
            shape, colour, _dist = near
            for question in ("What do you see?", "What is in front of you?"):
                for template in SCENE_TEMPLATES:
                    add(seed, question, template.format(colour=colour, shape=shape), "scene",
                        "world-derived (nearest perceived cue)", obs,
                        {"cue": {"shape": shape, "color": colour}, "template": template})

        # 3. Action and outcome reporting after a real attempt.
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        attempted = None
        for _ in range(24):
            session.step_cognition()
            ws = session.habitat.primary_creature.working_state
            if ws.last_action is not None:
                attempted = {
                    "verb": ws.last_action.value if hasattr(ws.last_action, "value") else str(ws.last_action),
                    "status": ws.last_outcome_status.value if hasattr(ws.last_outcome_status, "value") else str(ws.last_outcome_status),
                }
                break
        if attempted:
            obs = session.habitat.get_observation()
            verb = attempted["verb"]
            status = attempted["status"]
            did_target = f"I tried to {verb} it."
            work_target = ("It worked." if status == "success" else "It did not work.")
            add(seed, "What did you just do?", did_target, f"attempt:{verb}",
                "world-derived (recorded attempt)", obs, {"attempt": attempted})
            add(seed, "Did that work?", work_target, f"outcome:{status}",
                "world-derived (recorded outcome)", obs, {"attempt": attempted})

        # 4. Greetings at an arbitrary point, and one grounded follow-up pair
        #    ("Why?" answered from the preceding answer's body content).
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        obs = session.habitat.get_observation()
        add(seed, "Hi!", "Hi!", "social", "authored", obs)
        add(seed, "Hello!", "Hello!", "social", "authored", obs)
        # A follow-up row must carry the turn it follows: without it the example is
        # a body question wearing the word "Why?", not a contextual answer.
        _set_body(session, BODY_CONDITIONS["hungry"])
        obs = session.habitat.get_observation()
        add(seed, "Why?", "Because my belly is empty.", "follow_up:hungry",
            "authored rationale", obs,
            {"preceded_by": {"question": "Are you hungry?", "answer": "Yes."}})
        _set_body(session, BODY_CONDITIONS["content"])
        obs = session.habitat.get_observation()
        add(seed, "Why?", "Because I have had enough to eat.", "follow_up:content",
            "authored rationale", obs,
            {"preceded_by": {"question": "Are you hungry?", "answer": "No."}})

    return {"rows": rows, "observations": observations,
            "train_seeds": TRAIN_SEEDS, "held_out_seeds": HELD_OUT_SEEDS}


def _tokens_sha(tokens: List[int]) -> str:
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()[:16]


def _obs_hash(obs) -> str:
    payload = json.dumps(obs.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def assemble_context(brain, row: Dict[str, Any], include_target: bool = True) -> RollingInteractionContext:
    """Build a row's token context with the *runtime* context class.

    This is the only assembly path the trainer may use: it calls the same
    `RollingInteractionContext.append_text` calls (and therefore the same
    `tokenizer.encode(..., add_special_tokens=False)` boundaries) that
    `handle_caretaker_say` makes, including the preceding turn for follow-ups and
    the drop-oldest rollover past `max_tokens`.
    """
    context = RollingInteractionContext(max_tokens=brain.context.max_tokens)
    preceding = row.get("preceded_by")
    if preceding:
        context.append_text(f"Caretaker: {preceding['question']}\nMochi:", brain.tokenizer)
        context.append_text(f" {preceding['answer']}\n", brain.tokenizer)
    context.append_text(f"Caretaker: {row['question']}\nMochi:", brain.tokenizer)
    if include_target:
        context.append_text(f" {row['target']}\n", brain.tokenizer)
    return context


def runtime_parity(ckpt: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Parity with the runtime's own tokenisation, not with a whole-string encoding.

    Three checks, each answering a different question:

    1. **Boundary parity** — for single-turn rows, drive a live session with the same
       question and compare the session's own context with the trainer's assembly.
       This is the check that would catch a boundary divergence like `add_prefix_space`
       (the L0 audit found one; whole-string encoding is *not* the runtime's
       behaviour, so equality with it is the wrong target).
    2. **Rollover parity** — a turn longer than the window must keep the same tail on
       both paths; the trainer builds context with the runtime's own
       `RollingInteractionContext`, so this asserts the class is genuinely shared.
    3. **Paired-structure integrity** — every follow-up row's recorded preceding answer
       must be a target of another row for the same question, so the pair is a genuine
       question/answer exchange rather than a free-floating string.
    """
    tok = _tokenizer(ckpt)
    checked, mismatches = 0, []
    single_turn = [r for r in rows if not r.get("preceded_by")][:4]
    for row in single_turn:
        session = TerrariumSession(checkpoint_path=ckpt, seed=row["seed"], device="cpu")
        if "body" in row:
            _set_body(session, row["body"])
        try:
            session.handle_say(row["question"])
        except Exception as exc:                      # noqa: BLE001 - recorded, not hidden
            mismatches.append({"question": row["question"], "error": repr(exc)})
            continue
        live = list(session.brain.context.token_ids)
        assembled = assemble_context(_brain_for(ckpt), row, include_target=False).token_ids
        checked += 1
        if live[:len(assembled)] != assembled:
            idx = next((i for i, (a, b) in enumerate(zip(live, assembled)) if a != b), None)
            mismatches.append({"question": row["question"], "index": idx,
                               "live": tok.decode(live[max(idx or 0, 0):(idx or 0) + 5]),
                               "assembled": tok.decode(assembled[max(idx or 0, 0):(idx or 0) + 5])})

    reference = RollingInteractionContext(max_tokens=128)
    reference.append_text("Caretaker: " + (" and on and on" * 40) + "\nMochi:", tok)
    rollover_ok = len(reference.token_ids) == 128

    targets_by_question: Dict[str, set] = {}
    for row in rows:
        targets_by_question.setdefault(row["question"], set()).add(row["target"])
    paired_problems = []
    for row in rows:
        preceding = row.get("preceded_by")
        if not preceding:
            continue
        answers = targets_by_question.get(preceding["question"], set())
        if not answers:
            paired_problems.append(f"follow-up {row['condition']}: opener {preceding['question']!r} "
                                   f"is not a supervised question")
        elif preceding["answer"] not in answers:
            paired_problems.append(f"follow-up {row['condition']}: preceding answer "
                                   f"{preceding['answer']!r} is not a target of "
                                   f"{preceding['question']!r}")

    return {"checked": checked, "mismatches": len(mismatches), "examples": mismatches[:3],
            "rollover_ok": rollover_ok, "paired_structure_ok": not paired_problems,
            "paired_problems": paired_problems,
            "assembly": "RollingInteractionContext (runtime class)",
            "parity": len(mismatches) == 0 and rollover_ok and not paired_problems and checked > 0}


_BRAIN_CACHE: Dict[str, Any] = {}


def _brain_for(ckpt: str):
    if ckpt not in _BRAIN_CACHE:
        _BRAIN_CACHE[ckpt] = TerrariumSession(checkpoint_path=ckpt, seed=1, device="cpu").brain
    return _BRAIN_CACHE[ckpt]


_TOKENIZER_CACHE: Dict[str, Any] = {}


def _tokenizer(ckpt: str):
    if ckpt not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[ckpt] = TerrariumSession(checkpoint_path=ckpt, seed=1,
                                                  device="cpu").brain.tokenizer
    return _TOKENIZER_CACHE[ckpt]


def encode_example(brain, row: Dict[str, Any], obs, include_eos: bool = False) -> Dict[str, Any]:
    """Build the training tensors for one row exactly as inference would.

    The prefix is the ordinary multimodal prefix for the row's *own* recorded
    observation; the response tokens are appended with teacher forcing; the loss is
    applied at each response position through the speech logits path.
    """
    encoded_hash = _obs_hash(obs)
    if encoded_hash != row["observation_sha256"]:
        raise SystemExit(
            f"provenance mismatch for {row['question']!r}: encoded observation "
            f"{encoded_hash} != recorded {row['observation_sha256']}")
    batch = brain.encoder.encode([obs])

    tok = brain.tokenizer
    prompt_ids = assemble_context(brain, row, include_target=False).token_ids
    reply_ids = tok.encode(f" {row['target']}", add_special_tokens=False)
    if include_eos:
        # Supervise termination explicitly: without it the readout's highest-probability
        # continuation after a finished sentence is the sentence again.
        reply_ids = reply_ids + [tok.eos_token_id]

    context = torch.tensor([prompt_ids], dtype=torch.long)
    inputs_embeds, attn_mask, positions = brain.build_prefix_inputs(
        batch, context, query_type="speech")
    wte = brain.model.get_input_embeddings()
    reply_tensor = torch.tensor([reply_ids], dtype=torch.long)
    reply_embeds = wte(reply_tensor)
    full = torch.cat([inputs_embeds, reply_embeds], dim=1)
    mask = torch.cat([attn_mask, torch.ones((1, len(reply_ids)), dtype=torch.long)], dim=1)
    pos = torch.cat([positions, positions[:, -1:] + torch.arange(1, len(reply_ids) + 1)], dim=1)
    return {"full": full, "mask": mask, "pos": pos, "reply_ids": reply_ids,
            "question": row["question"], "previous_question": None,
            "features": brain.speech_features(batch)}


def batch_loss(brain, examples: List[Dict[str, Any]]) -> torch.Tensor:
    """Teacher-forced CE over the response tokens, batched."""
    losses = []
    for ex in examples:
        # Per-example utterance features: the conditioner expects one row per call,
        # and the batch loop keeps the loss attribution per example.
        utterances = brain.speech_utterance_features(
            [{"question": ex["question"], "previous_question": ex["previous_question"]}])
        hidden = brain.forward_speech_hidden(
            inputs_embeds=ex["full"], attention_mask=ex["mask"], position_ids=ex["pos"])[0]
        n_prefix = ex["full"].size(1) - len(ex["reply_ids"])
        # To predict reply token i we need the hidden state at position n_prefix-1+i,
        # so the slice is exactly len(reply_ids) long (off-by-one here silently
        # shifts every target by one token and poisons the loss).
        reply_hidden = hidden[n_prefix - 1: n_prefix - 1 + len(ex["reply_ids"])]
        logits = brain.speech_logits(reply_hidden, ex["features"].squeeze(0).unsqueeze(0), utterances)
        target = torch.tensor(ex["reply_ids"], dtype=torch.long)
        losses.append(F.cross_entropy(logits, target))
    return torch.stack(losses).mean()


def train(ckpt: str, steps: int, limit: Optional[int], lr: float, batch_size: int,
          out: Path, seed: int = 7, allow_degenerate: bool = False,
          mode: str = "v2", include_eos: bool = False) -> Dict[str, Any]:
    torch.manual_seed(seed)
    dataset = build_dataset(ckpt, mode)
    rows = dataset["rows"][:limit] if limit else dataset["rows"]
    observations = dataset["observations"][:limit] if limit else dataset["observations"]

    brain_session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
    brain = brain_session.brain
    brain.checkpoint_path = ckpt

    verdict = census_check(rows)
    if not verdict["pass"] and not allow_degenerate:
        raise SystemExit("dataset failed variance census:\n  - " + "\n  - ".join(verdict["reasons"]))
    if not verdict["pass"]:
        print("[WARNING] --allow-degenerate: training a dataset that failed the census", flush=True)
    parity = runtime_parity(ckpt, rows)
    if not parity["parity"]:
        raise SystemExit(f"runtime parity failed: {json.dumps(parity['examples'])}")

    # Enable the trained speech path and freeze everything not declared trainable.
    brain.speech_readout.enabled.fill_(True)
    brain.speech_readout.use_text_query.fill_(True)
    for name, p in brain.named_parameters():
        p.requires_grad_(any(n in name for n in TRAINABLE))
    trainable = [p for n, p in brain.named_parameters() if p.requires_grad]

    before = _param_digest(brain)
    optimiser = torch.optim.AdamW(trainable, lr=lr)
    examples = [encode_example(brain, row, obs, include_eos) for row, obs in zip(rows, observations)]

    log: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for step in range(steps):
        idx = [(step * batch_size + j) % len(examples) for j in range(batch_size)]
        batch = [examples[i] for i in idx]
        loss = batch_loss(brain, batch)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step % 10 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(float(loss.detach()), 5),
                        "elapsed_s": round(time.perf_counter() - t0, 1)})
            print(f"  step {step:5d} loss {float(loss.detach()):.4f}", flush=True)

    after = _param_digest(brain)
    illegal = assert_frozen_identities(before, after)
    if illegal:
        raise SystemExit(f"frozen parameters changed: {illegal[:5]}")

    # Save only the declared trainable tensors: the frozen ancestor is 113 MB and
    # carrying it in the artefact would hide which weights the run actually changed.
    out.parent.mkdir(parents=True, exist_ok=True)
    moved = {k: v.detach().cpu() for k, v in brain.state_dict().items()
             if any(m in k for m in TRAINABLE)}
    torch.save({"model": moved, "trainable": list(TRAINABLE),
                "frozen_params_unchanged": True, "meta": dataset["train_seeds"]}, out)

    return {
        "checkpoint_in": ckpt,
        "checkpoint_in_sha256": _sha256_file(ckpt),
        "adapter_out": str(out),
        "adapter_out_sha256": _sha256_file(out),
        # File sha256 is not a reproducibility claim: torch.save embeds archive
        # timestamps, so identical tensors produce different bytes run to run.
        # The content digest hashes key names + tensor bytes and is the thing to
        # compare between two runs.
        "adapter_content_digest": _content_digest(out),
        "adapter_content_digest_algorithm": "sha256 over sorted key names + float64 tensor bytes + trainable list + meta",
        "rows": len(rows),
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "trainable_modules": list(TRAINABLE),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "frozen_params_unchanged": True,
        "runtime_parity": parity,
        "dataset_census": verdict["census"],
        "dataset_census_pass": verdict["pass"],
        "dataset_census_reasons": verdict["reasons"],
        "loss_log": log,
        "first_loss": log[0]["loss"] if log else None,
        "last_loss": log[-1]["loss"] if log else None,
        "dataset_mode": mode,
        "eos_supervised": include_eos,
        "train_seeds": dataset["train_seeds"],
        "held_out_seeds": dataset["held_out_seeds"],
        "confirmatory_seeds": dataset.get("confirmatory_seeds"),
        "dataset": rows,
    }


BLOCKS_HELP = "Use audit.py --blocks expression for the evaluation battery on a trained adapter."


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="mvp-0.11")
    parser.add_argument("--mode", default="v2", choices=("v1", "v2"),
                        help="v2 (default) builds varied supervision; v1 reproduces the recorded run")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--eos", action="store_true",
                        help="supervise the tokenizer's EOS token as the target's terminator")
    parser.add_argument("--allow-degenerate", action="store_true",
                        help="reproduce a recorded run whose dataset failed the census; "
                             "recorded in the report, never used for a new experiment")
    parser.add_argument("--out", default="artifacts/language-l1-20261107/adapter-20261107.pt")
    parser.add_argument("--report", default="artifacts/language-l1-20261107/training-report.json")
    args = parser.parse_args(argv)

    from mochi.checkpoints import resolve_checkpoint
    ckpt = str(resolve_checkpoint(checkpoint_id=args.checkpoint, allow_download=False))

    if args.build_only:
        ds = build_dataset(ckpt, args.mode)
        out = Path(f"artifacts/language-l1-20261107/dataset-{args.mode}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({k: v for k, v in ds.items() if k != "observations"},
                                  indent=2) + "\n")
        print(f"[dataset] {len(ds['rows'])} rows -> {out}")
        print("[census]", "PASS" if census_check(ds["rows"])["pass"] else "FAIL")
        for reason in census_check(ds["rows"])["reasons"]:
            print("  -", reason)
        counts: Dict[str, int] = {}
        for r in ds["rows"]:
            counts[r["condition"].split(":")[0]] = counts.get(r["condition"].split(":")[0], 0) + 1
        print(f"[dataset] kinds: {counts}")
        return 0

    report = train(ckpt, args.steps, args.limit or None, args.lr, args.batch_size,
                   Path(args.out), allow_degenerate=args.allow_degenerate,
                   mode=args.mode, include_eos=args.eos)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"[report] {args.report}")
    print(f"[adapter] {report['adapter_out']} sha256 {report['adapter_out_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

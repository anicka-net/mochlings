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
  and a parity assertion runs before training: the trainer's assembly is compared with
  the runtime's own context over single and multi-turn sequences (including the
  preceding question, the preceding answer and a rollover that is checked by token
  content, not by window length). Whole-string tokenizer equality is explicitly *not*
  the target: the L0 audit found the tokenizer diverges from it at index 13.
- Every row declares a `fact`, and the census refuses a dataset in which one identical
  input supervises two different facts.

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

from census import assert_varied, check as census_check, dataset_digest as _dataset_digest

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
# `speech_ground_head` is the grounded vocabulary bias introduced after the
# 2026-11-13 probe diagnosis (the old pre-Tanh condition injection saturated
# the readout bottleneck); it is zero-initialized, so legacy checkpoints
# without it behave identically. `speech_body_conditioner` is trainable so
# body state reaches decoding through its own normalized source: inside the
# flattened features it is 4 of 145 dimensions, which measured too weak a
# signal for the body questions (first-token CE 1.76 after 2000 steps).
TRAINABLE = ("speech_readout", "speech_readout_conditioner", "speech_utterance_conditioner",
             "speech_ground_head", "speech_body_conditioner", "speech_referent_attention")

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

# One phrasing per verb the runtime can emit. `I tried to wait it.` was the v2 draft's
# template applied blindly to every verb; the phrases below are grammatical for each.
ATTEMPT_PHRASES = {
    "look": "I looked around.",
    "approach": "I walked up to it.",
    "retreat": "I moved away.",
    "eat": "I tried to eat it.",
    "push": "I tried to push it.",
    "wait": "I waited.",
}

# Declared distance bands for the history counterfactuals. The creature's reach is 1.0
# and its contact threshold 0.25, so `near` is deliberately outside touching distance:
# the answer is about where the named object is, not about whether it is held.
NEAR_MAX = 2.0
FAR_MIN = 5.0
HISTORY_QUESTION = "Is it near you?"
HISTORY_NEAR = "Yes, it is near me."
HISTORY_FAR = "No, it is far away."
HISTORY_OPENER = "What do you see?"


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


# Scene configurations, declared before the run.
#
# 16 design configs (8000..8015) were inspected while building the dataset; 16
# confirmatory configs (9000..9015) are declared here and are not built until the
# confirmation run. Both ranges are 16 consecutive ids, which matters: the generator
# below depends only on `config_id % 16`, so each range covers all sixteen residues and
# its sixteen scenes are therefore pairwise distinct **by construction** rather than by
# inspection. The earlier design was degenerate in exactly the way that matters: because
# shape and colour indices were offset copies of the same index, the focus shape could
# only ever be circle or triangle, and every scene held each cue twice (config 8000
# contained a near red circle and a second, far red circle), so "which object is near?"
# had no unique referent.
DESIGN_SCENE_CONFIGS = list(range(8000, 8016))
CONFIRMATORY_SCENE_CONFIGS = list(range(9000, 9016))

SHAPE_CYCLE = ["circle", "square", "triangle", "star"]
COLOUR_CYCLE = ["red", "blue", "green", "yellow"]

FOCUS_DISTANCE = 1.5
FOCUS_DIRECTIONS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))   # E, N, W, S
NON_FOCUS_POSITIONS = tuple((6.0 + i, 9.0 + (i % 3)) for i in range(8))
WORLD_ENTITY_COUNT = 8


def scene_grid(config_id: int) -> Tuple[int, int, int, int]:
    """The counterbalanced scene parameters for one config id.

    Four factors are derived from the config independently rather than as offsets of a
    single index:

    - shape   = id % 4                  → all four shapes across any 16 consecutive ids;
    - colour  = (id // 4) % 4           → orthogonal to shape: every shape/colour pair
                                          occurs exactly once per 16 ids;
    - identity= (id * 5 + 3) % 8        → every focus entity twice per 16 ids, and two
                                          distinct identities within each shape;
    - direction = (colour + shape) % 4  → all four focus directions within each shape
                                          *and* within each colour.
    """
    g = config_id % 16
    shape_index = g % 4
    colour_index = g // 4
    identity = (g * 5 + 3) % 8
    direction = (colour_index + shape_index) % 4
    return shape_index, colour_index, identity, direction


def focus_cue(config_id: int) -> Tuple[str, str]:
    """The (shape, colour) the focus entity carries for this config id."""
    shape_index, colour_index, _identity, _direction = scene_grid(config_id)
    return SHAPE_CYCLE[shape_index], COLOUR_CYCLE[colour_index]


def scene_cues(config_id: int) -> List[Tuple[str, str]]:
    """Eight distinct cues, with the config's own focus cue at its own entity index.

    Uniqueness is the property the referent-distance supervision depends on: if two
    entities in one frame share a cue, "is *it* near you?" has no unique referent.
    """
    shape_index, colour_index, identity, _direction = scene_grid(config_id)
    focus = (SHAPE_CYCLE[shape_index], COLOUR_CYCLE[colour_index])
    every = [(shape, colour) for shape in SHAPE_CYCLE for colour in COLOUR_CYCLE]
    others = [cue for cue in every if cue != focus]
    stride = (1, 2, 4, 7)[config_id % 4]        # coprime with len(others)=15 → distinct
    picked = [others[(k * stride) % len(others)] for k in range(WORLD_ENTITY_COUNT - 1)]
    return picked[:identity] + [focus] + picked[identity:]


def _verify_scene(session: TerrariumSession, config_id: int) -> None:
    """Assert the declared properties of a generated scene before it supervises anything."""
    habitat = session.habitat
    entity_ids = sorted(habitat.entities)
    cues = [(_cue_of(habitat.entities[eid])[0], _cue_of(habitat.entities[eid])[1])
            for eid in entity_ids]
    if len(set(cues)) != WORLD_ENTITY_COUNT:
        raise SystemExit(f"scene {config_id}: cues are not unique ({len(set(cues))} of "
                         f"{WORLD_ENTITY_COUNT} distinct): {cues}")
    _shape_index, _colour_index, identity, _direction = scene_grid(config_id)
    if cues[identity] != focus_cue(config_id):
        raise SystemExit(f"scene {config_id}: entity {identity} does not carry the focus cue")
    creature = habitat.primary_creature.position
    focus_distance = habitat.entities[entity_ids[identity]].position.distance_to(creature)
    if not (0.0 < focus_distance <= NEAR_MAX):
        raise SystemExit(f"scene {config_id}: focus distance {focus_distance} is not near")
    for offset, entity_id in enumerate(entity_ids):
        if offset == identity:
            continue
        distance = habitat.entities[entity_id].position.distance_to(creature)
        if distance < FAR_MIN:
            raise SystemExit(f"scene {config_id}: non-focus entity {entity_id} at "
                             f"{distance} is inside the far band")
    obs = habitat.get_observation()
    for cue in cues:
        matching = [e for e in obs.perceived_entities if _perceived_cue(e) == cue]
        if len(matching) != 1:
            raise SystemExit(f"scene {config_id}: cue {cue} matches {len(matching)} "
                             f"perceived entities, not exactly one")


def _cue_of(entity) -> Tuple[str, str]:
    return (str(getattr(entity.shape, "value", entity.shape)),
            str(getattr(entity.color, "value", entity.color)))


def _perceived_cue(perceived) -> Tuple[str, str]:
    return (str(getattr(perceived.shape, "value", perceived.shape)),
            str(getattr(perceived.color, "value", perceived.color)))


GREETING_EXCHANGE = {"question": "Hi!", "answer": "Hi!"}


def _scene_opener(frame) -> Optional[Dict[str, str]]:
    """A true `What do you see?` exchange for one frame, for context variants.

    The opener's answer is the frame's own nearest perceived cue in the
    dataset's supervised wording, so the preceding exchange is a real,
    in-frame-true dialogue turn — the same kind of context the runtime's
    rolling window carries when a later question arrives. The first grounded
    run (2026-11-13) collapsed exactly here: only the history rows ever carried
    a preceding exchange, so at evaluation time any context at all switched
    the model into follow-up mode ("No, it is far away.") for every question.
    """
    entities = list(getattr(frame, "perceived_entities", []) or [])
    if not entities:
        return None
    nearest = min(entities, key=lambda e: e.distance)
    shape, colour = _perceived_cue(nearest)
    return {"question": HISTORY_OPENER,
            "answer": SCENE_TEMPLATES[0].format(colour=colour, shape=shape)}


def _context_extra(opener: Optional[Dict[str, str]],
                   source: str = "world-derived (true nearest cue of this frame)") -> Dict[str, Any]:
    return {"preceded_by": opener, "preceded_by_source": source}


def _add_with_context(add, seed, question, target, condition, generator, fact, frame,
                     base_extra: Dict[str, Any], opener: Optional[Dict[str, str]],
                     with_context: bool = True,
                     context_source: str = "world-derived (true nearest cue of this frame)") -> None:
    """Supervise one row both alone and after a real preceding exchange.

    Both variants teach the same fact on the same frame; only the dialogue
    context differs. A model that answers from the current question rather
    than from context presence needs both views. Context variants are exact
    duplicates under the census's (observation, question, target) triple, so
    callers bound them to keep the declared duplicate fraction under 0.25.
    """
    add(seed, question, target, condition, generator, fact, frame, base_extra)
    if with_context and opener is not None:
        add(seed, question, target, condition, generator, fact, frame,
            {**base_extra, **_context_extra(opener, context_source)})


def apply_scene(session: TerrariumSession, config_id: int) -> None:
    """Deterministically reshape the world's *appearance* for one scene config.

    Only observable attributes change (shape, colour, position): no affordance,
    nutrition or type is touched, so the creature's observation stays a legitimate
    unprivileged view of a differently-dressed world. Shape, colour, focus identity and
    focus direction are counterbalanced by `scene_grid`, and the result is verified by
    `_verify_scene` before any supervision row is built from it.
    """
    habitat = session.habitat
    entity_ids = sorted(habitat.entities)
    if len(entity_ids) != WORLD_ENTITY_COUNT:
        raise SystemExit(f"scene configs assume {WORLD_ENTITY_COUNT} entities, "
                         f"found {len(entity_ids)}")
    _shape_index, _colour_index, identity, direction = scene_grid(config_id)
    cues = scene_cues(config_id)
    position = habitat.primary_creature.position
    dx, dy = FOCUS_DIRECTIONS[direction]
    for offset, entity_id in enumerate(entity_ids):
        entity = habitat.entities[entity_id]
        shape_name, colour_name = cues[offset]
        entity.shape = ShapeType[shape_name.upper()]
        entity.color = ColorType[colour_name.upper()]
        if offset == identity:
            entity.position = Vec2D(position.x + dx * FOCUS_DISTANCE,
                                    position.y + dy * FOCUS_DISTANCE)
        else:
            entity.position = Vec2D(*NON_FOCUS_POSITIONS[offset])
    _verify_scene(session, config_id)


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
        # The frame that follows *this* attempt, captured now and deep-copied: the
        # session keeps stepping, and a live reference would later report a different
        # action (that is exactly the defect this replaces).
        frame = _snapshot(session.habitat.get_observation())
        ws = frame.working_state
        seen_action = str(getattr(ws.last_action, "value", ws.last_action))
        seen_outcome = str(getattr(ws.last_outcome_status, "value", ws.last_outcome_status))
        if seen_action != verb or seen_outcome != status:
            raise SystemExit(
                f"attempt receipt disagrees with its frame: receipt {verb}/{status} but "
                f"frame reports {seen_action}/{seen_outcome}")
        seen_verbs.add(verb)
        seen_statuses.add(status)
        found.append({
            "verb": verb, "status": status, "frame": frame, "tick": int(frame.tick),
            "target_shape": str(getattr(ws.last_target_shape, "value", ws.last_target_shape)),
            "target_color": str(getattr(ws.last_target_color, "value", ws.last_target_color)),
            "working_state_agrees": True,
        })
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
            fact: str, obs, extra: Optional[Dict[str, Any]] = None) -> None:
        """Record one supervision row over an immutable frame.

        `fact` is the canonical statement this row teaches (e.g. `attempt:eat`). Two
        rows over the same input must not disagree about it; two wordings of the same
        fact are fine and are how the dataset teaches paraphrase tolerance.
        """
        frame = _snapshot(obs)
        rows.append({
            "seed": seed, "tick": int(frame.tick), "condition": condition, "question": question,
            "target": target, "generator": generator, "fact": fact,
            "observation_sha256": _obs_hash(frame),
            "world_set": "design", **(extra or {}),
        })
        observations.append(frame)

    # --- scenes: one declared config each, nearest cue varied by construction ---
    for config_id in DESIGN_SCENE_CONFIGS:
        seed = DESIGN_SEEDS[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(DESIGN_SEEDS)]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, config_id)
        obs, near = _nearest(session)
        if near is None:
            continue
        shape, colour, _dist = near
        # Scene answers are supervised under every declared body state: the
        # first grounded run supervised them only at the default body, so at
        # evaluation time any other body value shifted the composed condition
        # and the named cue flipped (every square became a "triangle").
        scene_bodies = list(BODY_CONDITIONS)
        for q_index, question in enumerate(("What do you see?", "What is in front of you?")):
            # The body is fixed per question so the two template wordings share
            # one frame (the census's permitted paraphrase group), while the
            # body itself varies across questions and configs.
            label = scene_bodies[(config_id - DESIGN_SCENE_CONFIGS[0] + q_index) % len(scene_bodies)]
            _set_body(session, BODY_CONDITIONS[label])
            for template in SCENE_TEMPLATES:
                frame = _snapshot(session.habitat.get_observation())
                _add_with_context(
                    add, seed, question, template.format(colour=colour, shape=shape), "scene",
                    "world-derived (nearest perceived cue)", f"cue:{shape}:{colour}", frame,
                    {"cue": {"shape": shape, "color": colour}, "template": template,
                     "body": BODY_CONDITIONS[label], "scene_config": config_id},
                    _scene_opener(frame), with_context=False)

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
        for attempt_index, attempt in enumerate(collect_attempts(session)):
            verb, status = attempt["verb"], attempt["status"]
            seen_verbs.add(verb)
            seen_statuses.add(status)
            # Each attempt carries its own frame: the frame captured immediately after
            # it was executed and verified against that attempt's own receipt.
            frame = attempt["frame"]
            receipt = {k: v for k, v in attempt.items() if k != "frame"}
            # The context variants rotate over real supervised exchanges, not only
            # scene openers: at evaluation time `What did you just try?` arrives right
            # after `Are you hungry?` -> `Yes.`, and the first grounded run's attempts
            # had never seen a body exchange before them, so the model echoed `Yes.`.
            attempt_openers = (
                {"question": "Are you hungry?", "answer": "Yes."},
                _scene_opener(frame),
                {"question": "How do you feel?", "answer": "I am hungry."},
                GREETING_EXCHANGE,
            )
            attempt_opener = attempt_openers[(config_id - DESIGN_SCENE_CONFIGS[0]
                                              + attempt_index) % len(attempt_openers)]
            _add_with_context(
                add, seed, "What did you just try?", ATTEMPT_PHRASES[verb], f"attempt:{verb}",
                "world-derived (recorded attempt)", f"attempt:{verb}", frame,
                {"attempt": receipt, "attempt_source": "self-chosen", "scene_config": config_id},
                attempt_opener, with_context=config_id % 2 == 0,
                context_source="authored (a real supervised exchange of this dataset)")
            # `Did that work?` likewise arrives right after the attempt exchange at
            # evaluation time; the first grounded run only ever preceded it with a
            # scene opener, so the model echoed the attempt answer instead.
            outcome_openers = (
                {"question": "What did you just try?", "answer": ATTEMPT_PHRASES[verb]},
                _scene_opener(frame),
                {"question": "Are you hungry?", "answer": "Yes."},
            )
            outcome_opener = outcome_openers[(config_id - DESIGN_SCENE_CONFIGS[0]
                                             + attempt_index) % len(outcome_openers)]
            _add_with_context(
                add, seed, "Did that work?", "It worked." if status == "success" else "It did not work.",
                f"outcome:{status}", "world-derived (recorded outcome)", f"outcome:{status}", frame,
                {"attempt": receipt, "attempt_source": "self-chosen", "scene_config": config_id},
                outcome_opener, with_context=config_id % 4 == 0,
                context_source="authored (a real supervised exchange of this dataset)")
    print(f"[v2] attempt verbs: {sorted(seen_verbs)}, statuses: {sorted(seen_statuses)}", flush=True)

    # --- body: same questions, four body states, at varied ticks ----------------
    body_rows = [
        ("content", "Are you hungry?", "No."), ("hungry", "Are you hungry?", "Yes."),
        ("content", "How do you feel?", "I am ready to play."), ("hungry", "How do you feel?", "I am hungry."),
        ("rested", "Are you sleepy?", "No."), ("tired", "Are you sleepy?", "Yes."),
        ("rested", "Are you tired?", "No."), ("tired", "Are you tired?", "Yes."),
    ]
    body_index = 0
    for repeat in range(6):
        for label, question, target in body_rows:
            seed = DESIGN_SEEDS[body_index % len(DESIGN_SEEDS)]
            session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
            # Body questions are asked on varied scenes, not only on the default
            # world layout: the first grounded run taught body answers on frames
            # whose nearest cue never varied, so at evaluation time a varied
            # scene's grounded bias won and every body question was answered
            # with the scene sentence.
            apply_scene(session, DESIGN_SCENE_CONFIGS[body_index % len(DESIGN_SCENE_CONFIGS)])
            for _ in range(4 * body_index):     # distinct tick -> distinct observation
                session.step_cognition()
            _set_body(session, BODY_CONDITIONS[label])
            obs = session.habitat.get_observation()
            # Alternate the opener so `previous_question` varies: half the body
            # rows follow a true scene answer, half a greeting exchange.
            opener = _scene_opener(obs) if body_index % 2 == 0 else GREETING_EXCHANGE
            _add_with_context(add, seed, question, target, label, "authored",
                              f"body:{question}:{label}", obs,
                              {"body": BODY_CONDITIONS[label],
                               "scene_config": DESIGN_SCENE_CONFIGS[body_index % len(DESIGN_SCENE_CONFIGS)]},
                              opener)
            body_index += 1

    # --- social at non-zero ticks ----------------------------------------------
    for index, seed in enumerate(DESIGN_SEEDS[:4]):
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, DESIGN_SCENE_CONFIGS[index])
        for _ in range(10 + 5 * index):
            session.step_cognition()
        obs = session.habitat.get_observation()
        for question, target in (("Hi!", "Hi!"), ("Hello!", "Hello!"), ("Hey there!", "Hi!")):
            add(seed, question, target, "social", "authored", f"social:{question}", obs,
                {"scene_config": DESIGN_SCENE_CONFIGS[index]})

    # --- history: paired contextual counterfactuals ----------------------------
    # The v2 draft's `Why?` rows were answerable from the body alone (`hungry` -> "Because
    # my belly is empty"), so they could not measure history use even if the model
    # answered them correctly. These rows are different: within each pair the frame,
    # the body and the current question are **identical**, and only the preceding
    # exchange differs. The correct answer follows from which object the caretaker's
    # earlier turn named, so a model that ignores the preceding turn has to guess.
    #
    # The preceding answers are targets of `What do you see?` that the dataset
    # supervises on other frames, where they are true. They are not supervised again on
    # *this* frame (two different entities cannot both be the answer to the same
    # question here) — the pair uses them as context, which is what a dialogue does.
    cue_targets: Dict[str, str] = {}
    for row in rows:
        if row["condition"] == "scene" and row.get("template") == SCENE_TEMPLATES[0]:
            cue_targets.setdefault(f"{row['cue']['shape']}:{row['cue']['color']}", row["target"])

    history_pairs = 0
    for config_id in DESIGN_SCENE_CONFIGS:
        seed = DESIGN_SEEDS[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(DESIGN_SEEDS)]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, config_id)
        _set_body(session, BODY_CONDITIONS["rested"])
        obs, _near = _nearest(session)
        # A referenced cue must identify exactly one entity in this creature's actual
        # perceived frame, and that entity's distance must satisfy the band the answer
        # asserts. Checked here, before either supervision row exists.
        entries: List[Tuple[str, float, int]] = []
        for ent in obs.perceived_entities:
            cue = f"{_perceived_cue(ent)[0]}:{_perceived_cue(ent)[1]}"
            siblings = sum(1 for other in obs.perceived_entities
                           if other is not ent and _perceived_cue(other) == _perceived_cue(ent))
            if cue in cue_targets:                    # only cues the dataset can name
                entries.append((cue, float(ent.distance), siblings))
        near = sorted((e for e in entries if e[1] <= NEAR_MAX), key=lambda e: e[1])
        far = sorted((e for e in entries if e[1] >= FAR_MIN), key=lambda e: e[1])
        if not near or not far:
            continue
        near_cue, near_distance, near_siblings = near[0]
        far_choices = [e for e in far if e[0] != near_cue]
        if not far_choices:
            continue
        far_cue, far_distance, far_siblings = far_choices[0]
        for cue, target, condition, fact, band, distance, siblings in (
                (near_cue, HISTORY_NEAR, "follow_up:near", "referent_distance:near",
                 "near", near_distance, near_siblings),
                (far_cue, HISTORY_FAR, "follow_up:far", "referent_distance:far",
                 "far", far_distance, far_siblings)):
            if siblings != 0:
                raise SystemExit(f"scene {config_id}: cue {cue} is not unique in the "
                                 f"perceived frame ({siblings + 1} entities carry it)")
            if band == "near" and not (0.0 < distance <= NEAR_MAX):
                raise SystemExit(f"scene {config_id}: near referent at {distance}")
            if band == "far" and distance < FAR_MIN:
                raise SystemExit(f"scene {config_id}: far referent at {distance}")
            add(seed, HISTORY_QUESTION, target, condition,
                "world-derived (referent distance)", fact, obs,
                {"preceded_by": {"question": HISTORY_OPENER, "answer": cue_targets[cue]},
                 "preceded_by_source": "authored (paired with a supervised scene target)",
                 "history_dependent": True, "referent_cue": cue,
                 "referent_band": band, "referent_distance": round(distance, 3),
                 "referent_siblings": siblings, "scene_config": config_id})
        # The honest answer when the dialogue has named no referent at all: ask which
        # one. Same frame, same question, but *no* preceding exchange — exactly the
        # input the runtime presents when the rolling context is empty. Without this
        # row the model fabricates a distance answer from the question alone, and the
        # no-context control arm scores near the chance the empty-context prior gives.
        add(seed, HISTORY_QUESTION, "Which one?", "clarify",
            "authored (no referent named in the dialogue)", "referent:none", obs,
            {"history_dependent": True, "referent_band": None,
             "scene_config": config_id})
        history_pairs += 1
    print(f"[v2] history counterfactual pairs: {history_pairs}", flush=True)

    # --- chained multi-turn dialogues -------------------------------------------
    # The evaluation battery asks several questions in one rolling context. The
    # first grounded runs were trained on single exchanges (at most one
    # preceding turn), and at evaluation time the model latched onto one answer
    # and repeated it for every later question. Each chain supervises every
    # turn of a realistic dialogue whose context grows turn by turn, in the
    # same order the battery asks them: scene, body, attempt, outcome,
    # follow-up, greeting. The first turn names the frame's *nearest* cue —
    # the same rule the scene rows teach — and the follow-up turn's referent
    # is that cue; the answer is verified against its actual distance in the
    # frame the follow-up is asked on. (An earlier draft alternated the named
    # referent between near and far entities here, which silently supervised
    # `What do you see?` with far cues on the star-focus configs and untaught
    # the star binding; far follow-ups stay supervised by the one-turn
    # counterfactual pairs above, where the naming exchange is context, not
    # a supervised answer.) The attempt turn is the creature's own decision,
    # driven exactly the way the battery drives it.
    chained = 0
    for config_id in DESIGN_SCENE_CONFIGS:
        seed = DESIGN_SEEDS[(config_id - DESIGN_SCENE_CONFIGS[0]) % len(DESIGN_SEEDS)]
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        apply_scene(session, config_id)
        _set_body(session, BODY_CONDITIONS["rested"])
        obs = session.habitat.get_observation()
        # A referent the dataset can name: the frame's nearest cue, unique in frame.
        entries: List[Tuple[str, float, object]] = []
        for ent in obs.perceived_entities:
            cue = f"{_perceived_cue(ent)[0]}:{_perceived_cue(ent)[1]}"
            siblings = sum(1 for other in obs.perceived_entities
                           if other is not ent and _perceived_cue(other) == _perceived_cue(ent))
            if cue in cue_targets and siblings == 0:
                entries.append((cue, float(ent.distance), ent))
        candidates = sorted((e for e in entries if 0.0 < e[1] <= NEAR_MAX),
                            key=lambda e: e[1])
        if not candidates:
            continue
        ref_cue, _ref_distance, _ref_ent = candidates[0]
        shape, colour = ref_cue.split(":")
        body_question, body_label, body_target = (
            ("Are you hungry?", "hungry", "Yes.") if config_id % 2 == 0
            else ("Are you sleepy?", "rested", "No."))
        history: List[Dict[str, str]] = []

        def chain_add(question: str, target: str, fact: str,
                      history_dependent: bool = False) -> None:
            frame = _snapshot(session.habitat.get_observation())
            add(seed, question, target, f"chain:{question}",
                "world-derived (chained dialogue)", fact, frame,
                {"preceded_by": [dict(exchange) for exchange in history],
                 "preceded_by_source": "world-derived (the chain's own supervised turns)",
                 "history_dependent": history_dependent, "scene_config": config_id})
            history.append({"question": question, "answer": target})

        chain_add("What do you see?", SCENE_TEMPLATES[0].format(colour=colour, shape=shape),
                  f"cue:{shape}:{colour}")
        _set_body(session, BODY_CONDITIONS[body_label])
        chain_add(body_question, body_target, f"body:{body_question}:{body_label}")
        # The attempt turn mirrors the battery: step cognition until the creature
        # has actually done something, then report that attempt and its outcome.
        verb = status = None
        for _ in range(24):
            session.step_cognition()
            ws = session.habitat.primary_creature.working_state
            if ws.last_action is not None and ws.last_outcome_status is not None:
                verb = str(getattr(ws.last_action, "value", ws.last_action))
                status = str(getattr(ws.last_outcome_status, "value", ws.last_outcome_status))
                break
        if verb is None or status is None or verb not in ATTEMPT_PHRASES:
            continue
        chain_add("What did you just try?", ATTEMPT_PHRASES[verb], f"attempt:{verb}")
        chain_add("Did that work?",
                  "It worked." if status == "success" else "It did not work.",
                  f"outcome:{status}")
        # The follow-up's answer must agree with the named referent's actual
        # distance in the frame the question is asked on, not with the band the
        # chain was designed around: the attempt may have moved the creature.
        follow_obs = session.habitat.get_observation()
        referent = [e for e in follow_obs.perceived_entities
                    if f"{_perceived_cue(e)[0]}:{_perceived_cue(e)[1]}" == ref_cue]
        if len(referent) == 1:
            distance = float(referent[0].distance)
            follow_band = "near" if distance <= NEAR_MAX else "far"
            chain_add(HISTORY_QUESTION,
                      HISTORY_NEAR if follow_band == "near" else HISTORY_FAR,
                      f"referent_distance:{follow_band}", history_dependent=True)
            chain_add("Hey there!", "Hi!", "social:Hey there!")
            chained += 1
    print(f"[v2] chained dialogues: {chained}", flush=True)

    digest = _dataset_digest(rows)
    return {"rows": rows, "observations": observations,
            "dataset_content_digest": digest,
            "history_pairs": history_pairs,
            **_source_commit(),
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


def _snapshot(obs):
    """A value-copy of an observation, safe to keep after the world moves on.

    `habitat.get_observation()` stores a *live* reference to the creature's
    `working_state` (`mochi/terrarium/habitat.py`, `working_state=creature.working_state`),
    so an observation object kept across ticks silently mutates into a different
    observation. Deep-copying it makes each recorded frame immutable, which is what
    lets an attempt row carry the frame that actually followed *that* attempt.
    """
    import copy
    return copy.deepcopy(obs)


# Artefacts that this harness itself writes. They are outputs of the run being recorded,
# so counting them as "the tree is dirty" would make every recorded run look unreproducible
# — the second run would see the first run's output as a local modification.
_SELF_OUTPUTS = ("artifacts/language-l1-20261107/dataset-", "artifacts/language-l1-20261107/report-")


def _source_commit() -> Dict[str, Any]:
    """Which commit produced an artefact. Uncommitted changes are recorded, never hidden."""
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, check=True).stdout.strip().splitlines()
        paths = [line.split(maxsplit=1)[1].strip() for line in status if line.strip()]
        dirty_paths = [p for p in paths if not p.startswith(_SELF_OUTPUTS)]
        return {"source_commit": commit, "source_dirty": bool(dirty_paths),
                "source_dirty_paths": dirty_paths[:20]}
    except Exception as exc:                          # noqa: BLE001 - recorded, not hidden
        return {"source_commit": None, "source_dirty": None, "source_error": repr(exc)}


def preceding_exchanges(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """The row's preceding dialogue turns: one exchange or a chained list."""
    preceding = row.get("preceded_by")
    if not preceding:
        return []
    if isinstance(preceding, dict):
        return [preceding]
    return [dict(exchange) for exchange in preceding]


def previous_question_of(row: Dict[str, Any]) -> Optional[str]:
    """The `previous_question` feature the runtime would pass for this row.

    `handle_caretaker_say` sets `previous_question = cognition.last_caretaker_utterance`
    before overwriting it, so at the moment a follow-up is generated that value is the
    **preceding caretaker question** — not the preceding answer. The answer reaches the
    model through the token context, not through this feature. For chained rows it is
    the last turn's question.
    """
    exchanges = preceding_exchanges(row)
    question = exchanges[-1].get("question") if exchanges else None
    return str(question) if question else None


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
    for preceding in preceding_exchanges(row):
        context.append_text(f"Caretaker: {preceding['question']}\nMochi:", brain.tokenizer)
        context.append_text(f" {preceding['answer']}\n", brain.tokenizer)
    context.append_text(f"Caretaker: {row['question']}\nMochi:", brain.tokenizer)
    if include_target:
        context.append_text(f" {row['target']}\n", brain.tokenizer)
    return context


def runtime_parity(ckpt: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Parity with the runtime's own tokenisation and context, not with a string encoder.

    The old check compared the trainer's assembly with a whole-string encoding of the
    transcript. The L0 audit itself found those diverge (`add_prefix_space` boundary at
    index 13), so whole-string equality was neither necessary nor sufficient. It also
    never exercised a second turn.

    Checks, each answering a different question:

    1. **Single-turn boundary parity** — drive a live session with the row's question and
       compare its own context with the trainer's assembly.
    2. **Multi-turn sequence parity** — drive two real turns (`handle_say` twice) with the
       generator stubbed to return the row's own preceding answer and target, then compare
       the *whole* token sequence, including the preceding question and preceding answer,
       with the trainer's assembly.
    3. **Feature parity** — the `previous_question` the runtime passes on the second turn
       must equal `previous_question_of(row)`, which is what training feeds the utterance
       conditioner.
    4. **Rollover parity by content** — a preceding turn longer than the 128-token window
       must leave the *same* tokens on both paths, and the retained window must contain the
       current question and have dropped the start of the long turn. Length equality alone
       would pass even if the wrong tokens survived.
    5. **History sensitivity** — two rows differing only in their preceding exchange must
       assemble different token sequences *and* produce different utterance features, so a
       model that ignores either cannot be scored as if it used context.
    6. **Paired-structure integrity** — every preceding answer is a supervised target of
       its question, so the pair is a real exchange and not a free-floating string.
    """
    tok = _tokenizer(ckpt)
    single_checked, multi_checked, mismatches = 0, 0, []

    def _stub(brain, replies: List[str], calls: List[Dict[str, Any]]):
        def generate(observation=None, **kwargs):          # noqa: ANN001 - mimic runtime sig
            calls.append({"current_question": kwargs.get("current_question"),
                          "previous_question": kwargs.get("previous_question")})
            return replies.pop(0) if replies else ""
        brain.generate_grounded_speech = generate

    def _diff(live: List[int], assembled: List[int]) -> Optional[int]:
        return next((i for i, (a, b) in enumerate(zip(live, assembled)) if a != b),
                    None if len(live) == len(assembled) else min(len(live), len(assembled)))

    # 1-3: single-turn and multi-turn parity through the runtime's own entry point.
    for row in [r for r in rows if not r.get("preceded_by")][:3]:
        session = TerrariumSession(checkpoint_path=ckpt, seed=row["seed"], device="cpu")
        _stub(session.brain, [row["target"]], [])
        try:
            session.handle_say(row["question"])
        except Exception as exc:                          # noqa: BLE001 - recorded, not hidden
            mismatches.append({"question": row["question"], "error": repr(exc)})
            continue
        live = list(session.brain.context.token_ids)
        assembled = assemble_context(session.brain, row, include_target=True).token_ids
        single_checked += 1
        idx = _diff(live, assembled)
        if idx is not None:
            mismatches.append({"kind": "single", "question": row["question"], "index": idx,
                               "live": tok.decode(live[max(idx, 0):idx + 5]),
                               "assembled": tok.decode(assembled[max(idx, 0):idx + 5])})

    multi_feature_problems: List[Dict[str, Any]] = []
    for row in [r for r in rows if r.get("preceded_by")][:3]:
        exchanges = preceding_exchanges(row)
        session = TerrariumSession(checkpoint_path=ckpt, seed=row["seed"], device="cpu")
        calls: List[Dict[str, Any]] = []
        _stub(session.brain, [ex["answer"] for ex in exchanges] + [row["target"]], calls)
        try:
            for exchange in exchanges:
                session.handle_say(exchange["question"])
            session.handle_say(row["question"])
        except Exception as exc:                          # noqa: BLE001 - recorded, not hidden
            mismatches.append({"kind": "multi", "question": row["question"], "error": repr(exc)})
            continue
        live = list(session.brain.context.token_ids)
        assembled = assemble_context(session.brain, row, include_target=True).token_ids
        multi_checked += 1
        idx = _diff(live, assembled)
        if idx is not None:
            mismatches.append({"kind": "multi", "question": row["question"], "index": idx,
                               "context": row.get("condition"),
                               "live": tok.decode(live[max(idx, 0):idx + 5]),
                               "assembled": tok.decode(assembled[max(idx, 0):idx + 5])})
        own_call = calls[len(exchanges)] if len(calls) > len(exchanges) else {}
        if own_call and own_call.get("previous_question") != previous_question_of(row):
            multi_feature_problems.append({
                "condition": row.get("condition"),
                "runtime_previous_question": own_call.get("previous_question"),
                "training_previous_question": previous_question_of(row)})

    # 4: rollover by content. A marker at each end of the long turn proves which part of
    # it survived, so this cannot pass on length alone.
    filler = "MARKER_START " + (" and then we talked about the garden " * 12) + "MARKER_END"
    long_row = {"question": "Why?", "target": "Because it was not food.",
                "preceded_by": {"question": filler, "answer": "It did not work."}}
    session = TerrariumSession(checkpoint_path=ckpt, seed=rows[0]["seed"], device="cpu")
    rollover_calls: List[Dict[str, Any]] = []
    _stub(session.brain, ["It did not work.", long_row["target"]], rollover_calls)
    session.handle_say(filler)
    session.handle_say("Why?")
    live = list(session.brain.context.token_ids)
    assembled = assemble_context(session.brain, long_row, include_target=True).token_ids
    window = tok.decode(live)
    rollover = {
        "tokens_equal": live == assembled,
        "window_tokens": len(live),
        "window_capacity": session.brain.context.max_tokens,
        "start_dropped": "MARKER_START" not in window,
        "end_kept": "MARKER_END" in window,
        "current_question_kept": "Why?" in window and "Because it was not food." in window,
        "previous_question_feature_kept": (rollover_calls[1].get("previous_question") == filler),
    }
    rollover_ok = all(v for k, v in rollover.items() if k != "window_tokens")

    # 5: history sensitivity. Build the same row with and without its context.
    history_sensitivity: Dict[str, Any] = {"ok": False, "token_sequences_differ": None,
                                           "utterance_features_differ": None}
    follow = next((r for r in rows if r.get("preceded_by")), None)
    if follow is not None:
        stripped = {k: v for k, v in follow.items() if k != "preceded_by"}
        with_ids = assemble_context(_brain_for(ckpt), follow, include_target=False).token_ids
        without_ids = assemble_context(_brain_for(ckpt), stripped, include_target=False).token_ids
        tokens_differ = with_ids != without_ids
        brain = _brain_for(ckpt)
        feats_with = brain.speech_utterance_features(
            [{"question": follow["question"], "previous_question": previous_question_of(follow)}])
        feats_without = brain.speech_utterance_features(
            [{"question": follow["question"], "previous_question": None}])
        feats_differ = not bool(torch.equal(feats_with, feats_without))
        history_sensitivity = {
            "ok": bool(tokens_differ and feats_differ),
            "token_sequences_differ": bool(tokens_differ),
            "utterance_features_differ": bool(feats_differ),
            "with_context_tokens": len(with_ids), "without_context_tokens": len(without_ids),
            "with_context_sha": _tokens_sha(with_ids), "without_context_sha": _tokens_sha(without_ids)}

    # 6: paired structure.
    targets_by_question: Dict[str, set] = {}
    for row in rows:
        targets_by_question.setdefault(row["question"], set()).add(row["target"])
    paired_problems = []
    for row in rows:
        for preceding in preceding_exchanges(row):
            answers = targets_by_question.get(preceding["question"], set())
            if not answers:
                paired_problems.append(f"follow-up {row['condition']}: opener {preceding['question']!r} "
                                       f"is not a supervised question")
            elif preceding["answer"] not in answers:
                paired_problems.append(f"follow-up {row['condition']}: preceding answer "
                                       f"{preceding['answer']!r} is not a target of "
                                       f"{preceding['question']!r}")

    ok = (not mismatches and single_checked > 0 and multi_checked > 0 and rollover_ok
          and history_sensitivity["ok"] and not paired_problems
          and not multi_feature_problems)
    return {"parity": ok, "single_checked": single_checked, "multi_checked": multi_checked,
            "mismatches": len(mismatches), "examples": mismatches[:3],
            "multi_turn_feature_mismatches": multi_feature_problems,
            "rollover": rollover, "rollover_ok": rollover_ok,
            "history_sensitivity": history_sensitivity,
            "paired_structure_ok": not paired_problems, "paired_problems": paired_problems,
            "assembly": "RollingInteractionContext (runtime class); turns driven through handle_say"}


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
            "question": row["question"], "previous_question": previous_question_of(row),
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

    # The dataset artefact and the report must describe the same rows. The v2 draft
    # wrote `dataset-v2.json` (154 rows) and then trained on a fresh build of 156 rows,
    # so the two artefacts disagreed and neither could be checked against the other.
    dataset_path = Path(f"artifacts/language-l1-20261107/dataset-{mode}.json")
    dataset_file = dict(dataset)
    dataset_file["rows"] = rows
    dataset_file["observations"] = []
    dataset_file["dataset_content_digest"] = _dataset_digest(rows)
    dataset_file["source_commit"] = dataset.get("source_commit")
    dataset_file["source_dirty"] = dataset.get("source_dirty")
    dataset_file["source_dirty_paths"] = dataset.get("source_dirty_paths")
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(json.dumps(dataset_file, indent=2) + "\n")

    brain_session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
    brain = brain_session.brain
    brain.checkpoint_path = ckpt

    verdict = census_check(rows, require_fact=(mode == "v2"))
    if not verdict["pass"] and not allow_degenerate:
        raise SystemExit("dataset failed variance census:\n  - " + "\n  - ".join(verdict["reasons"]))
    if not verdict["pass"]:
        print("[WARNING] --allow-degenerate: training a dataset that failed the census", flush=True)
    parity = runtime_parity(ckpt, rows)
    if not parity["parity"]:
        raise SystemExit(f"runtime parity failed: {json.dumps(parity)[:1200]}")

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
        "dataset_path": str(dataset_path),
        "dataset_content_digest": _dataset_digest(rows),
        "dataset_file_rows": len(json.loads(dataset_path.read_text())["rows"]),
        "dataset_file_digest": json.loads(dataset_path.read_text())["dataset_content_digest"],
        "source_commit": dataset.get("source_commit"),
        "source_dirty": dataset.get("source_dirty"),
        "source_dirty_paths": dataset.get("source_dirty_paths"),
        "history_pairs": dataset.get("history_pairs"),
        "contradictions": verdict.get("contradictions", []),
        "paraphrases": verdict.get("paraphrases", []),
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
        payload = {k: v for k, v in ds.items() if k != "observations"}
        payload["dataset_content_digest"] = ds["dataset_content_digest"]
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[dataset] {len(ds['rows'])} rows -> {out}")
        print(f"[dataset] content digest {ds['dataset_content_digest'][:16]} "
              f"source {str(ds.get('source_commit'))[:8]} dirty={ds.get('source_dirty')}")
        verdict = census_check(ds["rows"], require_fact=(args.mode == "v2"))
        print("[census]", "PASS" if verdict["pass"] else "FAIL")
        for reason in verdict["reasons"]:
            print("  -", reason)
        print(f"[census] contradictions {len(verdict['contradictions'])} | "
              f"paraphrase groups {len(verdict['paraphrases'])} | "
              f"history pairs {ds.get('history_pairs')}")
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

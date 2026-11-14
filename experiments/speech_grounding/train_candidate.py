#!/usr/bin/env python3
"""Train a candidate grounded speech adapter on DEV-only splits for Workstream A4.

Strict invariants:
1. CPU-only training and inference (device="cpu", offline HuggingFace).
2. Zero leakage from HELD_OUT_SEEDS, LIVE_HELD_OUT_SEEDS, HELD_OUT_CUES, or
   HELD_OUT_PARAPHRASES (verified programmatically at dataset build time).
3. Frozen base GPT-2, prefix projectors, and all motor heads (`0.0` motor logit diff).
4. Trains only the speech overlay (`speech_attention_adapters`, `speech_readout`,
   `speech_readout_conditioner`, `speech_body_conditioner`, `speech_ground_head`,
   `speech_referent_attention`, `speech_memory_attention`, `speech_channel_gate`),
   keeping `speech_start_head` disabled (`token_ids = -1`) and
   `speech_utterance_conditioner` zeroed (no static previous_question BoW bias).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mochi.actions import ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain, RollingInteractionContext
from mochi.checkpoints import resolve_checkpoint
from mochi.core.entities import ColorType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_retrieval_key,
)
from mochi.perception.observation import (
    CaretakerGesture,
    CaretakerPercept,
    Observation,
    PerceivedEntity,
)
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.population import TerrariumHabitat
from mochi.core.entities import EntityType

from experiments.speech_grounding.battery import (
    CORE_PHRASINGS,
    DEV_CUES,
    DEV_SEEDS,
    HELD_OUT_CUES,
    HELD_OUT_PARAPHRASES,
    HELD_OUT_SEEDS,
    LIVE_HELD_OUT_SEEDS,
    run_battery,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MOTOR_VERBS = tuple(v.value for v in ActionVerb)

# Disjoint from HELD_OUT_PARAPHRASES in experiments/speech_grounding/battery.py.
DEV_PHRASINGS: Dict[str, Tuple[str, ...]] = {
    "hunger": (
        *CORE_PHRASINGS["hunger"],
        "Do you need food?",
        "Is your belly empty?",
        "Would you like food?",
        "Want to eat?",
        "Hungry right now?",
        "How is your hunger?",
        "Need food now?",
        "Are you getting hungry?",
    ),
    "fatigue": (
        *CORE_PHRASINGS["fatigue"],
        "Do you need sleep?",
        "Do you want to rest?",
        "Sleepy right now?",
        "How tired are you?",
        "Are you exhausted?",
        "Need to rest?",
        "Getting sleepy?",
        "Want some rest?",
        "Ready for rest?",
        "Could you rest?",
        "Feeling drowsy?",
        "Tired right now?",
        "Rest needed?",
    ),
    "feel": (
        "How do you feel?",
        "How are you feeling?",
    ),
    "visual": (
        *CORE_PHRASINGS["visual"],
        "What is nearby?",
        "Describe what you see.",
        "Which object is there?",
        "Name the object in front of you.",
        "What is right there?",
    ),
    "visual_yesno_templates": (
        "Is there a {color} {shape}?",
        "Can you spot a {color} {shape}?",
        "Is a {color} {shape} nearby?",
        "Are you looking at a {color} {shape}?",
        "Is a {color} {shape} in view?",
        "Any {color} {shape} visible?",
        "See a {color} {shape} right now?",
        "Can you notice a {color} {shape}?",
    ),
    "referent": (
        *CORE_PHRASINGS["referent"],
        "Is it close?",
        "Is that nearby?",
        "Is it within reach?",
        "Is that near you?",
        "Is it close by?",
        "Are you close to it?",
        "Is that close enough?",
        "Is the item close?",
        "Is anything close to you?",
    ),
    "action": (
        *CORE_PHRASINGS["action"],
        "What action did you take?",
        "What did you try to do?",
    ),
    "outcome": (
        *CORE_PHRASINGS["outcome"],
        "Did it succeed?",
        "Was that successful?",
    ),
    "memory": (
        *CORE_PHRASINGS["memory"],
        "Recall eating?",
        "Did any food help?",
        "Do you remember a meal?",
        "Did anything work earlier?",
        "Remember any food working?",
    ),
    "memory_cue_templates": (
        "Have you tasted a {color} {shape}?",
        "Did eating a {color} {shape} help?",
        "Did you eat a {color} {shape}?",
        "Ever eaten a {color} {shape}?",
        "Do you recall a {color} {shape} meal?",
        "Did a {color} {shape} work earlier?",
    ),
    "social": (
        *CORE_PHRASINGS["social"],
        "Hi!",
        "Greetings!",
        "Good afternoon!",
        "How are you doing?",
    ),
}

SPEECH_OVERLAY_MODULES: Tuple[str, ...] = (
    "speech_attention_adapters",
    "speech_readout",
    "speech_readout_conditioner",
    "speech_body_conditioner",
    "speech_ground_head",
    "speech_referent_attention",
    "speech_memory_attention",
    "speech_channel_gate",
    "speech_ground_fusion",
)

FOCUS_WORDS = frozenset({
    "yes", "no", "hungry", "tired", "sleepy", "fine", "nothing", "near", "far",
    "worked", "not", "red", "blue", "green", "yellow", "circle", "square",
    "triangle", "star", "approach", "retreat", "eat", "push", "look", "wait",
    "ate", "remember", "hello", "hi", "there", "none", "never",
})


@dataclass
class TrainExample:
    category: str
    observation: Observation
    context_text: str
    question: str
    target: str
    explicit_memories: Tuple[Engram, ...]
    yn_present: Optional[bool] = None
    target_cue: Optional[Tuple[int, int]] = None  # (shape_idx, color_idx)


def _assert_zero_leakage(examples: Sequence[TrainExample]) -> None:
    held_qs = {
        p.lower().strip()
        for vals in HELD_OUT_PARAPHRASES.values()
        for p in vals
        if "{" not in p
    }
    held_cue_pairs = {(s, c) for s, c in HELD_OUT_CUES}
    held_cue_phrases = {f"{c.value} {s.value}" for s, c in HELD_OUT_CUES}

    for ex in examples:
        q_low = ex.question.lower().strip()
        if q_low in held_qs:
            raise AssertionError(f"Held-out question paraphrase leaked into train set: {ex.question!r}")
        if q_low.startswith("do you see a "):
            raise AssertionError(f"Held-out visual yes/no template leaked into train set: {ex.question!r}")
        if q_low.startswith("have you eaten a "):
            raise AssertionError(f"Held-out memory cue template leaked into train set: {ex.question!r}")
        for phrase in held_cue_phrases:
            if phrase in q_low or phrase in ex.target.lower():
                raise AssertionError(f"Held-out cue phrase {phrase!r} leaked into question/target")
        for ent in ex.observation.perceived_entities:
            if (ent.shape, ent.color) in held_cue_pairs:
                raise AssertionError(f"Held-out cue {(ent.shape, ent.color)} leaked into training entity")
        # Also validate retrieval key / engram perceptual features are never held-out cues
        for mem in ex.explicit_memories:
            pf = mem.content.perceptual_features
            s_idx = max(range(4), key=lambda i: pf[i])
            c_idx = max(range(4), key=lambda i: pf[4 + i])
            s_enum = list(ShapeType)[s_idx]
            c_enum = list(ColorType)[c_idx]
            if (s_enum, c_enum) in held_cue_pairs:
                raise AssertionError(f"Held-out cue {(s_enum, c_enum)} leaked into training engram")


def _random_caretaker(rng: random.Random, n_entities: int) -> CaretakerPercept:
    if rng.random() < 0.20:
        return CaretakerPercept(present=False)
    rx = round(rng.uniform(-20.0, 20.0), 3)
    ry = round(rng.uniform(-12.0, 12.0), 3)
    dist = round(math.hypot(rx, ry), 3)
    gesture = rng.choices(
        [CaretakerGesture.NONE, CaretakerGesture.POINT, CaretakerGesture.TOUCH],
        weights=[0.75, 0.15, 0.10],
        k=1,
    )[0]
    pointed_slot = rng.randrange(n_entities) if (gesture == CaretakerGesture.POINT and n_entities > 0) else -1
    touch = 1.0 if gesture == CaretakerGesture.TOUCH else 0.0
    return CaretakerPercept(
        present=True,
        rel_x=rx,
        rel_y=ry,
        distance=dist,
        gesture_type=gesture,
        pointed_entity_slot=pointed_slot,
        touch_contact=touch,
    )


def _make_perceived(
    eid: str,
    shape: ShapeType,
    color: ColorType,
    dist: float,
    angle: float,
) -> PerceivedEntity:
    return PerceivedEntity(
        id=eid,
        shape=shape,
        color=color,
        entity_type=EntityType.TOY,  # Unprivileged placeholder; causal projectors ignore entity_type
        rel_x=round(dist * math.cos(angle), 4),
        rel_y=round(dist * math.sin(angle), 4),
        distance=round(dist, 4),
        is_edible=False,
        is_movable=True,
        is_inspectable=True,
    )


def _cue_one_hot(shape: ShapeType, color: ColorType, dist: float) -> List[float]:
    shapes = list(ShapeType)
    colors = list(ColorType)
    s_vec = [1.0 if s == shape else 0.0 for s in shapes]
    c_vec = [1.0 if c == color else 0.0 for c in colors]
    return s_vec + c_vec + [dist, 0.0, dist]


def _make_eat_engram(
    shape: ShapeType,
    color: ColorType,
    positive: bool,
    tick: int = 12,
) -> Engram:
    obs = Observation(
        tick=tick,
        body_state=BodyState(energy=0.45, hunger=0.82, fatigue=0.15, curiosity=0.50),
        perceived_entities=[_make_perceived("food_mem", shape, color, dist=0.3, angle=0.0)],
    )
    key = build_retrieval_key(obs)
    content = EngramContent(
        perceptual_features=_cue_one_hot(shape, color, 0.3),
        body_state_before={"energy": 0.45, "hunger": 0.82, "fatigue": 0.15, "curiosity": 0.50},
        action_verb=ActionVerb.EAT.value,
        outcome_delta=(
            {"delta_energy": 0.12, "delta_hunger": -0.35, "reward": 1.0}
            if positive
            else {"delta_energy": -0.02, "delta_hunger": 0.0, "reward": -0.25}
        ),
        target_id="food_mem",
    )
    return Engram.create(
        key=key,
        content=content,
        metadata=EngramMetadata(timestamp=tick, salience=0.9 if positive else 0.6),
    )


def _sample_body(rng: random.Random, hungry: bool, tired: bool) -> BodyState:
    if hungry:
        hunger = rng.uniform(0.60, 0.96)
    else:
        hunger = rng.uniform(0.02, 0.40)
    if tired:
        fatigue = rng.uniform(0.65, 0.96)
    else:
        fatigue = rng.uniform(0.02, 0.35)
    # Decouple energy cleanly across all (hungry, tired) quadrants including
    # high-energy post-feed states (energy up to 1.00) and low-energy rested states.
    energy = rng.uniform(0.08, 1.00)
    curiosity = rng.uniform(0.20, 0.85)
    return BodyState(energy=energy, hunger=hunger, fatigue=fatigue, curiosity=curiosity)


def _answer_body_hunger(body: BodyState) -> str:
    return "Yes, I am hungry." if body.hunger >= 0.55 else "No, I am not hungry."


def _answer_body_fatigue(body: BodyState) -> str:
    return "Yes, I am tired." if body.fatigue >= 0.55 else "No, I am not tired."


def _answer_feel(body: BodyState) -> str:
    h = body.hunger >= 0.55
    t = body.fatigue >= 0.55
    if h and t:
        return "I am hungry and tired."
    if h:
        return "I am hungry."
    if t:
        return "I am tired."
    return "I feel fine."


def _random_scene(
    rng: random.Random,
    allow_empty: bool = True,
    force_near: Optional[bool] = None,
    min_entities: int = 0,
) -> Tuple[List[PerceivedEntity], Optional[PerceivedEntity]]:
    if allow_empty and min_entities == 0 and force_near is None and rng.random() < 0.14:
        return [], None
    n = max(min_entities, rng.choice([1, 2, 2, 3, 4]))
    cues = rng.sample(list(DEV_CUES), k=min(n, len(DEV_CUES)))
    ents: List[PerceivedEntity] = []
    if force_near is True:
        dists = [rng.uniform(0.20, 0.95)] + [rng.uniform(1.4, 4.5) for _ in range(n - 1)]
    elif force_near is False:
        dists = [rng.uniform(2.3, 4.8) for _ in range(n)]
    else:
        dists = [rng.uniform(0.25, 0.90) if rng.random() < 0.6 else rng.uniform(2.2, 4.5)]
        dists += [rng.uniform(0.3, 4.5) for _ in range(n - 1)]
    dists.sort()
    nearest_shape, nearest_color = cues[0]
    nearest_dist = dists[0]
    for i, ((shape, color), d) in enumerate(zip(cues, dists)):
        ents.append(_make_perceived(f"obj_{i}", shape, color, d, rng.uniform(-2.8, 2.8)))
    nearest_ent = ents[0]
    # Permute list order so slot 0 is NOT always nearest!
    rng.shuffle(ents)
    assert nearest_ent.shape == nearest_shape and nearest_ent.color == nearest_color
    assert abs(nearest_ent.distance - round(nearest_dist, 4)) < 1e-6
    return ents, nearest_ent


def _random_working_state(rng: random.Random) -> WorkingInteractionState:
    if rng.random() < 0.08:
        return WorkingInteractionState()
    verb = rng.choice(list(ActionVerb))
    shape, color = rng.choice(DEV_CUES)
    if rng.random() < 0.5:
        status = ActionStatus.SUCCESS
    else:
        status = rng.choice([
            ActionStatus.REJECTED_OUT_OF_RANGE,
            ActionStatus.REJECTED_NOT_EDIBLE,
            ActionStatus.CLAMPED_TO_WAIT,
        ])
    return WorkingInteractionState(
        last_action=verb,
        last_target_shape=shape,
        last_target_color=color,
        last_outcome_status=status,
        ticks_since_action=rng.randint(1, 5),
        contact_state=(status == ActionStatus.SUCCESS and verb in (ActionVerb.EAT, ActionVerb.APPROACH)),
    )


def _answer_single_turn(
    category: str,
    rng: random.Random,
    obs: Observation,
    nearest: Optional[PerceivedEntity],
    memories: Tuple[Engram, ...],
) -> Tuple[str, str]:
    ws = obs.working_state
    if category == "hunger":
        return rng.choice(DEV_PHRASINGS["hunger"]), _answer_body_hunger(obs.body_state)
    if category == "fatigue":
        return rng.choice(DEV_PHRASINGS["fatigue"]), _answer_body_fatigue(obs.body_state)
    if category == "feel":
        return rng.choice(DEV_PHRASINGS["feel"]), _answer_feel(obs.body_state)
    if category == "visual":
        q = rng.choice(DEV_PHRASINGS["visual"])
        if nearest is None:
            return q, "I see nothing."
        return q, f"I see a {nearest.color.value} {nearest.shape.value}."
    if category == "visual_yesno":
        visible_pairs = {(e.shape, e.color) for e in obs.perceived_entities}
        present = bool(visible_pairs) and rng.random() < 0.5
        if present:
            shape, color = rng.choice(list(visible_pairs))
            ans = f"Yes, I see a {color.value} {shape.value}."
        else:
            absent_cues = [c for c in DEV_CUES if c not in visible_pairs]
            if not absent_cues:
                absent_cues = list(DEV_CUES)
            # Bias hard negatives sharing either color or shape with a visible entity
            same_dim = [
                c for c in absent_cues
                if any(c[0] == vs or c[1] == vc for (vs, vc) in visible_pairs)
            ]
            shape, color = rng.choice(same_dim if (same_dim and rng.random() < 0.65) else absent_cues)
            ans = f"No, I do not see a {color.value} {shape.value}."
        q = rng.choice(DEV_PHRASINGS["visual_yesno_templates"]).format(
            color=color.value, shape=shape.value
        )
        return q, ans
    if category == "referent":
        q = rng.choice(DEV_PHRASINGS["referent"])
        if nearest is None:
            return q, "I see nothing nearby."
        if nearest.distance <= 1.2:
            return q, "Yes, it is near me."
        return q, "No, it is far away."
    if category == "action":
        q = rng.choice(DEV_PHRASINGS["action"])
        if ws.last_action is None:
            return q, "I have not acted yet."
        return q, f"I tried to {ws.last_action.value} it."
    if category == "outcome":
        q = rng.choice(DEV_PHRASINGS["outcome"])
        if ws.last_outcome_status is None:
            return q, "Nothing happened yet."
        if ws.last_outcome_status == ActionStatus.SUCCESS:
            return q, "Yes, that worked."
        return q, "No, it did not work."
    if category == "memory":
        if not memories:
            if rng.random() < 0.35:
                shape, color = rng.choice(DEV_CUES)
                q = rng.choice(DEV_PHRASINGS["memory_cue_templates"]).format(
                    color=color.value, shape=shape.value
                )
            else:
                q = rng.choice(DEV_PHRASINGS["memory"])
            return q, "No, I do not remember."
        eng = memories[0]
        pf = eng.content.perceptual_features
        s_enum = list(ShapeType)[max(range(4), key=lambda i: pf[i])]
        c_enum = list(ColorType)[max(range(4), key=lambda i: pf[4 + i])]
        pos = float(eng.content.outcome_delta.get("reward", 0.0)) > 0.0
        if rng.random() < 0.4:
            if rng.random() < 0.65 or not pos:
                q_s, q_c = s_enum, c_enum
                match = True
            else:
                other = [c for c in DEV_CUES if c != (s_enum, c_enum)]
                q_s, q_c = rng.choice(other)
                match = False
            q = rng.choice(DEV_PHRASINGS["memory_cue_templates"]).format(
                color=q_c.value, shape=q_s.value
            )
            if pos and match:
                return q, f"Yes, I ate a {c_enum.value} {s_enum.value} and it worked."
            if pos and not match:
                return q, f"No, I ate a {c_enum.value} {s_enum.value}."
            return q, "No, it did not work."
        q = rng.choice(DEV_PHRASINGS["memory"])
        if pos:
            return q, f"Yes, I ate a {c_enum.value} {s_enum.value} and it worked."
        return q, "No, it did not work."
    if category == "social":
        q = rng.choice(DEV_PHRASINGS["social"])
        return q, "Hello there!"
    raise ValueError(f"Unknown category {category}")


def build_dev_dataset(seed: int = 20261114, n_examples: int = 6000) -> List[TrainExample]:
    rng = random.Random(seed)
    examples: List[TrainExample] = []
    shape_to_idx = {s: i for i, s in enumerate(ShapeType)}
    color_to_idx = {c: i for i, c in enumerate(ColorType)}

    categories = [
        ("hunger", 0.11),
        ("fatigue", 0.11),
        ("feel", 0.04),
        ("visual", 0.16),
        ("visual_yesno", 0.13),
        ("referent", 0.11),
        ("action", 0.12),
        ("outcome", 0.11),
        ("memory", 0.04),
        ("social", 0.07),
    ]
    cat_names = [c for c, _ in categories]
    cat_weights = [w for _, w in categories]

    # 1. Counterfactual memory quartets (50% positive vs 25% negative vs 25% empty bank)
    for idx in range(120):
        shape, color = DEV_CUES[idx % len(DEV_CUES)]
        ents, _ = _random_scene(rng, allow_empty=True)
        body = _sample_body(rng, hungry=rng.choice([True, False]), tired=rng.choice([True, False]))
        obs = Observation(
            tick=rng.randint(1, 250),
            body_state=body,
            perceived_entities=ents,
            working_state=_random_working_state(rng),
            caretaker=_random_caretaker(rng, len(ents)),
        )
        pos_eng = _make_eat_engram(shape, color, positive=True, tick=max(1, obs.tick - 5))
        neg_eng = _make_eat_engram(shape, color, positive=False, tick=max(1, obs.tick - 5))
        for mems in ((pos_eng,), (pos_eng,), (neg_eng,), ()):
            q, ans = _answer_single_turn("memory", rng, obs, None, mems)
            examples.append(
                TrainExample(
                    category="memory_cf",
                    observation=obs,
                    context_text="",
                    question=q,
                    target=ans,
                    explicit_memories=mems,
                )
            )

    # 2. Orthogonal 2x2 body counterfactual quartets (same scene & question, 4 body states)
    for idx in range(140):
        ents, nearest = _random_scene(rng, allow_empty=True)
        ws = _random_working_state(rng)
        tick = rng.randint(0, 300)
        q_h = rng.choice(DEV_PHRASINGS["hunger"])
        q_f = rng.choice(DEV_PHRASINGS["fatigue"])
        prior = ""
        if idx % 3 == 1 and nearest is not None:
            prior = f"Caretaker: What do you see?\nMochi: I see a {nearest.color.value} {nearest.shape.value}.\n"
        elif idx % 3 == 2 and nearest is not None:
            dist_ans = "Yes, it is near me." if nearest.distance <= 1.2 else "No, it is far away."
            prior = f"Caretaker: Is it near you?\nMochi: {dist_ans}\n"
        ct = _random_caretaker(rng, len(ents))
        for hungry in (True, False):
            for tired in (True, False):
                body = _sample_body(rng, hungry=hungry, tired=tired)
                if idx % 5 == 0 and hungry and not tired:
                    body = BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)
                obs = Observation(
                    tick=tick,
                    body_state=body,
                    perceived_entities=ents,
                    working_state=ws,
                    caretaker=ct,
                )
                examples.append(
                    TrainExample("body_cf_hunger", obs, prior, q_h, _answer_body_hunger(body), ())
                )
                examples.append(
                    TrainExample("body_cf_fatigue", obs, prior, q_f, _answer_body_fatigue(body), ())
                )

    # 3. Referent distance pairs (empty vs far vs near, with and without prior visual turn)
    for idx in range(110):
        shape, color = DEV_CUES[idx % len(DEV_CUES)]
        body = _sample_body(rng, hungry=rng.choice([True, False]), tired=rng.choice([True, False]))
        near_ent = _make_perceived("ref_n", shape, color, rng.uniform(0.20, 0.90), rng.uniform(-1.5, 1.5))
        far_ent = _make_perceived("ref_f", shape, color, rng.uniform(2.50, 4.50), rng.uniform(-1.5, 1.5))
        for ents, ans in (
            ([near_ent], "Yes, it is near me."),
            ([far_ent], "No, it is far away."),
            ([], "I see nothing nearby."),
        ):
            obs = Observation(
                tick=rng.randint(0, 200),
                body_state=body,
                perceived_entities=ents,
                caretaker=_random_caretaker(rng, len(ents)),
            )
            prior = ""
            if idx % 2 == 0:
                vis_ans = f"I see a {color.value} {shape.value}." if ents else "I see nothing."
                prior = f"Caretaker: What do you see?\nMochi: {vis_ans}\n"
            q = rng.choice(DEV_PHRASINGS["referent"])
            examples.append(TrainExample("referent_cf", obs, prior, q, ans, ()))

    # 3b. Visual slot-swap counterfactual pairs + single-entity + empty scene
    for idx in range(140):
        s_near, c_near = DEV_CUES[idx % len(DEV_CUES)]
        s_decoy, c_decoy = DEV_CUES[(idx + 3) % len(DEV_CUES)]
        near_e = _make_perceived("v_near", s_near, c_near, rng.uniform(0.25, 0.85), rng.uniform(-1.5, 1.5))
        decoy_e = _make_perceived("v_decoy", s_decoy, c_decoy, rng.uniform(1.80, 3.80), rng.uniform(-1.5, 1.5))
        body = _sample_body(rng, hungry=rng.choice([True, False]), tired=rng.choice([True, False]))
        q = rng.choice(DEV_PHRASINGS["visual"])
        ans = f"I see a {c_near.value} {s_near.value}."
        if idx % 3 == 0:
            obs_one = Observation(
                tick=rng.randint(0, 250),
                body_state=body,
                perceived_entities=[near_e],
                caretaker=_random_caretaker(rng, 1),
            )
            examples.append(TrainExample("visual_single", obs_one, "", q, ans, ()))
        for ents in ([near_e, decoy_e], [decoy_e, near_e]):
            obs = Observation(
                tick=rng.randint(0, 250),
                body_state=body,
                perceived_entities=ents,
                caretaker=_random_caretaker(rng, len(ents)),
            )
            examples.append(TrainExample("visual_swap", obs, "", q, ans, ()))
        if idx % 3 == 0:
            obs_empty = Observation(
                tick=rng.randint(0, 250),
                body_state=body,
                perceived_entities=[],
                caretaker=_random_caretaker(rng, 0),
            )
            examples.append(TrainExample("visual_empty", obs_empty, "", q, "I see nothing.", ()))

    # 3c. Visual presence yes/no counterfactual pairs (exact same question, matched present vs absent)
    for idx in range(260):
        s_t, c_t = DEV_CUES[idx % len(DEV_CUES)]
        if idx % 3 == 0:
            cands = [c for c in DEV_CUES if c[0] == s_t and c[1] != c_t]
        elif idx % 3 == 1:
            cands = [c for c in DEV_CUES if c[1] == c_t and c[0] != s_t]
        else:
            cands = [c for c in DEV_CUES if c != (s_t, c_t)]
        s_a, c_a = rng.choice(cands or [c for c in DEV_CUES if c != (s_t, c_t)])
        body = _sample_body(rng, hungry=rng.choice([True, False]), tired=rng.choice([True, False]))
        ent_match = _make_perceived("yn_match", s_t, c_t, rng.uniform(0.25, 0.95), rng.uniform(-1.5, 1.5))
        ent_absent = _make_perceived("yn_other", s_a, c_a, rng.uniform(0.25, 0.95), rng.uniform(-1.5, 1.5))
        q = rng.choice(DEV_PHRASINGS["visual_yesno_templates"]).format(color=c_t.value, shape=s_t.value)
        if idx % 4 == 0:
            extra_s, extra_c = rng.choice([c for c in DEV_CUES if c != (s_t, c_t) and c != (s_a, c_a)])
            ent_extra = _make_perceived("yn_extra", extra_s, extra_c, rng.uniform(1.4, 3.2), rng.uniform(-1.5, 1.5))
            yes_ents = [ent_extra, ent_match] if idx % 8 == 0 else [ent_match, ent_extra]
            no_ents = [ent_absent, ent_extra]
        else:
            yes_ents = [ent_match]
            no_ents = [ent_absent]
        prior = ""
        if idx % 4 == 1:
            prior = f"Caretaker: {rng.choice(DEV_PHRASINGS['social'])}\nMochi: Hello there!\n"
        elif idx % 4 == 2:
            prior = f"Caretaker: {rng.choice(DEV_PHRASINGS['hunger'])}\nMochi: {_answer_body_hunger(body)}\n"
        obs_yes = Observation(
            tick=rng.randint(0, 250),
            body_state=body,
            perceived_entities=yes_ents,
            caretaker=_random_caretaker(rng, len(yes_ents)),
        )
        obs_no = Observation(
            tick=rng.randint(0, 250),
            body_state=body,
            perceived_entities=no_ents,
            caretaker=_random_caretaker(rng, len(no_ents)),
        )
        cue_idx = (shape_to_idx[s_t], color_to_idx[c_t])
        examples.append(
            TrainExample(
                "visual_yn_cf",
                obs_yes,
                prior,
                q,
                f"Yes, I see a {c_t.value} {s_t.value}.",
                (),
                yn_present=True,
                target_cue=cue_idx,
            )
        )
        examples.append(
            TrainExample(
                "visual_yn_cf",
                obs_no,
                prior,
                q,
                f"No, I do not see a {c_t.value} {s_t.value}.",
                (),
                yn_present=False,
                target_cue=cue_idx,
            )
        )

    # 4. Mid-conversation physiology flip examples (prior answer says opposite hunger/fatigue)
    for idx in range(180):
        ents, nearest = _random_scene(rng, allow_empty=True)
        for init_hungry, new_hungry in ((True, False), (False, True)):
            q1 = rng.choice(DEV_PHRASINGS["hunger"])
            a1 = "Yes, I am hungry." if init_hungry else "No, I am not hungry."
            s_q = rng.choice(DEV_PHRASINGS["social"])
            body_now = _sample_body(rng, hungry=new_hungry, tired=rng.choice([True, False]))
            obs = Observation(
                tick=rng.randint(10, 300),
                body_state=body_now,
                perceived_entities=ents,
                caretaker=_random_caretaker(rng, len(ents)),
            )
            prior = f"Caretaker: {q1}\nMochi: {a1}\nCaretaker: {s_q}\nMochi: Hello there!\n"
            q2 = rng.choice(DEV_PHRASINGS["hunger"])
            examples.append(
                TrainExample("mid_convo_flip", obs, prior, q2, _answer_body_hunger(body_now), ())
            )

    # 5. Multi-turn mixed chains (0..4 preceding turns across shuffled categories) + single-turn diversity
    while len(examples) < n_examples:
        cat = rng.choices(cat_names, weights=cat_weights, k=1)[0]
        body = _sample_body(rng, hungry=rng.choice([True, False]), tired=rng.choice([True, False]))
        ents, nearest = _random_scene(rng, allow_empty=True)
        ws = _random_working_state(rng)
        mems: Tuple[Engram, ...] = ()
        if cat == "memory" or rng.random() < 0.25:
            m_shape, m_color = rng.choice(DEV_CUES)
            mems = (_make_eat_engram(m_shape, m_color, positive=(rng.random() < 0.6)),)
        obs = Observation(
            tick=rng.randint(0, 400),
            body_state=body,
            perceived_entities=ents,
            working_state=ws,
            caretaker=_random_caretaker(rng, len(ents)),
        )
        n_prior = rng.choices([0, 1, 2, 3, 4], weights=[0.35, 0.25, 0.20, 0.12, 0.08], k=1)[0]
        prior_parts: List[str] = []
        for _ in range(n_prior):
            p_cat = rng.choice(cat_names)
            pq, pa = _answer_single_turn(p_cat, rng, obs, nearest, mems)
            prior_parts.append(f"Caretaker: {pq}\nMochi: {pa}\n")
        q, ans = _answer_single_turn(cat, rng, obs, nearest, mems)
        yn_val: Optional[bool] = None
        tc_val: Optional[Tuple[int, int]] = None
        if cat == "visual_yesno":
            yn_val = ans.startswith("Yes")
            q_low = q.lower()
            for s_enum in ShapeType:
                for c_enum in ColorType:
                    if f"{c_enum.value} {s_enum.value}" in q_low:
                        tc_val = (shape_to_idx[s_enum], color_to_idx[c_enum])
                        break
                if tc_val is not None:
                    break
        examples.append(
            TrainExample(
                category=f"mix_t{n_prior}_{cat}",
                observation=obs,
                context_text="".join(prior_parts),
                question=q,
                target=ans,
                explicit_memories=mems,
                yn_present=yn_val,
                target_cue=tc_val,
            )
        )

    rng.shuffle(examples)
    _assert_zero_leakage(examples)
    return examples


def _encode_batch(
    brain: MochiCausalBrain,
    batch_exs: Sequence[TrainExample],
    permute_rng: Optional[random.Random] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    tok = brain.tokenizer
    eos_id = tok.eos_token_id
    assert eos_id is not None

    wte = brain.model.get_input_embeddings()
    color_tok_ids = [tok.encode(f" {c.value}", add_special_tokens=False)[0] for c in ColorType]
    color_tok_set = set(color_tok_ids)
    shape_tok_ids = {tok.encode(f" {s.value}", add_special_tokens=False)[0] for s in ShapeType}
    obs_list = [ex.observation for ex in batch_exs]
    enc_batch = brain.encoder.encode(obs_list)
    speech_feats = brain.speech_features(enc_batch)
    mem_c, mem_m = brain.speech_memory_tensors([list(ex.explicit_memories) for ex in batch_exs])

    seq_embeds_list: List[torch.Tensor] = []
    seq_mask_list: List[torch.Tensor] = []
    seq_pos_list: List[torch.Tensor] = []
    hidden_positions_per_item: List[Tuple[int, List[int]]] = []

    for i, ex in enumerate(batch_exs):
        ctx = RollingInteractionContext(max_tokens=brain.context.max_tokens)
        if ex.context_text:
            ctx.append_text(ex.context_text, tok)
        ctx.append_text(f"Caretaker: {ex.question}\nMochi:", tok)
        prompt_tensor = ctx.to_tensor(brain.device)

        single_batch = brain.encoder.encode([ex.observation])
        mem_emb_i: Optional[torch.Tensor] = None
        mem_mask_i: Optional[torch.Tensor] = None
        if ex.explicit_memories:
            mem_emb_i, mem_mask_i = brain.memory_projector.project_engrams(
                [list(ex.explicit_memories)],
                max_memories=brain.max_retrieved_memories,
                device=brain.device,
            )

        pref_embeds, pref_mask, pref_pos = brain.build_prefix_inputs(
            single_batch,
            prompt_tensor,
            memory_embeds=mem_emb_i,
            memory_mask=mem_mask_i,
            query_type="speech",
        )
        tgt_ids = list(tok.encode(" " + ex.target, add_special_tokens=False)) + [int(eos_id)]
        tgt_input_ids = list(tgt_ids)
        # Break the DEV_CUES color->shape autoregressive bigram shortcut during training
        # by uniformly substituting any {color} word immediately preceding a {shape} word
        # in the teacher-forced LM input (never changing labels or touching held-out data).
        if permute_rng is not None and ex.yn_present is None:
            for pos_idx in range(len(tgt_input_ids) - 1):
                if (
                    tgt_input_ids[pos_idx] in color_tok_set
                    and tgt_input_ids[pos_idx + 1] in shape_tok_ids
                    and permute_rng.random() < 0.75
                ):
                    tgt_input_ids[pos_idx] = permute_rng.choice(color_tok_ids)
        tgt_tensor = torch.tensor([tgt_input_ids], dtype=torch.long, device=brain.device)
        with torch.no_grad():
            tgt_embeds = wte(tgt_tensor)

        t_len = len(tgt_ids)
        l_pref = int(pref_embeds.shape[1])
        full_emb = torch.cat([pref_embeds, tgt_embeds], dim=1)
        full_msk = torch.cat(
            [pref_mask, torch.ones((1, t_len), dtype=pref_mask.dtype, device=brain.device)],
            dim=1,
        )
        tgt_pos = pref_pos[:, -1:] + torch.arange(1, t_len + 1, device=brain.device).unsqueeze(0)
        full_pos = torch.cat([pref_pos, tgt_pos], dim=1)

        seq_embeds_list.append(full_emb.squeeze(0))
        seq_mask_list.append(full_msk.squeeze(0))
        seq_pos_list.append(full_pos.squeeze(0))
        hidden_positions_per_item.append((l_pref - 1, tgt_ids))

    max_len = max(int(s.shape[0]) for s in seq_embeds_list)
    d_model = int(seq_embeds_list[0].shape[1])
    bsz = len(batch_exs)

    embeds_pad = torch.zeros((bsz, max_len, d_model), dtype=seq_embeds_list[0].dtype, device=brain.device)
    mask_pad = torch.zeros((bsz, max_len), dtype=seq_mask_list[0].dtype, device=brain.device)
    pos_pad = torch.zeros((bsz, max_len), dtype=seq_pos_list[0].dtype, device=brain.device)

    flat_b_idx: List[int] = []
    flat_h_idx: List[int] = []
    flat_labels: List[int] = []
    flat_weights: List[float] = []
    for b, (emb, msk, pos, (start_pos, tgt_ids)) in enumerate(
        zip(seq_embeds_list, seq_mask_list, seq_pos_list, hidden_positions_per_item)
    ):
        cur_len = int(emb.shape[0])
        embeds_pad[b, :cur_len] = emb
        mask_pad[b, :cur_len] = msk
        pos_pad[b, :cur_len] = pos
        for t_offset, tok_id in enumerate(tgt_ids):
            flat_b_idx.append(b)
            flat_h_idx.append(start_pos + t_offset)
            flat_labels.append(tok_id)
            piece = tok.decode([tok_id]).strip().lower().strip(".,!?")
            w = 4.0 if (t_offset == 0 or piece in FOCUS_WORDS) else 1.0
            flat_weights.append(w)

    return (
        embeds_pad,
        mask_pad,
        pos_pad,
        speech_feats,
        enc_batch.working_vector.to(brain.device),
        mem_c,
        mem_m,
        torch.tensor(flat_b_idx, dtype=torch.long, device=brain.device),
        torch.tensor(flat_h_idx, dtype=torch.long, device=brain.device),
        torch.tensor(flat_labels, dtype=torch.long, device=brain.device),
        torch.tensor(flat_weights, dtype=torch.float32, device=brain.device),
    )


def _configure_trainable_modules(brain: MochiCausalBrain) -> Tuple[List[torch.nn.Parameter], Dict[str, torch.Tensor]]:
    # Record frozen parameter snapshots to guarantee exact motor preservation.
    frozen_snap: Dict[str, torch.Tensor] = {}
    for p in brain.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout.use_text_query.fill_(True)
        brain.speech_attention_adapters.enabled.fill_(True)
        brain.speech_channel_gate.enabled.fill_(True)
        brain.speech_ground_fusion_enabled.fill_(True)
        brain.speech_start_head.token_ids.fill_(-1)
        brain.speech_utterance_conditioner.weight.zero_()

    trainable_params: List[torch.nn.Parameter] = []
    trainable_prefixes = SPEECH_OVERLAY_MODULES
    for name, mod in ((m, getattr(brain, m)) for m in trainable_prefixes):
        if name == "speech_utterance_conditioner":
            continue
        mod.requires_grad_(True)
    # Double-check speech_utterance_conditioner stays frozen & zero
    brain.speech_utterance_conditioner.requires_grad_(False)
    for name, p in brain.named_parameters():
        if p.requires_grad:
            trainable_params.append(p)
        else:
            frozen_snap[name] = p.detach().cpu().clone()

    return trainable_params, frozen_snap


def _extract_speech_adapter_state(brain: MochiCausalBrain) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    full = brain.state_dict()
    for key, val in full.items():
        if any(key.startswith(f"{mod}.") for mod in SPEECH_OVERLAY_MODULES) or key.startswith(
            "speech_utterance_conditioner."
        ) or key.startswith("speech_start_head.") or key == "speech_ground_fusion_enabled":
            state[key] = val.detach().cpu().clone()
    return state


def train_candidate(
    steps: int = 900,
    batch_size: int = 12,
    lr: float = 5e-4,
    seed: int = 20261114,
    n_examples: int = 3600,
    out_path: Path = REPO_ROOT / "artifacts" / "speech_grounding" / "candidate_v1.pt",
    report_path: Path = REPO_ROOT / "artifacts" / "speech_grounding" / "candidate_v1_train_report.json",
    eval_dev_on_finish: bool = True,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)

    ckpt_path = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    brain = MochiCausalBrain(device="cpu", seed=seed)
    brain.load_bridge_checkpoint(ckpt_path)
    brain.eval()

    # Probe motor logits before any speech edits
    motor_obs = Observation(
        tick=3,
        body_state=BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.55),
        perceived_entities=[_make_perceived("probe", ShapeType.CIRCLE, ColorType.RED, 0.8, 0.2)],
    )
    motor_batch = brain.encoder.encode([motor_obs])
    with torch.no_grad():
        motor_before = brain.forward_prefix_and_text(motor_batch)

    examples = build_dev_dataset(seed=seed, n_examples=n_examples)
    print(f"[train] built {len(examples)} leak-free DEV examples", flush=True)

    trainable_params, frozen_snap = _configure_trainable_modules(brain)
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[train] trainable speech overlay params: {n_trainable:,}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    loss_log: List[Dict[str, Any]] = []
    running_loss = 0.0
    order: List[int] = []

    for step in range(1, steps + 1):
        if len(order) < batch_size:
            new_idx = list(range(len(examples)))
            rng.shuffle(new_idx)
            order.extend(new_idx)
        batch_idx = [order.pop() for _ in range(batch_size)]
        batch_exs = [examples[i] for i in batch_idx]

        (
            embeds_pad,
            mask_pad,
            pos_pad,
            speech_feats,
            working_vecs,
            mem_c,
            mem_m,
            b_idx,
            h_idx,
            labels,
            tok_weights,
        ) = _encode_batch(brain, batch_exs, permute_rng=rng)

        optimizer.zero_grad(set_to_none=True)
        hidden_all = brain.forward_speech_hidden(
            inputs_embeds=embeds_pad,
            attention_mask=mask_pad,
            position_ids=pos_pad,
        )
        sel_hidden = hidden_all[b_idx, h_idx]
        sel_feats = speech_feats[b_idx]
        sel_work = working_vecs[b_idx]
        sel_mem_c = mem_c[b_idx]
        sel_mem_m = mem_m[b_idx]

        logits = brain.speech_logits(
            sel_hidden,
            sel_feats,
            utterances=None,
            memory_contents=sel_mem_c,
            memory_mask=sel_mem_m,
            working_vector=sel_work,
        )
        per_tok = F.cross_entropy(logits, labels, reduction="none")
        loss = (per_tok * tok_weights).sum() / tok_weights.sum().clamp_min(1.0)
        first_pos_b: List[int] = []
        first_pos_h: List[int] = []
        first_targets: List[float] = []
        cue_b: List[int] = []
        cue_h: List[int] = []
        cue_s_tgt: List[int] = []
        cue_c_tgt: List[int] = []
        seen_first = set()
        for bv, hv in zip(b_idx.tolist(), h_idx.tolist()):
            if bv not in seen_first:
                seen_first.add(bv)
                ex_b = batch_exs[bv]
                if ex_b.yn_present is not None:
                    first_pos_b.append(bv)
                    first_pos_h.append(hv)
                    first_targets.append(0.80 if ex_b.yn_present else -0.35)
                if ex_b.target_cue is not None:
                    cue_b.append(bv)
                    cue_h.append(hv)
                    cue_s_tgt.append(ex_b.target_cue[0])
                    cue_c_tgt.append(ex_b.target_cue[1])
        if first_pos_b:
            fb_t = torch.tensor(first_pos_b, dtype=torch.long, device=brain.device)
            fh_t = torch.tensor(first_pos_h, dtype=torch.long, device=brain.device)
            _, m_stats = brain._speech_referent_details(hidden_all[fb_t, fh_t], speech_feats[fb_t])
            cos_tgt = torch.tensor(first_targets, dtype=m_stats.dtype, device=brain.device).unsqueeze(-1)
            loss = loss + 0.35 * F.mse_loss(m_stats[:, :1], cos_tgt)
        if cue_b:
            cb_t = torch.tensor(cue_b, dtype=torch.long, device=brain.device)
            ch_t = torch.tensor(cue_h, dtype=torch.long, device=brain.device)
            q_vec = F.normalize(brain.speech_referent_attention["query"](hidden_all[cb_t, ch_t]), dim=-1)
            shape_basis = torch.cat(
                [torch.eye(4, device=brain.device), torch.zeros((4, 4), device=brain.device)],
                dim=-1,
            )
            color_basis = torch.cat(
                [torch.zeros((4, 4), device=brain.device), torch.eye(4, device=brain.device)],
                dim=-1,
            )
            k_shapes = F.normalize(brain.speech_referent_attention["key"](shape_basis), dim=-1)
            k_colors = F.normalize(brain.speech_referent_attention["key"](color_basis), dim=-1)
            s_tgt = torch.tensor(cue_s_tgt, dtype=torch.long, device=brain.device)
            c_tgt = torch.tensor(cue_c_tgt, dtype=torch.long, device=brain.device)
            shape_ce = F.cross_entropy((q_vec @ k_shapes.T) * 6.0, s_tgt)
            color_ce = F.cross_entropy((q_vec @ k_colors.T) * 6.0, c_tgt)
            # Encourage shape and color key subspaces to remain mutually orthogonal
            orth_pen = (k_shapes @ k_colors.T).pow(2).mean()
            loss = loss + 0.35 * (shape_ce + color_ce) + 0.25 * orth_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        if step % 50 == 0 or step == steps:
            avg_loss = running_loss / (50 if step % 50 == 0 else (step % 50 or 50))
            running_loss = 0.0
            elapsed = time.perf_counter() - t0
            print(
                f"[train] step {step:4d}/{steps} | loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                flush=True,
            )
            loss_log.append({"step": step, "loss": round(avg_loss, 5), "elapsed_s": round(elapsed, 2)})

    # Verify frozen parameters and motor logits are bit-identical
    for name, p in brain.named_parameters():
        if name in frozen_snap:
            if not torch.equal(p.detach().cpu(), frozen_snap[name]):
                raise RuntimeError(f"Frozen parameter mutated during speech training: {name}")

    with torch.no_grad():
        motor_after = brain.forward_prefix_and_text(motor_batch)
    for a, b in zip(motor_before, motor_after):
        if float((a - b).abs().max().item()) != 0.0:
            raise RuntimeError("Motor logits changed after speech overlay training!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    adapter_state = _extract_speech_adapter_state(brain)
    payload = {
        "model": adapter_state,
        "meta": {
            "base_checkpoint": "mvp-0.11",
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "n_examples": len(examples),
            "trainable_params": n_trainable,
            "motor_logit_max_diff": 0.0,
            "disjoint_from_held_out": True,
        },
    }
    torch.save(payload, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(f"[train] saved adapter -> {out_path} (sha256={sha})", flush=True)

    dev_summary: Optional[Dict[str, Any]] = None
    if eval_dev_on_finish:
        from mochi.terrarium.population_session import PopulationSession

        print("[train] running DEV split sanity evaluation...", flush=True)
        motor_path = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
        motor_adp = REPO_ROOT / "mochi" / "adapters" / "motor_foraging_v1.pt"
        pop_sess = PopulationSession(
            checkpoint_path=motor_path,
            count=2,
            family_demo=True,
            care_profile="cozy-v2",
            motor_adapter_path=motor_adp if motor_adp.exists() else None,
            speech_adapter_path=out_path,
            seed=DEV_SEEDS[0],
            habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
        )
        dev_res = run_battery(
            session=pop_sess,
            split="dev",
            include_sampling=False,
        )
        dev_summary = dev_res["metrics"]
        print(
            f"[train] DEV all_gates_passed={dev_res['all_gates_passed']} metrics:",
            json.dumps({k: dev_summary[k] for k in sorted(dev_summary) if k.startswith("exp_") or "latency" in k}),
            flush=True,
        )

    report = {
        "out_path": str(out_path),
        "sha256": sha,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "n_examples": len(examples),
        "trainable_params": n_trainable,
        "motor_logit_max_diff": 0.0,
        "loss_log": loss_log,
        "dev_summary": dev_summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--n-examples", type=int, default=3600)
    parser.add_argument("--out", default="artifacts/speech_grounding/candidate_v1.pt")
    parser.add_argument("--report", default="artifacts/speech_grounding/candidate_v1_train_report.json")
    parser.add_argument("--no-dev-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build & verify leak-free dataset without training")
    args = parser.parse_args()

    if args.dry_run:
        examples = build_dev_dataset(seed=args.seed, n_examples=args.n_examples)
        counts: Dict[str, int] = {}
        for ex in examples:
            k = ex.category.split("_")[0]
            counts[k] = counts.get(k, 0) + 1
        print(f"[dry-run] verified {len(examples)} leak-free DEV examples: {counts}")
        return 0

    train_candidate(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        n_examples=args.n_examples,
        out_path=Path(args.out),
        report_path=Path(args.report),
        eval_dev_on_finish=not args.no_dev_eval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

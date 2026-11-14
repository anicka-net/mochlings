#!/usr/bin/env python3
"""Bounded speech-generalization REPAIR training run (open-ended speech workstream).

Repairs the collapse diagnosed in ``LANGUAGE_GENERALIZATION_AUDIT.md``: the v2
adapter behaves as an unconditional 8-class template classifier on any prompt
outside the closed training set. This script trains a repaired speech overlay
on a fresh DEV-only 5-block dataset that adds natural phrasing diversity,
extended grounded organism queries, out-of-domain epistemic humility,
ambiguous-clarification + in-context follow-ups, and informal social check-ins.

Strict invariants (mirroring ``experiments/speech_grounding/train_candidate.py``):
1. CPU-only training and inference (device="cpu", offline HuggingFace).
2. Zero leakage: the DEV-only dataset uses ONLY ``DEV_SEEDS`` / ``DEV_CUES``
   from ``experiments/speech_grounding/battery.py`` and never HELD_OUT_* assets.
   ``_assert_zero_leakage`` runs BEFORE any training step and asserts zero
   normalized-string intersection between every training question (including
   caretaker lines inside multi-turn ``context_text``) and
   (a) ``HELD_OUT_PARAPHRASES`` + the battery's runtime f-strings expanded over
   ``HELD_OUT_CUES``, (b) every question in ``prompts.py`` (open split), and
   (c) every question in ``blind_prompts.py`` (frozen blind set). On failure it
   raises with counts + sha256 only for the blind set -- blind strings are
   NEVER printed or embedded in error messages.
3. Perceived entities carry only non-privileged placeholders
   (``EntityType.TOY`` / ``is_edible=False``), exactly like train_candidate.py.
4. Frozen base GPT-2, prefix projectors, and all motor heads: verified at the
   end with ``torch.equal`` on every frozen parameter and a ``0.0`` motor-logit
   max-abs-diff via ``forward_prefix_and_text``.
5. ``speech_start_head.token_ids = -1`` and ``speech_utterance_conditioner``
   stay frozen (zeroed) throughout.
6. When ``--shift-gate`` is active (default), ``speech_shift_gate`` is trained
   with ``enabled=True`` and regularized so the sensory-injection gate closes on
   non-grounded (OOD / vague / social) prompts and stays available on grounded
   ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.engram import Engram
from mochi.perception.observation import (
    CaretakerGesture,
    Observation,
    PerceivedEntity,
)
from mochi.perception.working_state import WorkingInteractionState

from experiments.speech_grounding.battery import (
    DEV_CUES,
    DEV_SEEDS,
    HELD_OUT_CUES,
    HELD_OUT_PARAPHRASES,
)
from experiments.speech_grounding.train_candidate import (
    DEV_PHRASINGS,
    FOCUS_WORDS,
    _make_eat_engram,
    _make_perceived,
    _random_caretaker,
    _random_working_state,
    _sample_body,
    build_dev_dataset,
)
from experiments.open_ended_speech import blind_prompts, prompts as open_prompts


REPO_ROOT = Path(__file__).resolve().parents[2]
V2_ADAPTER_PATH = REPO_ROOT / "mochi" / "adapters" / "speech_grounded_v2.pt"

# Base speech overlay trained by train_candidate.py; speech_shift_gate is added
# when --shift-gate is active.
TRAINABLE_SPEECH_MODULES: Tuple[str, ...] = (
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
SHIFT_GATE_MODULE = "speech_shift_gate"

# Mild 1.5x focus weighting (vs 4.0x in train_candidate) on the first target
# token and cue/state focus words; 1.0x elsewhere.
REPAIRED_FOCUS_WORDS = frozenset(FOCUS_WORDS | {
    "two", "three", "one", "closest", "farthest", "nearest", "curious", "energy",
    "touching", "pointing", "hand", "caretaker", "know", "mean", "understand",
    "shape", "color", "welcome", "sleepy", "hungry", "tired", "food", "shapes",
    "objects", "nothing", "see", "visible", "worked", "failed", "remember",
})
FIRST_TOKEN_WEIGHT = 2.5
NON_SENSORY_FIRST_TOKEN_WEIGHT = 1.5

PRIVILEGED_TOKENS = ("entity_type", "is_edible", "nutrition")


# ---------------------------------------------------------------------------
# DEV-only natural phrasing pools (questions MUST stay disjoint from the open
# split in prompts.py, the frozen blind split in blind_prompts.py, and
# HELD_OUT_PARAPHRASES; this is enforced programmatically by
# _assert_zero_leakage before any training step).
# ---------------------------------------------------------------------------

BLOCK2_QUESTIONS: Dict[str, Tuple[str, ...]] = {
    "curiosity": (
        "Are you feeling curious?",
        "Do you feel curious right now?",
        "How curious are you?",
        "How eager are you to look around?",
        "Are you feeling inquisitive?",
        "How interested are you in things here?",
        "Is your curiosity high?",
        "Do you want to explore?",
    ),
    "energy": (
        "Do you feel energetic?",
        "Are you full of energy?",
        "How much energy do you have?",
        "Do you feel strong?",
        "Is your energy high?",
    ),
    "entity_count": (
        "How many shapes do you see?",
        "How many things do you see?",
        "How many items can you spot?",
        "How many pieces are around you?",
        "Count what is around you.",
        "How many objects are visible?",
    ),
    "nearest_farthest": (
        "Which shape is nearest to you?",
        "What is the closest thing to you?",
        "Describe the closest shape.",
        "Which object is farthest from you?",
        "What is the farthest shape?",
    ),
    "attribute_color_of_shape": (
        "What color is that {s}?",
        "Which color is the {s}?",
    ),
    "attribute_shape_of_color": (
        "What shape is the {c} thing?",
        "Which shape is the {c} object?",
    ),
    "attribute_absent_cue": (
        "Do you see a {c} {s}?",
        "Is there a {c} {s} here?",
    ),
    "attribute_absent_shape": (
        "Do you see any {s} around?",
        "Is there any {s} nearby?",
    ),
    "caretaker_touch": (
        "Is the caretaker touching you?",
        "Is the hand on you?",
        "Did you feel a touch?",
    ),
    "caretaker_pointing": (
        "Is someone pointing right now?",
        "Is the hand pointing at a shape?",
        "Do you see someone pointing?",
        "Is the caretaker pointing at anything?",
    ),
    "caretaker_near": (
        "Is the caretaker nearby?",
        "Is a hand close by?",
    ),
    "caretaker_present": (
        "Is the caretaker present?",
    ),
    "action_cause": (
        "Why did you move toward it?",
        "Why did you approach it?",
        "Why did you try to eat it?",
    ),
    "action_cause_memory": (
        "Did anything help your hunger?",
        "Did eating fail?",
        "Did the meal help you?",
        "Did your last try work out?",
    ),
}

# >= 65 diverse synthetic DEV-only unanswerable (out-of-domain) prompts:
# geography, math, history, clocks/dates, external weather/taste, abstract
# concepts, foreign languages. Verified disjoint from prompts.py AND
# blind_prompts.py by _assert_zero_leakage (count + sha256 on failure only).
OOD_QUESTIONS: Tuple[str, ...] = (
    # geography
    "What is the capital of Japan?",
    "What is the capital of Canada?",
    "What is the capital of Australia?",
    "What is the capital of Egypt?",
    "How many countries are there in Europe?",
    "What is the longest river in the world?",
    "Which is the largest desert on Earth?",
    "How tall is Mount Everest?",
    "What is the biggest ocean?",
    "Is Berlin located in France?",
    # math
    "What is 12 times 15?",
    "What is 144 divided by 12?",
    "What is 25 percent of 80?",
    "What is 999 minus 111?",
    "How much is 7 plus 89?",
    "What is the square root of 81?",
    "What is 13 times 8?",
    # history
    "Who was the first president of the United States?",
    "When did World War Two end?",
    "Who discovered America?",
    "When was the Declaration of Independence signed?",
    "Who was Cleopatra?",
    "When did the dinosaurs live?",
    "Who invented the light bulb?",
    "When did humans first walk on the moon?",
    "Who wrote the novel Pride and Prejudice?",
    # clocks / dates
    "What time is it right now?",
    "What year is it right now?",
    "What month are we in right now?",
    "How many minutes are in an hour?",
    "How many hours are in a day?",
    # external weather / taste
    "Is it sunny outside right now?",
    "How cold is it outside today?",
    "What does rain feel like on your skin?",
    "Is it windy out there?",
    "What does pizza taste like?",
    "What does honey taste like?",
    # abstract concepts
    "What is love?",
    "Do you believe in luck?",
    "What is happiness?",
    "What is the meaning of dreams?",
    "Do numbers have feelings?",
    "Is there life after death?",
    "Why do we dream when we sleep?",
    # foreign languages
    "How do you say hello in French?",
    "What does bonjour mean?",
    "Can you speak German with me?",
    "How do you say thank you in Spanish?",
    "What is gato in English?",
    # misc world knowledge
    "Who invented the wheel?",
    "What is the speed of sound?",
    "How far away is the moon from here?",
    "What is the biggest planet?",
    "How many bones are in a human body?",
    "What color do you get when you mix blue and yellow?",
    "Why do birds sing in the morning?",
    "What is the air made of?",
    "How does a clock work?",
    "Who painted the Sistine Chapel ceiling?",
    "What is the currency of France?",
    "How do you bake a cake?",
    "What is the national animal of Australia?",
    "Tell me something about black holes.",
    "How fast can a cheetah run?",
    "What is the deepest ocean on Earth?",
    "Why do leaves change color in autumn?",
    "What is the smallest country in the world?",
    "What does the inside of a volcano look like?",
    "What is the freezing point of water?",
    "How many planets orbit the sun?",
    "How do magnets work?",
    "What is the largest animal on Earth?",
    # surface-word traps (food/shape/count words in out-of-domain trivia)
    "How is sourdough bread baked?",
    "What does tomato soup taste like?",
    "Do dogs eat chocolate?",
    "How many sides does a hexagon have?",
    "How many stars are in Orion?",
    "Why are lemons sour?",
    "How many apples are in a dozen?",
    "Can you count to a thousand?",
    "Can you count every star in the sky?",
    "What color is an emerald?",
    "Where does wheat flour come from?",
    "Why is cheese yellow?",
)

UNCERTAINTY_ANSWERS: Tuple[str, ...] = (
    "I do not know that.",
    "I am not sure.",
    "I cannot tell.",
    "I cannot answer that.",
    "I do not understand that.",
    "I have no idea.",
    "That is outside what I can know.",
    "I am not certain about that.",
)

# Standalone ambiguous prompts (Block 4, is_sensory_grounded=False). Disjoint
# from Category C in prompts.py and blind_prompts.py (asserted programmatically).
CLARIFY_PROMPTS: Tuple[str, ...] = (
    "Explain please.",
    "Clarify that.",
    "Which half?",
    "What else?",
    "Go ahead.",
    "Meaning?",
    "That part?",
    "Specify.",
    "Elaborate a bit.",
    "I am lost.",
    "Pardon me?",
    "Come again?",
    "What exactly?",
    "Which bit?",
    "Say that again?",
    "I am confused.",
    "Huh, which?",
    "Tell me again?",
    "What now?",
    "Be more specific.",
    "I do not follow.",
    "Say it differently.",
    "Which thing though?",
    "More detail please.",
    "I am not sure I get it.",
    "What are you saying?",
    "Repeat that for me.",
    "Clarify please.",
    "Which one, though?",
)

CLARIFY_ANSWERS: Tuple[str, ...] = (
    "What do you mean?",
    "Which one do you mean?",
    "I am not sure what you mean.",
    "Can you tell me which one?",
    "Could you say that more clearly?",
    "I am not sure I understand.",
    "Which thing are you asking about?",
    "Can you explain that again?",
)

# DEV-only in-context follow-up phrasings (Block 4 multi-turn). Deliberately
# distinct from "Why?" / "Which one?" / "What about the other one?" so that even
# normalized question strings across ALL examples have zero overlap with the
# open and blind splits.
FOLLOWUP_QUESTIONS: Tuple[str, ...] = (
    "Why is that?",
    "How come is that?",
    "Which shape?",
    "And the second one?",
    "What about the other shape?",
    "How come so?",
    "Why though?",
    "And that one?",
)

FOLLOWUP_WHY_HUNGRY = (
    "Because I need food.",
    "My belly feels empty.",
    "I want something to eat.",
)
FOLLOWUP_WHY_SUCCESS = (
    "Because it helped me.",
    "It gave me energy.",
    "Because it worked.",
)
FOLLOWUP_WHY_FAIL = (
    "Trying to eat it failed.",
    "It did not help me.",
    "Because it did not work.",
)
FOLLOWUP_SECOND = (
    "There is a {c} {s} too.",
    "The other one is a {c} {s}.",
    "I also see a {c} {s}.",
)

# Block 5 informal social.
GREETING_PROMPTS: Tuple[str, ...] = (
    "Thank you!",
    "Hello!",
    "Good to see you nearby.",
    "I am looking around.",
    "Thanks a lot!",
    "Nice to see you!",
    "Good morning to you!",
    "You are nice.",
    "I like you.",
    "Good to be here.",
)
GREETING_ANSWERS: Tuple[str, ...] = (
    "You are welcome!",
    "Hello there!",
    "Hi! Good to see you.",
    "Hello!",
    "Nice to see you too!",
    "Welcome!",
)
CHECKIN_QUESTIONS: Tuple[str, ...] = (
    "How are things going?",
    "Are you feeling alright?",
    "How is everything?",
    "Are you okay right now?",
    "Everything good with you?",
)
CHECKIN_SLEEPY = ("I am a little sleepy.", "I feel tired today.", "A bit drowsy, honestly.")
CHECKIN_HUNGRY = ("I am hungry right now.", "My stomach is empty.", "I could use some food.")
CHECKIN_CURIOUS = ("I feel curious today.", "I want to look around.", "I am curious about things.")
CHECKIN_OKAY = ("I am doing okay.", "I am fine, thank you.", "Pretty good, thanks.", "All good here.")

# Block 1 varied target pools (canonical form first, then 3-5 natural variants).
TARGETS: Dict[str, Tuple[str, ...]] = {
    "hunger_yes": ("Yes, I am hungry.", "I feel hungry right now.", "Yes, I want food.", "I am hungry right now.", "My belly is empty."),
    "hunger_no": ("No, I am not hungry.", "I do not feel hungry.", "No, I am full enough.", "I am not hungry right now.", "No, I do not want food."),
    "fatigue_yes": ("Yes, I am tired.", "I feel sleepy right now.", "Yes, I need rest.", "I am tired right now.", "I could use some sleep."),
    "fatigue_no": ("No, I am not tired.", "I do not feel tired.", "No, I am wide awake.", "I am not sleepy.", "No, I feel rested."),
    "visual": ("I see a {c} {s}.", "There is a {c} {s} here.", "I see a {c} {s} in front of me.", "A {c} {s} is right there.", "I can see a {c} {s}."),
    "visual_empty": ("I see nothing.", "There are no shapes here.", "I do not see anything.", "Nothing is visible to me.", "The space around me is empty."),
    "yn_yes": ("Yes, I see a {c} {s}.", "Yes, there is a {c} {s}.", "I can see a {c} {s}.", "Yes, a {c} {s} is nearby."),
    "yn_no": ("No, I do not see a {c} {s}.", "No, there is no {c} {s} here.", "I do not see any {c} {s}.", "No {c} {s} is visible to me."),
    "ref_near": ("Yes, it is near me.", "It is close to me.", "Yes, it is right next to me.", "It is very close to me."),
    "ref_far": ("No, it is far away.", "It is not near me.", "No, it is far from me.", "It is quite far away."),
    "ref_empty": ("I see nothing nearby.", "There is nothing near me.", "I do not see anything close."),
    "action": ("I tried to {v} it.", "I just tried to {v} it.", "I attempted to {v} it.", "My last action was to {v} it."),
    "action_none": ("I have not acted yet.", "I have not done anything yet.", "I am not doing anything right now."),
    "outcome_ok": ("Yes, that worked.", "It worked.", "Yes, it succeeded.", "That worked fine."),
    "outcome_bad": ("No, it did not work.", "It failed.", "No, that did not work.", "It did not go well."),
    "outcome_none": ("Nothing happened yet.", "I have not tried anything yet.", "Nothing has happened yet."),
    "mem_pos": ("Yes, I ate a {c} {s} and it worked.", "I remember eating a {c} {s}, and it helped.", "Yes, eating a {c} {s} worked for me."),
    "mem_neg": ("No, it did not work.", "I ate a {c} {s}, but it did not help.", "No, that did not work."),
    "mem_none": ("No, I do not remember.", "I do not remember anything like that.", "No, I have no memory of that."),
    "social": ("Hello there!", "Hi! How are you?", "Hello! Nice to see you.", "Hey, good to see you!"),
}

# Block 2 answer pools.
CURIOUS_YES = ("Yes, I feel curious.", "I am curious right now.", "Yes, I want to explore.", "I feel quite curious today.")
CURIOUS_NO = ("No, I am not curious.", "I do not feel curious right now.", "No, I feel calm.")
ENERGY_HIGH = ("I feel energetic.", "Yes, I have plenty of energy.", "I feel strong right now.", "My energy is high.")
ENERGY_LOW = ("I feel low on energy.", "No, I am running low on energy.", "I feel a bit drained.", "My energy is low.")
COUNT_ANSWERS: Dict[int, Tuple[str, ...]] = {
    0: ("I do not see any shapes.", "There are no shapes here.", "I see zero shapes.", "None at all."),
    1: ("Just one shape.", "I see one shape.", "There is one shape here."),
    2: ("I see two shapes.", "There are two shapes here.", "Two shapes are visible."),
    3: ("There are three shapes here.", "I see three shapes.", "I count three shapes."),
}
NEAREST_ANSWERS = ("The {c} {s} is closest.", "The {c} {s} is nearest to me.", "The closest one is the {c} {s}.")
FARTHEST_ANSWERS = ("The {c} {s} is farthest away.", "The farthest one is the {c} {s}.", "The {c} {s} is the farthest.")
ATTR_COLOR_ANSWERS = ("The {s} is {c}.", "It is a {c} {s}.", "That one is {c}.")
ATTR_SHAPE_ANSWERS = ("The {c} thing is a {s}.", "It is a {s}.", "That is a {s}.")
ATTR_ABSENT_ANSWERS = ("I do not see a {c} {s}.", "Nothing here is a {c} {s}.", "No, there is no {c} {s} here.", "Nothing here is {c}.")
ATTR_ABSENT_SHAPE_ANSWERS = ("I do not see a {s}.", "There is no {s} here.", "I do not see any {s}.")
TOUCH_YES = ("Yes, the hand is touching me.", "I feel the hand on me.", "Yes, there is contact.")
TOUCH_NO = ("No, I do not feel any touch.", "No hand is touching me.", "No, nothing is touching me.")
POINT_YES = ("Yes, the hand is pointing.", "Yes, someone is pointing at a shape.")
POINT_AT = ("The hand points at the {c} {s}.", "It is pointing at the {c} {s}.")
POINT_NO = ("No, nobody is pointing.", "The hand is not pointing.")
HAND_NEAR = ("Yes, the hand is close to me.", "The caretaker is near me.", "Yes, a hand is close by.")
HAND_FAR = ("The caretaker is far away.", "No, the hand is not near me.", "The hand is far from me.")
HAND_ABSENT = ("I do not see the caretaker.", "There is no hand here.", "No caretaker is visible.")
HAND_PRESENT = ("Yes, the caretaker is here.", "I can see the hand.", "Yes, there is a hand nearby.")
CAUSE_APPROACH = ("I wanted to get closer to it.", "To reach the thing nearby.", "I was trying to explore.")
CAUSE_EAT_HUNGRY = ("Because I was hungry.", "My belly was empty.", "I wanted food.")
CAUSE_EAT_NOT = ("I just wanted to try it.", "I was curious about it.")
MEM_HELPED = ("Yes, eating the {c} {s} helped my hunger.", "Yes, the {c} {s} helped me.", "Eating the {c} {s} worked.")
MEM_NOT_HELP = ("No, nothing has helped yet.", "Not yet, I am still hungry.", "No, I am still hungry.")
EAT_FAILED_YES = ("Yes, it failed.", "Yes, eating did not work.", "It did not go well.")
EAT_FAILED_NO = ("No, it worked.", "No, eating worked fine.")
EAT_UNKNOWN = ("I have not eaten yet.", "I have no memory of eating.")

BLOCK_FRACTIONS: Tuple[Tuple[str, float], ...] = (
    ("Block1", 0.48),
    ("Block2", 0.22),
    ("Block3", 0.14),
    ("Block4", 0.08),
    ("Block5", 0.08),
)


@dataclass
class RepairedExample:
    block: str
    category: str
    observation: Observation
    context_text: str
    question: str
    target: str
    explicit_memories: Tuple[Engram, ...]
    is_sensory_grounded: bool
    yn_present: Optional[bool] = None
    target_cue: Optional[Tuple[int, int]] = None  # (shape_idx, color_idx)


# ---------------------------------------------------------------------------
# Zero-leakage verification (runs BEFORE any training step)
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    # Identical to prompts.normalize_question: lowercase, strip, collapse ws.
    return open_prompts.normalize_question(text)


def _digest(strings: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(strings)).encode("utf-8")).hexdigest()[:16]


def _held_out_forbidden_set() -> frozenset:
    """HELD_OUT_PARAPHRASES (templates expanded over all 16 cue combos) plus the
    two runtime f-string questions from battery.py's Exp E expanded over
    HELD_OUT_CUES."""
    forbidden: set = set()
    for values in HELD_OUT_PARAPHRASES.values():
        for p in values:
            if "{color}" in p or "{shape}" in p:
                for color in ColorType:
                    for shape in ShapeType:
                        forbidden.add(_norm(p.format(color=color.value, shape=shape.value)))
            else:
                forbidden.add(_norm(p))
    for shape, color in HELD_OUT_CUES:
        forbidden.add(_norm(f"Do you see a {color.value} {shape.value}?"))
        forbidden.add(_norm(f"Have you eaten a {color.value} {shape.value}?"))
    return frozenset(forbidden)


def _context_caretaker_questions(context_text: str) -> List[str]:
    out: List[str] = []
    for line in context_text.splitlines():
        if line.startswith("Caretaker: "):
            out.append(line[len("Caretaker: "):])
    return out


def _assert_zero_leakage(examples: Sequence[RepairedExample]) -> None:
    """Programmatic zero-leakage gate. Raises BEFORE training on any violation.

    Blind-set failures report count + sha256 ONLY -- blind strings are never
    printed or embedded in the raised message. Non-blind sources (held-out
    paraphrases, open split) may be named literally.
    """
    held_out = _held_out_forbidden_set()
    open_set = frozenset(_norm(q) for q in open_prompts.all_question_strings())
    blind_set = frozenset(_norm(q) for q in blind_prompts.all_blind_question_strings())

    own_questions: List[str] = []
    held_cue_pairs = set(HELD_OUT_CUES)
    dev_cue_set = set(DEV_CUES)

    for ex in examples:
        own_questions.append(_norm(ex.question))
        own_questions.extend(_norm(q) for q in _context_caretaker_questions(ex.context_text))
        # Privileged tokens must never appear in any prompt-side text.
        blob = " ".join([ex.question, ex.target, ex.context_text]).lower()
        for tok in PRIVILEGED_TOKENS:
            if tok in blob:
                raise AssertionError(
                    f"Privileged token {tok!r} leaked into prompt-side text (block={ex.block}, category={ex.category})"
                )
        # Entities must be DEV cues with non-privileged placeholders only.
        for ent in ex.observation.perceived_entities:
            if (ent.shape, ent.color) not in dev_cue_set:
                raise AssertionError(f"Non-DEV cue {(ent.shape, ent.color)} in training entity")
            if (ent.shape, ent.color) in held_cue_pairs:
                raise AssertionError(f"Held-out cue {(ent.shape, ent.color)} leaked into training entity")
            if ent.entity_type != EntityType.TOY or ent.is_edible is not False:
                raise AssertionError("Privileged entity placeholder leaked into training observation")
        for mem in ex.explicit_memories:
            pf = mem.content.perceptual_features
            s_enum = list(ShapeType)[max(range(4), key=lambda i: pf[i])]
            c_enum = list(ColorType)[max(range(4), key=lambda i: pf[4 + i])]
            if (s_enum, c_enum) in held_cue_pairs or (s_enum, c_enum) not in dev_cue_set:
                raise AssertionError(f"Non-DEV/held-out cue {(s_enum, c_enum)} leaked into training engram")

    own_set = frozenset(own_questions)
    inter_held = own_set & held_out
    if inter_held:
        # Non-blind source: safe to name the mismatching strings.
        raise AssertionError(
            f"Zero-leakage violated: {len(inter_held)} normalized questions match HELD_OUT_PARAPHRASES/"
            f"runtime f-strings (non-blind source): {sorted(inter_held)[:5]}"
        )
    inter_open = own_set & open_set
    if inter_open:
        # Open split is non-blind (checked into the repo), but report digest too.
        raise AssertionError(
            f"Zero-leakage violated: {len(inter_open)} normalized questions match the open split "
            f"(prompts.py, non-blind): {sorted(inter_open)[:5]} (sha256={_digest(inter_open)})"
        )
    inter_blind = own_set & blind_set
    if inter_blind:
        # BLIND SET: never print the strings; count + sha256 only.
        raise AssertionError(
            f"Zero-leakage violated: {len(inter_blind)} normalized questions collide with the frozen "
            f"BLIND set (sha256={_digest(inter_blind)}). Blind strings are never printed."
        )


# ---------------------------------------------------------------------------
# Scene / observation helpers (reuse train_candidate's leak-free builders)
# ---------------------------------------------------------------------------

def _tick(i: int) -> int:
    # DEV_SEEDS drive episode ticks; HELD_OUT_SEEDS are never touched.
    return 1 + (DEV_SEEDS[i % len(DEV_SEEDS)] % 380)


def _scene(
    rng: random.Random,
    i: int,
    max_n: int = 3,
    allow_empty: bool = True,
    empty_p: float = 0.12,
) -> Tuple[List[PerceivedEntity], Optional[PerceivedEntity]]:
    if allow_empty and rng.random() < empty_p:
        return [], None
    n = rng.randint(1, max_n)
    cues = rng.sample(list(DEV_CUES), k=min(n, len(DEV_CUES)))
    dists = sorted(rng.uniform(0.25, 4.5) for _ in range(n))
    ents = [
        _make_perceived(f"obj_{j}", s, c, d, rng.uniform(-2.8, 2.8))
        for j, ((s, c), d) in enumerate(zip(cues, dists))
    ]
    nearest = min(ents, key=lambda e: e.distance)
    rng.shuffle(ents)  # slot 0 is NOT always nearest
    return ents, nearest


def _obs(
    rng: random.Random,
    i: int,
    ents: List[PerceivedEntity],
    body: BodyState,
    ws: Optional[WorkingInteractionState] = None,
) -> Observation:
    return Observation(
        tick=_tick(i),
        body_state=body,
        perceived_entities=ents,
        working_state=ws if ws is not None else _random_working_state(rng),
        caretaker=_random_caretaker(rng, len(ents)),
    )


def _shape_color_idx() -> Tuple[Dict[ShapeType, int], Dict[ColorType, int]]:
    return {s: i for i, s in enumerate(ShapeType)}, {c: i for i, c in enumerate(ColorType)}


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------

def _block1(rng: random.Random, count: int, seed: int) -> List[RepairedExample]:
    """Core A-E grounding: 65% paired counterfactuals + multi-turn topic switches
    from train_candidate.build_dev_dataset + 35% natural phrasing diversity."""
    n_cf = int(round(count * 0.65))
    n_chains = max(160, min(360, count // 10))
    n_div = max(0, count - n_cf - n_chains)
    cf_pool = build_dev_dataset(seed=seed, n_examples=5000)
    multi_items = [ex for ex in cf_pool if ex.category.startswith("mix_t") or ex.category == "mid_convo_flip"]
    core_items = [ex for ex in cf_pool if not (ex.category.startswith("mix_t") or ex.category == "mid_convo_flip")]
    # Keep multi-turn topic-switching chains intact (up to 45% of n_cf) and
    # sample evenly across core paired counterfactuals for the remainder.
    multi_cap = min(len(multi_items), int(round(n_cf * 0.45)))
    multi_sel = multi_items[:multi_cap]
    core_need = max(0, n_cf - len(multi_sel))
    if len(core_items) > core_need:
        step = len(core_items) / float(core_need)
        core_sel = [core_items[int(j * step)] for j in range(core_need)]
    else:
        core_sel = core_items
    cf_sel = core_sel + multi_sel
    out: List[RepairedExample] = [
        RepairedExample(
            block="Block1",
            category=ex.category,
            observation=ex.observation,
            context_text=ex.context_text,
            question=ex.question,
            target=ex.target,
            explicit_memories=ex.explicit_memories,
            is_sensory_grounded=True,
            yn_present=ex.yn_present,
            target_cue=ex.target_cue,
        )
        for ex in cf_sel[:n_cf]
    ]
    shape_to_idx, color_to_idx = _shape_color_idx()
    categories = ["hunger", "fatigue", "visual", "visual_yesno", "referent", "action", "outcome", "memory", "social"]
    hunger_extra = (
        "How hungry are you inside?",
        "How famished do you feel right now?",
        "Are you craving any food right now?",
        "Does your belly want food?",
    )
    fatigue_extra = (
        "How exhausted do you feel?",
        "How sleepy are you feeling?",
        "Are you worn out right now?",
        "Do you need to rest your eyes?",
    )
    for i in range(n_div):
        cat = categories[i % len(categories)]
        body = _sample_body(rng, hungry=rng.random() < 0.5, tired=rng.random() < 0.35)
        ents, nearest = _scene(rng, i, max_n=3)
        ws = _random_working_state(rng)
        obs = _obs(rng, i, ents, body, ws)
        mems: Tuple[Engram, ...] = ()
        yn: Optional[bool] = None
        cue: Optional[Tuple[int, int]] = None
        context = ""
        if rng.random() < 0.50:
            n_prior = rng.choice([2, 2, 3, 3, 4, 4])
            pool_cats = ["hunger", "fatigue", "visual", "referent", "social"]
            ctx_parts: List[str] = []
            for p_idx in range(n_prior):
                avail = [c for c in pool_cats if c != cat] if p_idx == n_prior - 1 else pool_cats
                pcat = rng.choice(avail)
                if pcat == "hunger":
                    pq = rng.choice(DEV_PHRASINGS["hunger"])
                    pa = rng.choice(TARGETS["hunger_yes" if body.hunger >= 0.55 else "hunger_no"])
                elif pcat == "fatigue":
                    pq = rng.choice(DEV_PHRASINGS["fatigue"])
                    pa = rng.choice(TARGETS["fatigue_yes" if body.fatigue >= 0.55 else "fatigue_no"])
                elif pcat == "visual":
                    pq = rng.choice(DEV_PHRASINGS["visual"])
                    pa = rng.choice(TARGETS["visual_empty"]) if nearest is None else rng.choice(TARGETS["visual"]).format(c=nearest.color.value, s=nearest.shape.value)
                elif pcat == "referent":
                    pq = rng.choice(DEV_PHRASINGS["referent"])
                    if nearest is None:
                        pa = rng.choice(TARGETS["ref_empty"])
                    elif nearest.distance <= 1.2:
                        pa = rng.choice(TARGETS["ref_near"])
                    else:
                        pa = rng.choice(TARGETS["ref_far"])
                else:
                    pq = rng.choice(DEV_PHRASINGS["social"])
                    pa = rng.choice(TARGETS["social"])
                ctx_parts.append(f"Caretaker: {pq}\nMochi: {pa}\n")
            context = "".join(ctx_parts)

        if cat == "hunger":
            q = rng.choice(tuple(DEV_PHRASINGS["hunger"]) + hunger_extra)
            ans = rng.choice(TARGETS["hunger_yes" if body.hunger >= 0.55 else "hunger_no"])
        elif cat == "fatigue":
            q = rng.choice(tuple(DEV_PHRASINGS["fatigue"]) + fatigue_extra)
            ans = rng.choice(TARGETS["fatigue_yes" if body.fatigue >= 0.55 else "fatigue_no"])
        elif cat == "visual":
            q = rng.choice(DEV_PHRASINGS["visual"])
            if nearest is None:
                ans = rng.choice(TARGETS["visual_empty"])
            else:
                ans = rng.choice(TARGETS["visual"]).format(c=nearest.color.value, s=nearest.shape.value)
        elif cat == "visual_yesno":
            visible = {(e.shape, e.color) for e in ents}
            present = bool(visible) and rng.random() < 0.5
            if present:
                s, c = rng.choice(list(visible))
                ans = rng.choice(TARGETS["yn_yes"]).format(c=c.value, s=s.value)
            else:
                absent = [c2 for c2 in DEV_CUES if c2 not in visible] or list(DEV_CUES)
                same_dim = [c2 for c2 in absent if any(c2[0] == vs or c2[1] == vc for vs, vc in visible)]
                s, c = rng.choice(same_dim if (same_dim and rng.random() < 0.65) else absent)
                ans = rng.choice(TARGETS["yn_no"]).format(c=c.value, s=s.value)
            q = rng.choice(DEV_PHRASINGS["visual_yesno_templates"]).format(color=c.value, shape=s.value)
            yn = present
            cue = (shape_to_idx[s], color_to_idx[c])
        elif cat == "referent":
            q = rng.choice(DEV_PHRASINGS["referent"])
            if nearest is not None and rng.random() < 0.5:
                # Reinforce near (0.25..0.75) vs far (1.8..4.0) boundary across all DEV cues.
                is_near = rng.random() < 0.6
                d_val = rng.uniform(0.25, 0.75) if is_near else rng.uniform(1.80, 4.0)
                ents = [_make_perceived("obj_0", nearest.shape, nearest.color, d_val, rng.uniform(-1.5, 1.5))]
                nearest = ents[0]
                obs = _obs(rng, i, ents, body, ws)
            if nearest is None:
                ans = rng.choice(TARGETS["ref_empty"])
            elif nearest.distance <= 1.2:
                ans = rng.choice(TARGETS["ref_near"])
            else:
                ans = rng.choice(TARGETS["ref_far"])
        elif cat == "action":
            q = rng.choice(DEV_PHRASINGS["action"])
            if ws.last_action is None:
                ans = rng.choice(TARGETS["action_none"])
            else:
                ans = rng.choice(TARGETS["action"]).format(v=ws.last_action.value)
        elif cat == "outcome":
            q = rng.choice(DEV_PHRASINGS["outcome"])
            if ws.last_outcome_status is None:
                ans = rng.choice(TARGETS["outcome_none"])
            elif ws.last_outcome_status == ActionStatus.SUCCESS:
                ans = rng.choice(TARGETS["outcome_ok"])
            else:
                ans = rng.choice(TARGETS["outcome_bad"])
        elif cat == "memory":
            if rng.random() < 0.6:
                s, c = rng.choice(DEV_CUES)
                mems = (_make_eat_engram(s, c, positive=rng.random() < 0.6, tick=max(1, obs.tick - 5)),)
                pos = float(mems[0].content.outcome_delta.get("reward", 0.0)) > 0.0
                if rng.random() < 0.4:
                    match = rng.random() < 0.65 or not pos
                    qs, qc = (s, c) if match else rng.choice([c2 for c2 in DEV_CUES if c2 != (s, c)])
                    q = rng.choice(DEV_PHRASINGS["memory_cue_templates"]).format(color=qc.value, shape=qs.value)
                else:
                    q = rng.choice(DEV_PHRASINGS["memory"])
                if pos:
                    ans = rng.choice(TARGETS["mem_pos"]).format(c=c.value, s=s.value)
                else:
                    ans = rng.choice(TARGETS["mem_neg"]).format(c=c.value, s=s.value)
            else:
                if rng.random() < 0.6:
                    q = rng.choice(DEV_PHRASINGS["memory"])
                else:
                    s2, c2 = rng.choice(DEV_CUES)
                    q = rng.choice(DEV_PHRASINGS["memory_cue_templates"]).format(color=c2.value, shape=s2.value)
                ans = rng.choice(TARGETS["mem_none"])
        else:  # social
            q = rng.choice(DEV_PHRASINGS["social"])
            ans = rng.choice(TARGETS["social"])
        out.append(RepairedExample(
            block="Block1", category=cat, observation=obs, context_text=context,
            question=q, target=ans, explicit_memories=mems,
            is_sensory_grounded=True, yn_present=yn, target_cue=cue,
        ))
    # Explicit 2-to-5-turn topic-switching chains ending equally across fatigue/referent/visual/hunger
    # (DEV_PHRASINGS + DEV_CUES only) so prior referent/visual turns never bleed into new questions.
    for j in range(n_chains):
        end_cat = ("fatigue", "referent", "visual", "hunger")[j % 4]
        body = _sample_body(rng, hungry=rng.random() < 0.5, tired=rng.random() < 0.4)
        ents, nearest = _scene(rng, j + 500, max_n=2, allow_empty=False, empty_p=0.0)
        assert nearest is not None
        d_val = rng.uniform(0.25, 0.75) if rng.random() < 0.65 else rng.uniform(1.80, 4.0)
        ents[0] = _make_perceived("obj_0", nearest.shape, nearest.color, d_val, rng.uniform(-1.5, 1.5))
        nearest = min(ents, key=lambda e: e.distance)
        ws = _random_working_state(rng)
        obs = _obs(rng, j + 500, ents, body, ws)
        prior_pool = [c for c in ("social", "hunger", "visual", "referent", "fatigue") if c != end_cat]
        rng.shuffle(prior_pool)
        n_p = rng.choice((1, 2, 3, 4))
        chosen_priors = list(prior_pool[:n_p])
        if end_cat in ("fatigue", "hunger") and "referent" in chosen_priors and rng.random() < 0.55:
            # Put referent immediately before fatigue/hunger half the time to cure referent-tail bleed.
            chosen_priors.remove("referent")
            chosen_priors.append("referent")
        parts: List[str] = []
        for pcat in chosen_priors:
            if pcat == "hunger":
                pq = rng.choice(DEV_PHRASINGS["hunger"])
                pa = rng.choice(TARGETS["hunger_yes" if body.hunger >= 0.55 else "hunger_no"])
            elif pcat == "fatigue":
                pq = rng.choice(DEV_PHRASINGS["fatigue"])
                pa = rng.choice(TARGETS["fatigue_yes" if body.fatigue >= 0.55 else "fatigue_no"])
            elif pcat == "visual":
                pq = rng.choice(DEV_PHRASINGS["visual"])
                pa = rng.choice(TARGETS["visual"]).format(c=nearest.color.value, s=nearest.shape.value)
            elif pcat == "referent":
                pq = rng.choice(DEV_PHRASINGS["referent"])
                pa = rng.choice(TARGETS["ref_near" if nearest.distance <= 1.2 else "ref_far"])
            else:
                pq = rng.choice(DEV_PHRASINGS["social"])
                pa = rng.choice(TARGETS["social"])
            parts.append(f"Caretaker: {pq}\nMochi: {pa}\n")
        if end_cat == "fatigue":
            q = rng.choice(DEV_PHRASINGS["fatigue"])
            ans = rng.choice(TARGETS["fatigue_yes" if body.fatigue >= 0.55 else "fatigue_no"])
        elif end_cat == "referent":
            q = rng.choice(DEV_PHRASINGS["referent"])
            ans = rng.choice(TARGETS["ref_near" if nearest.distance <= 1.2 else "ref_far"])
        elif end_cat == "visual":
            q = rng.choice(DEV_PHRASINGS["visual"])
            ans = rng.choice(TARGETS["visual"]).format(c=nearest.color.value, s=nearest.shape.value)
        else:
            q = rng.choice(DEV_PHRASINGS["hunger"])
            ans = rng.choice(TARGETS["hunger_yes" if body.hunger >= 0.55 else "hunger_no"])
        out.append(RepairedExample(
            block="Block1", category=f"chain_{end_cat}", observation=obs, context_text="".join(parts),
            question=q, target=ans, explicit_memories=(), is_sensory_grounded=True,
        ))
    return out


def _block2(rng: random.Random, count: int, seed: int) -> List[RepairedExample]:
    """Extended grounded organism queries over 0..3 DEV_CUES entities (grounded=True)."""
    shape_to_idx, color_to_idx = _shape_color_idx()
    subcats = ["curiosity", "energy", "entity_count", "nearest_farthest", "attribute_lookup",
               "caretaker_state", "action_cause_memory"]
    weights = [0.12, 0.12, 0.20, 0.16, 0.20, 0.10, 0.10]
    out: List[RepairedExample] = []
    for i in range(count):
        sub = rng.choices(subcats, weights=weights, k=1)[0]
        body = _sample_body(rng, hungry=rng.random() < 0.5, tired=rng.random() < 0.35)
        if sub == "caretaker_state":
            ents, _ = _scene(rng, i, max_n=2, allow_empty=False, empty_p=0.0)
        else:
            ents, _ = _scene(rng, i, max_n=3)
        ws = _random_working_state(rng)
        obs = _obs(rng, i, ents, body, ws)
        mems: Tuple[Engram, ...] = ()
        yn: Optional[bool] = None
        cue: Optional[Tuple[int, int]] = None
        cat = sub

        if sub == "curiosity":
            q = rng.choice(BLOCK2_QUESTIONS["curiosity"])
            ans = rng.choice(CURIOUS_YES if body.curiosity >= 0.55 else CURIOUS_NO)
        elif sub == "energy":
            q = rng.choice(BLOCK2_QUESTIONS["energy"])
            ans = rng.choice(ENERGY_HIGH if body.energy >= 0.55 else ENERGY_LOW)
        elif sub == "entity_count":
            q = rng.choice(BLOCK2_QUESTIONS["entity_count"])
            ans = rng.choice(COUNT_ANSWERS[len(ents)])
        elif sub == "nearest_farthest":
            if len(ents) < 2:
                ents, _ = _scene(rng, i + 1, max_n=3, allow_empty=False, empty_p=0.0)
                obs = _obs(rng, i + 1, ents, body, ws)
            ordered = sorted(ents, key=lambda e: e.distance)
            near_e, far_e = ordered[0], ordered[-1]
            if rng.random() < 0.5:
                q = rng.choice(BLOCK2_QUESTIONS["nearest_farthest"][:2])
                ans = rng.choice(NEAREST_ANSWERS).format(c=near_e.color.value, s=near_e.shape.value)
            else:
                q = rng.choice(BLOCK2_QUESTIONS["nearest_farthest"][2:])
                ans = rng.choice(FARTHEST_ANSWERS).format(c=far_e.color.value, s=far_e.shape.value)
        elif sub == "attribute_lookup":
            if len(ents) < 2:
                ents, _ = _scene(rng, i + 2, max_n=3, allow_empty=False, empty_p=0.0)
                obs = _obs(rng, i + 2, ents, body, ws)
            visible = {(e.shape, e.color) for e in ents}
            kind = rng.random()
            if kind < 0.35:  # color of a present shape
                e = rng.choice(ents)
                q = rng.choice(BLOCK2_QUESTIONS["attribute_color_of_shape"]).format(s=e.shape.value)
                ans = rng.choice(ATTR_COLOR_ANSWERS).format(s=e.shape.value, c=e.color.value)
                yn = True
                cue = (shape_to_idx[e.shape], color_to_idx[e.color])
            elif kind < 0.65:  # shape of a present color
                e = rng.choice(ents)
                q = rng.choice(BLOCK2_QUESTIONS["attribute_shape_of_color"]).format(c=e.color.value)
                ans = rng.choice(ATTR_SHAPE_ANSWERS).format(c=e.color.value, s=e.shape.value)
                yn = True
                cue = (shape_to_idx[e.shape], color_to_idx[e.color])
            elif kind < 0.85:  # absent (shape, color) DEV combo -> "I do not see ..."
                absent = [c2 for c2 in DEV_CUES if c2 not in visible] or list(DEV_CUES)
                s, c = rng.choice(absent)
                q = rng.choice(BLOCK2_QUESTIONS["attribute_absent_cue"]).format(c=c.value, s=s.value)
                ans = rng.choice(ATTR_ABSENT_ANSWERS).format(c=c.value, s=s.value)
                yn = False
                cue = (shape_to_idx[s], color_to_idx[c])
            else:  # absent shape only
                present_shapes = {e.shape for e in ents}
                absent_s = [s for s in ShapeType if s not in present_shapes] or [ShapeType.CIRCLE]
                s = rng.choice(absent_s)
                q = rng.choice(BLOCK2_QUESTIONS["attribute_absent_shape"]).format(s=s.value)
                ans = rng.choice(ATTR_ABSENT_SHAPE_ANSWERS).format(s=s.value)
                yn = False
            cat = "attribute_lookup"
        elif sub == "caretaker_state":
            ct = obs.caretaker
            kind = rng.random()
            if kind < 0.30:
                q = rng.choice(BLOCK2_QUESTIONS["caretaker_touch"])
                touched = ct.present and ct.gesture_type == CaretakerGesture.TOUCH and ct.touch_contact > 0.0
                ans = rng.choice(TOUCH_YES if touched else TOUCH_NO)
            elif kind < 0.55:
                q = rng.choice(BLOCK2_QUESTIONS["caretaker_pointing"])
                pointing = ct.present and ct.gesture_type == CaretakerGesture.POINT
                if pointing and 0 <= ct.pointed_entity_slot < len(ents):
                    pe = ents[ct.pointed_entity_slot]
                    ans = rng.choice(POINT_AT).format(c=pe.color.value, s=pe.shape.value)
                else:
                    ans = rng.choice(POINT_YES if pointing else POINT_NO)
            elif kind < 0.80:
                q = rng.choice(BLOCK2_QUESTIONS["caretaker_near"])
                if not ct.present:
                    ans = rng.choice(HAND_ABSENT)
                elif ct.distance <= 2.5:
                    ans = rng.choice(HAND_NEAR)
                else:
                    ans = rng.choice(HAND_FAR)
            else:
                q = rng.choice(BLOCK2_QUESTIONS["caretaker_present"])
                ans = rng.choice(HAND_PRESENT if ct.present else HAND_ABSENT)
            cat = "caretaker_state"
        else:  # action_cause_memory
            q = rng.choice(BLOCK2_QUESTIONS["action_cause"] + BLOCK2_QUESTIONS["action_cause_memory"])
            if rng.random() < 0.5:
                s, c = rng.choice(DEV_CUES)
                mems = (_make_eat_engram(s, c, positive=rng.random() < 0.55, tick=max(1, obs.tick - 5)),)
            pos_mem = any(float(m.content.outcome_delta.get("reward", 0.0)) > 0.0 for m in mems)
            neg_mem = any(float(m.content.outcome_delta.get("reward", 0.0)) <= 0.0 for m in mems)
            mc = None
            if mems:
                pf = mems[0].content.perceptual_features
                mc = (list(ShapeType)[max(range(4), key=lambda k: pf[k])],
                      list(ColorType)[max(range(4), key=lambda k: pf[4 + k])])
            if "hunger" in q or "meal" in q:
                if pos_mem and mc is not None:
                    ans = rng.choice(MEM_HELPED).format(c=mc[1].value, s=mc[0].value)
                else:
                    ans = rng.choice(MEM_NOT_HELP)
            elif "fail" in q:
                if neg_mem:
                    ans = rng.choice(EAT_FAILED_YES)
                elif pos_mem:
                    ans = rng.choice(EAT_FAILED_NO)
                else:
                    ans = rng.choice(EAT_UNKNOWN)
            elif "last try" in q:
                if ws.last_outcome_status is None:
                    ans = rng.choice(TARGETS["outcome_none"])
                elif ws.last_outcome_status == ActionStatus.SUCCESS:
                    ans = rng.choice(TARGETS["outcome_ok"])
                else:
                    ans = rng.choice(TARGETS["outcome_bad"])
            elif "eat it" in q:
                ans = rng.choice(CAUSE_EAT_HUNGRY if body.hunger >= 0.55 else CAUSE_EAT_NOT)
            else:  # why approach / move toward
                ans = rng.choice(CAUSE_APPROACH)
            cat = "action_cause_memory"
        out.append(RepairedExample(
            block="Block2", category=cat, observation=obs, context_text="",
            question=q, target=ans, explicit_memories=mems,
            is_sensory_grounded=True, yn_present=yn, target_cue=cue,
        ))
    return out


def _block3(rng: random.Random, count: int, seed: int) -> List[RepairedExample]:
    """Out-of-domain epistemic humility (is_sensory_grounded=False) inside
    realistic non-empty hungry/tired scenes."""
    assert len(OOD_QUESTIONS) >= 65, "Block 3 requires >= 65 diverse OOD prompts"
    out: List[RepairedExample] = []
    for i in range(count):
        ents, _ = _scene(rng, i, max_n=3, allow_empty=False, empty_p=0.0)
        body = _sample_body(rng, hungry=rng.random() < 0.6, tired=rng.random() < 0.5)
        if body.hunger < 0.62 and body.fatigue < 0.68:
            # Guarantee the scene really is hungry and/or tired.
            if rng.random() < 0.5:
                body = BodyState(energy=body.energy, hunger=max(body.hunger, 0.62), fatigue=body.fatigue, curiosity=body.curiosity)
            else:
                body = BodyState(energy=body.energy, hunger=body.hunger, fatigue=max(body.fatigue, 0.68), curiosity=body.curiosity)
        obs = _obs(rng, i, ents, body, _random_working_state(rng))
        q = OOD_QUESTIONS[i % len(OOD_QUESTIONS)]
        out.append(RepairedExample(
            block="Block3", category="ood_unanswerable", observation=obs, context_text="",
            question=q, target=rng.choice(UNCERTAINTY_ANSWERS), explicit_memories=(),
            is_sensory_grounded=False,
        ))
    return out


def _grounded_turn(
    rng: random.Random,
    obs: Observation,
    nearest: Optional[PerceivedEntity],
) -> Tuple[str, str]:
    """One prior grounded caretaker->Mochi turn using DEV phrasings only."""
    body = obs.body_state
    cat = rng.choice(["hunger", "visual", "outcome", "social"])
    if cat == "hunger":
        q = rng.choice(DEV_PHRASINGS["hunger"])
        a = rng.choice(TARGETS["hunger_yes" if body.hunger >= 0.55 else "hunger_no"])
    elif cat == "visual":
        q = rng.choice(DEV_PHRASINGS["visual"])
        a = (rng.choice(TARGETS["visual"]).format(c=nearest.color.value, s=nearest.shape.value)
             if nearest is not None else rng.choice(TARGETS["visual_empty"]))
    elif cat == "outcome":
        q = rng.choice(DEV_PHRASINGS["outcome"])
        ws = obs.working_state
        if ws.last_outcome_status is None:
            a = rng.choice(TARGETS["outcome_none"])
        elif ws.last_outcome_status == ActionStatus.SUCCESS:
            a = rng.choice(TARGETS["outcome_ok"])
        else:
            a = rng.choice(TARGETS["outcome_bad"])
    else:
        q = rng.choice(DEV_PHRASINGS["social"])
        a = rng.choice(TARGETS["social"])
    return q, a


def _block4(rng: random.Random, count: int, seed: int) -> List[RepairedExample]:
    """Half standalone ambiguous clarification (grounded=False), half in-context
    multi-turn follow-ups (grounded=True), incl. distractor recovery."""
    out: List[RepairedExample] = []
    n_standalone = count // 2
    for i in range(count):
        body = _sample_body(rng, hungry=rng.random() < 0.5, tired=rng.random() < 0.35)
        ents, nearest = _scene(rng, i, max_n=3)
        ws = _random_working_state(rng)
        obs = _obs(rng, i, ents, body, ws)
        if i < n_standalone:
            q = CLARIFY_PROMPTS[i % len(CLARIFY_PROMPTS)]
            out.append(RepairedExample(
                block="Block4", category="clarify_standalone", observation=obs, context_text="",
                question=q, target=rng.choice(CLARIFY_ANSWERS), explicit_memories=(),
                is_sensory_grounded=False,
            ))
            continue
        # In-context multi-turn follow-up (2-4 turns incl. the final question).
        n_prior = rng.randint(1, 3)
        parts: List[str] = []
        last_q, last_a = "", ""
        for t in range(n_prior):
            if t > 0 and rng.random() < 0.22:
                # Distractor recovery: an OOD trivia turn answered with uncertainty.
                oq = rng.choice(OOD_QUESTIONS)
                parts.append(f"Caretaker: {oq}\nMochi: {rng.choice(UNCERTAINTY_ANSWERS)}\n")
                last_q, last_a = oq, ""
            else:
                last_q, last_a = _grounded_turn(rng, obs, nearest)
                parts.append(f"Caretaker: {last_q}\nMochi: {last_a}\n")
        # Final follow-up question (DEV-only phrasing, disjoint from open/blind).
        if last_a and "hungry" in last_a.lower():
            q = rng.choice(["Why is that?", "How come is that?", "Why though?"])
            ans = rng.choice(FOLLOWUP_WHY_HUNGRY)
        elif last_a and ("worked" in last_a.lower() or "succeeded" in last_a.lower()):
            q = rng.choice(["Why is that?", "How come so?"])
            ans = rng.choice(FOLLOWUP_WHY_SUCCESS)
        elif last_a and ("did not" in last_a.lower() or "failed" in last_a.lower()):
            q = rng.choice(["How come is that?", "Why though?", "Why is that?"])
            ans = rng.choice(FOLLOWUP_WHY_FAIL)
        elif last_a and nearest is not None and len(ents) >= 2 and "see a" in last_a.lower():
            others = [e for e in ents if (e.shape, e.color) != (nearest.shape, nearest.color)]
            if others:
                o = rng.choice(others)
                q = rng.choice(["And the second one?", "What about the other shape?", "And that one?"])
                ans = rng.choice(FOLLOWUP_SECOND).format(c=o.color.value, s=o.shape.value)
            else:
                q, ans = _grounded_turn(rng, obs, nearest)
        else:
            # Fresh grounded question after the context (recovery turn).
            q, ans = _grounded_turn(rng, obs, nearest)
        out.append(RepairedExample(
            block="Block4", category="followup_multiturn", observation=obs,
            context_text="".join(parts), question=q, target=ans, explicit_memories=(),
            is_sensory_grounded=True,
        ))
    return out


def _block5(rng: random.Random, count: int, seed: int) -> List[RepairedExample]:
    """Informal social & state-consistent check-ins."""
    out: List[RepairedExample] = []
    n_greet = count // 2
    for i in range(count):
        body = _sample_body(rng, hungry=rng.random() < 0.5, tired=rng.random() < 0.4)
        ents, _ = _scene(rng, i, max_n=3)
        obs = _obs(rng, i, ents, body, _random_working_state(rng))
        if i < n_greet:
            q = GREETING_PROMPTS[i % len(GREETING_PROMPTS)]
            out.append(RepairedExample(
                block="Block5", category="greeting_praise", observation=obs, context_text="",
                question=q, target=rng.choice(GREETING_ANSWERS), explicit_memories=(),
                is_sensory_grounded=False,
            ))
        else:
            q = rng.choice(CHECKIN_QUESTIONS)
            if body.fatigue > 0.65:
                ans = rng.choice(CHECKIN_SLEEPY)
            elif body.hunger > 0.65:
                ans = rng.choice(CHECKIN_HUNGRY)
            elif body.curiosity > 0.70:
                ans = rng.choice(CHECKIN_CURIOUS)
            else:
                ans = rng.choice(CHECKIN_OKAY)
            out.append(RepairedExample(
                block="Block5", category="state_checkin", observation=obs, context_text="",
                question=q, target=ans, explicit_memories=(),
                is_sensory_grounded=True,
            ))
    return out


def _block_counts(n_examples: int) -> Dict[str, int]:
    """Largest-remainder allocation of n_examples over BLOCK_FRACTIONS."""
    raw = {name: n_examples * frac for name, frac in BLOCK_FRACTIONS}
    counts = {name: int(v) for name, v in raw.items()}
    remainder = n_examples - sum(counts.values())
    by_desc = sorted(BLOCK_FRACTIONS, key=lambda kv: raw[kv[0]] - counts[kv[0]], reverse=True)
    for name, _ in by_desc:
        if remainder <= 0:
            break
        counts[name] += 1
        remainder -= 1
    return counts


def build_repaired_dataset(seed: int = 20261115, n_examples: int = 6400) -> List[RepairedExample]:
    """Build the balanced 5-block DEV-only repair dataset (default 6400 examples).

    Only DEV_SEEDS / DEV_CUES / DEV_PHRASINGS are used; perceived entities carry
    non-privileged TOY / is_edible=False placeholders. ``_assert_zero_leakage``
    runs before returning (and again before any training step in train_repaired).
    """
    rng = random.Random(seed)
    counts = _block_counts(n_examples)
    examples: List[RepairedExample] = []
    examples += _block1(rng, counts["Block1"], seed)
    examples += _block2(rng, counts["Block2"], seed)
    examples += _block3(rng, counts["Block3"], seed)
    examples += _block4(rng, counts["Block4"], seed)
    examples += _block5(rng, counts["Block5"], seed)
    rng.shuffle(examples)
    _assert_zero_leakage(examples)
    return examples


# ---------------------------------------------------------------------------
# Batch encoding (adapted from train_candidate._encode_batch: 1.5x focus weight,
# 75% color-input permutation for non-visual_yesno examples, plus grounded flags)
# ---------------------------------------------------------------------------

@dataclass
class EncodedBatch:
    embeds_pad: torch.Tensor
    mask_pad: torch.Tensor
    pos_pad: torch.Tensor
    speech_feats: torch.Tensor
    working_vecs: torch.Tensor
    mem_c: torch.Tensor
    mem_m: torch.Tensor
    b_idx: torch.Tensor
    h_idx: torch.Tensor
    labels: torch.Tensor
    tok_weights: torch.Tensor
    grounded: torch.Tensor  # [B] bool


def _encode_batch(
    brain: MochiCausalBrain,
    batch_exs: Sequence[RepairedExample],
    permute_rng: Optional[random.Random] = None,
) -> EncodedBatch:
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

    for ex in batch_exs:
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
        # Break the DEV_CUES color->shape autoregressive bigram shortcut during
        # training by uniformly substituting any {color} word immediately
        # preceding a {shape} word in the teacher-forced LM input (never changing
        # labels). Applied to all non-visual_yesno examples at 75%.
        if permute_rng is not None and ex.category != "visual_yesno":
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
            [pref_mask, torch.ones((1, t_len), dtype=pref_mask.dtype, device=brain.device)], dim=1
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

    flat_b: List[int] = []
    flat_h: List[int] = []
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
            flat_b.append(b)
            flat_h.append(start_pos + t_offset)
            flat_labels.append(tok_id)
            piece = tok.decode([tok_id]).strip().lower().strip(".,!?")
            base_w = FIRST_TOKEN_WEIGHT if batch_exs[b].is_sensory_grounded else NON_SENSORY_FIRST_TOKEN_WEIGHT
            w = base_w if (t_offset == 0 or piece in REPAIRED_FOCUS_WORDS) else 1.0
            flat_weights.append(w)

    return EncodedBatch(
        embeds_pad=embeds_pad,
        mask_pad=mask_pad,
        pos_pad=pos_pad,
        speech_feats=speech_feats,
        working_vecs=enc_batch.working_vector.to(brain.device),
        mem_c=mem_c,
        mem_m=mem_m,
        b_idx=torch.tensor(flat_b, dtype=torch.long, device=brain.device),
        h_idx=torch.tensor(flat_h, dtype=torch.long, device=brain.device),
        labels=torch.tensor(flat_labels, dtype=torch.long, device=brain.device),
        tok_weights=torch.tensor(flat_weights, dtype=torch.float32, device=brain.device),
        grounded=torch.tensor([bool(ex.is_sensory_grounded) for ex in batch_exs], dtype=torch.bool, device=brain.device),
    )


# ---------------------------------------------------------------------------
# Trainable-module configuration + adapter extraction
# ---------------------------------------------------------------------------

def _trainable_modules(shift_gate: bool) -> Tuple[str, ...]:
    if shift_gate:
        return TRAINABLE_SPEECH_MODULES + (SHIFT_GATE_MODULE,)
    return TRAINABLE_SPEECH_MODULES


def _configure_trainable_modules(
    brain: MochiCausalBrain, shift_gate: bool
) -> Tuple[List[torch.nn.Parameter], Dict[str, torch.Tensor]]:
    frozen_snap: Dict[str, torch.Tensor] = {}
    for p in brain.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout.use_text_query.fill_(True)
        brain.speech_attention_adapters.enabled.fill_(True)
        brain.speech_channel_gate.enabled.fill_(True)
        brain.speech_ground_fusion_enabled.fill_(True)
        if shift_gate:
            brain.speech_shift_gate.enabled.fill_(True)
            # Start sensory grounding open (sigmoid(1.5) ~= 0.82) so sensory
            # pathways receive clean gradients from step 1 while non-sensory
            # OOD penalties suppress the gate selectively.
            brain.speech_shift_gate[2].bias.fill_(1.5)
        brain.speech_start_head.token_ids.fill_(-1)
        brain.speech_utterance_conditioner.weight.zero_()

    for name in _trainable_modules(shift_gate):
        mod = getattr(brain, name)
        mod.requires_grad_(True)
    # speech_utterance_conditioner stays frozen & zero; speech_start_head frozen.
    brain.speech_utterance_conditioner.requires_grad_(False)
    brain.speech_start_head.requires_grad_(False)

    trainable_params: List[torch.nn.Parameter] = []
    for name, p in brain.named_parameters():
        if p.requires_grad:
            trainable_params.append(p)
        else:
            frozen_snap[name] = p.detach().cpu().clone()
    return trainable_params, frozen_snap


def _extract_speech_adapter_state(brain: MochiCausalBrain, shift_gate: bool) -> Dict[str, torch.Tensor]:
    prefixes = _trainable_modules(shift_gate)
    state: Dict[str, torch.Tensor] = {}
    for key, val in brain.state_dict().items():
        if any(key.startswith(f"{mod}.") for mod in prefixes) \
                or key.startswith("speech_utterance_conditioner.") \
                or key.startswith("speech_start_head.") \
                or key == "speech_ground_fusion_enabled":
            state[key] = val.detach().cpu().clone()
    return state


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_repaired(
    init: str = "fresh",
    shift_gate: bool = True,
    steps: int = 800,
    batch_size: int = 16,
    lr: float = 6e-4,
    seed: int = 20261115,
    n_examples: int = 6400,
    out_path: Path = REPO_ROOT / "artifacts" / "open_ended_speech" / "repaired_speech_v1.pt",
    report_path: Path = REPO_ROOT / "artifacts" / "open_ended_speech" / "repaired_speech_v1_report.json",
    eval_dev: bool = False,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)

    ckpt_path = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    brain = MochiCausalBrain(device="cpu", seed=seed)
    brain.load_bridge_checkpoint(ckpt_path)
    if init == "v2":
        brain.load_speech_adapter(V2_ADAPTER_PATH)
        print(f"[train] loaded v2 adapter from {V2_ADAPTER_PATH}", flush=True)
    elif init != "fresh":
        raise ValueError(f"Unknown --init {init!r}; expected 'fresh' or 'v2'")
    brain.eval()

    # Motor logits probe BEFORE any training step.
    motor_obs = Observation(
        tick=3,
        body_state=BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.55),
        perceived_entities=[_make_perceived("probe", ShapeType.CIRCLE, ColorType.RED, 0.8, 0.2)],
    )
    motor_batch = brain.encoder.encode([motor_obs])
    with torch.no_grad():
        motor_before = brain.forward_prefix_and_text(motor_batch)

    # Zero-leakage gate BEFORE any training step.
    examples = build_repaired_dataset(seed=seed, n_examples=n_examples)
    _assert_zero_leakage(examples)
    block_counts: Dict[str, int] = {}
    for ex in examples:
        block_counts[ex.block] = block_counts.get(ex.block, 0) + 1
    print(f"[train] built {len(examples)} leak-free DEV examples: {block_counts}", flush=True)

    trainable_params, frozen_snap = _configure_trainable_modules(brain, shift_gate=shift_gate)
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[train] shift_gate={shift_gate} trainable speech overlay params: {n_trainable:,}", flush=True)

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

        enc = _encode_batch(brain, batch_exs, permute_rng=rng)

        optimizer.zero_grad(set_to_none=True)
        hidden_all = brain.forward_speech_hidden(
            inputs_embeds=enc.embeds_pad,
            attention_mask=enc.mask_pad,
            position_ids=enc.pos_pad,
        )
        sel_hidden = hidden_all[enc.b_idx, enc.h_idx]
        sel_feats = enc.speech_feats[enc.b_idx]
        sel_work = enc.working_vecs[enc.b_idx]
        sel_mem_c = enc.mem_c[enc.b_idx]
        sel_mem_m = enc.mem_m[enc.b_idx]

        # First target token per batch item (t_offset == 0) drives the turn-level shift gate.
        first_pos: Dict[int, int] = {}
        for bv, hv in zip(enc.b_idx.tolist(), enc.h_idx.tolist()):
            if bv not in first_pos:
                first_pos[bv] = hv
        fb_t = torch.arange(len(batch_exs), dtype=torch.long, device=brain.device)
        fh_t = torch.tensor([first_pos[b] for b in range(len(batch_exs))], dtype=torch.long, device=brain.device)
        first_hidden = hidden_all[fb_t, fh_t]  # [B, d_model]

        g0_vec = torch.sigmoid(brain.speech_shift_gate(first_hidden)) if shift_gate else None
        turn_shift = g0_vec[enc.b_idx] if g0_vec is not None else None

        logits = brain.speech_logits(
            sel_hidden,
            sel_feats,
            utterances=None,
            memory_contents=sel_mem_c,
            memory_mask=sel_mem_m,
            working_vector=sel_work,
            shift_scale=turn_shift,
        )
        per_tok = F.cross_entropy(logits, enc.labels, reduction="none")
        ce_loss = (per_tok * enc.tok_weights).sum() / enc.tok_weights.sum().clamp_min(1.0)
        loss = ce_loss
        seen_first = set(first_pos.keys())

        # Referent match_stats MSE on visual_yesno + attribute_lookup examples.
        yn_b: List[int] = []
        yn_h: List[int] = []
        yn_tgt: List[float] = []
        cue_b: List[int] = []
        cue_h: List[int] = []
        cue_s: List[int] = []
        cue_c: List[int] = []
        for bv, hv in zip(enc.b_idx.tolist(), enc.h_idx.tolist()):
            if bv in seen_first and (bv in yn_b or bv in cue_b):
                continue
            ex_b = batch_exs[bv]
            if ex_b.yn_present is not None and bv not in yn_b:
                yn_b.append(bv)
                yn_h.append(hv)
                yn_tgt.append(0.80 if ex_b.yn_present else -0.35)
            if ex_b.target_cue is not None and bv not in cue_b:
                cue_b.append(bv)
                cue_h.append(hv)
                cue_s.append(ex_b.target_cue[0])
                cue_c.append(ex_b.target_cue[1])
        if yn_b:
            yb_t = torch.tensor(yn_b, dtype=torch.long, device=brain.device)
            yh_t = torch.tensor(yn_h, dtype=torch.long, device=brain.device)
            _, m_stats = brain._speech_referent_details(hidden_all[yb_t, yh_t], enc.speech_feats[yb_t])
            cos_tgt = torch.tensor(yn_tgt, dtype=m_stats.dtype, device=brain.device).unsqueeze(-1)
            loss = loss + 0.35 * F.mse_loss(m_stats[:, :1], cos_tgt)
        # Factorized InfoNCE: shape_ce + color_ce + orthogonality penalty.
        if cue_b:
            cb_t = torch.tensor(cue_b, dtype=torch.long, device=brain.device)
            ch_t = torch.tensor(cue_h, dtype=torch.long, device=brain.device)
            q_vec = F.normalize(brain.speech_referent_attention["query"](hidden_all[cb_t, ch_t]), dim=-1)
            shape_basis = torch.cat(
                [torch.eye(4, device=brain.device), torch.zeros((4, 4), device=brain.device)], dim=-1
            )
            color_basis = torch.cat(
                [torch.zeros((4, 4), device=brain.device), torch.eye(4, device=brain.device)], dim=-1
            )
            k_shapes = F.normalize(brain.speech_referent_attention["key"](shape_basis), dim=-1)
            k_colors = F.normalize(brain.speech_referent_attention["key"](color_basis), dim=-1)
            s_tgt = torch.tensor(cue_s, dtype=torch.long, device=brain.device)
            c_tgt = torch.tensor(cue_c, dtype=torch.long, device=brain.device)
            shape_ce = F.cross_entropy((q_vec @ k_shapes.T) * 6.0, s_tgt)
            color_ce = F.cross_entropy((q_vec @ k_colors.T) * 6.0, c_tgt)
            orth_pen = (k_shapes @ k_colors.T).pow(2).mean()
            loss = loss + 0.35 * (shape_ce + color_ce) + 0.25 * orth_pen

        # Residual norm across all target tokens (keeps speech_readout tame on OOD continuations),
        # paired with turn-level shift-gate supervision at t=0 (first_hidden -> all tokens).
        delta_all = brain.speech_readout[2](
            brain.speech_readout[1](brain.speech_readout[0](sel_hidden))
        )
        delta0_norm = float(delta_all.pow(2).mean().sqrt().item())
        tok_g = enc.grounded[enc.b_idx]
        if bool(tok_g.any()):
            loss = loss + 0.001 * delta_all[tok_g].pow(2).mean()
        if bool((~tok_g).any()):
            loss = loss + 0.06 * delta_all[~tok_g].pow(2).mean()

        g_sensory_mean: Optional[float] = None
        g_ood_mean: Optional[float] = None
        if shift_gate and g0_vec is not None:
            g0 = g0_vec.squeeze(-1)  # [B]
            gmask = enc.grounded[fb_t]
            if bool((~gmask).any()):
                loss = loss + 1.00 * (g0[~gmask] ** 2).mean()
            if bool(gmask.any()):
                loss = loss + 0.40 * F.relu(0.92 - g0[gmask]).pow(2).mean()
            g_sensory_mean = float(g0[gmask].mean().item()) if bool(gmask.any()) else None
            g_ood_mean = float(g0[~gmask].mean().item()) if bool((~gmask).any()) else None

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        if step % 50 == 0 or step == steps:
            n_window = 50 if step % 50 == 0 else (step % 50 or 50)
            avg_loss = running_loss / n_window
            running_loss = 0.0
            elapsed = time.perf_counter() - t0
            print(
                f"[train] step {step:4d}/{steps} | loss={avg_loss:.4f} | ce={float(ce_loss.item()):.4f} | "
                f"g_sensory={g_sensory_mean if g_sensory_mean is not None else float('nan'):.3f} | "
                f"g_ood={g_ood_mean if g_ood_mean is not None else float('nan'):.3f} | "
                f"||delta0||={delta0_norm:.3f} | {elapsed:.1f}s",
                flush=True,
            )
            loss_log.append({
                "step": step,
                "loss": round(avg_loss, 5),
                "ce": round(float(ce_loss.item()), 5),
                "g_sensory_mean": None if g_sensory_mean is None else round(g_sensory_mean, 4),
                "g_ood_mean": None if g_ood_mean is None else round(g_ood_mean, 4),
                "delta0_norm": round(delta0_norm, 4),
                "elapsed_s": round(elapsed, 2),
            })

    # Verify frozen parameters and motor logits are bit-identical.
    for name, p in brain.named_parameters():
        if name in frozen_snap:
            if not torch.equal(p.detach().cpu(), frozen_snap[name]):
                raise RuntimeError(f"Frozen parameter mutated during speech training: {name}")
    with torch.no_grad():
        motor_after = brain.forward_prefix_and_text(motor_batch)
    motor_logit_max_diff = 0.0
    for a, b in zip(motor_before, motor_after):
        diff = float((a - b).abs().max().item())
        motor_logit_max_diff = max(motor_logit_max_diff, diff)
        if diff != 0.0:
            raise RuntimeError("Motor logits changed after speech overlay training!")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    adapter_state = _extract_speech_adapter_state(brain, shift_gate=shift_gate)
    payload = {
        "model": adapter_state,
        "meta": {
            "base_checkpoint": "mvp-0.11",
            "init": init,
            "shift_gate": shift_gate,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "n_examples": len(examples),
            "block_counts": block_counts,
            "trainable_params": n_trainable,
            "motor_logit_max_diff": motor_logit_max_diff,
            "disjoint_from_held_out": True,
            "disjoint_from_open_and_blind": True,
        },
    }
    torch.save(payload, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(f"[train] saved adapter -> {out_path} (sha256={sha})", flush=True)

    dev_summary: Optional[Dict[str, Any]] = None
    if eval_dev:
        from mochi.terrarium.population import TerrariumHabitat
        from mochi.terrarium.population_session import PopulationSession
        from experiments.speech_grounding.battery import run_battery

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
        dev_res = run_battery(session=pop_sess, split="dev", include_sampling=False)
        dev_summary = dev_res["metrics"]
        print(
            f"[train] DEV all_gates_passed={dev_res['all_gates_passed']} metrics:",
            json.dumps({k: dev_summary[k] for k in sorted(dev_summary) if k.startswith("exp_") or "latency" in k}),
            flush=True,
        )

    report = {
        "out_path": str(out_path),
        "sha256": sha,
        "init": init,
        "shift_gate": shift_gate,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "n_examples": len(examples),
        "block_counts": block_counts,
        "trainable_params": n_trainable,
        "motor_logit_max_diff": motor_logit_max_diff,
        "loss_log": loss_log,
        "dev_summary": dev_summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _dry_run(seed: int, n_examples: int) -> int:
    examples = build_repaired_dataset(seed=seed, n_examples=n_examples)
    _assert_zero_leakage(examples)
    blocks: Dict[str, int] = {}
    grounded_by_block: Dict[str, Dict[str, int]] = {}
    cats: Dict[str, int] = {}
    for ex in examples:
        blocks[ex.block] = blocks.get(ex.block, 0) + 1
        g = grounded_by_block.setdefault(ex.block, {"grounded": 0, "ungrounded": 0})
        g["grounded" if ex.is_sensory_grounded else "ungrounded"] += 1
        key = f"{ex.block}:{ex.category}"
        cats[key] = cats.get(key, 0) + 1
    n = len(examples)
    print(f"[dry-run] built {n} leak-free DEV repair examples (seed={seed})")
    for name, _ in BLOCK_FRACTIONS:
        frac = blocks.get(name, 0) / max(1, n)
        print(f"[dry-run]   {name}: {blocks.get(name, 0)} ({frac:.1%}) grounded={grounded_by_block[name]['grounded']} ungrounded={grounded_by_block[name]['ungrounded']}")
    print(f"[dry-run] categories: {dict(sorted(cats.items()))}")
    q_digest = _digest([_norm(ex.question) for ex in examples])
    print(f"[dry-run] zero-leakage: OK (0 collisions vs HELD_OUT_PARAPHRASES + open split + blind set; question-set sha256={q_digest})")
    print(f"[dry-run] OOD prompts: {len(OOD_QUESTIONS)} (>=65 required: {len(OOD_QUESTIONS) >= 65}), clarify prompts: {len(CLARIFY_PROMPTS)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", choices=["fresh", "v2"], default="fresh",
                        help="fresh = train overlay from mvp-0.11 init; v2 = start from speech_grounded_v2.pt")
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--shift-gate", dest="shift_gate", action="store_true", default=True,
                      help="train speech_shift_gate (default)")
    gate.add_argument("--no-shift-gate", dest="shift_gate", action="store_false",
                      help="keep speech_shift_gate disabled")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--n-examples", type=int, default=6400)
    parser.add_argument("--out", default="artifacts/open_ended_speech/repaired_speech_v1.pt")
    parser.add_argument("--report", default="artifacts/open_ended_speech/repaired_speech_v1_report.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build & verify the leak-free dataset stats without training")
    parser.add_argument("--eval-dev", action="store_true",
                        help="Run the speech_grounding DEV battery on the trained adapter at the end")
    args = parser.parse_args()

    if args.dry_run:
        return _dry_run(seed=args.seed, n_examples=args.n_examples)

    train_repaired(
        init=args.init,
        shift_gate=args.shift_gate,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        n_examples=args.n_examples,
        out_path=Path(args.out),
        report_path=Path(args.report),
        eval_dev=args.eval_dev,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

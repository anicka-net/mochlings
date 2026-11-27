"""FROZEN BLIND SET for the open-ended speech evaluation suite.

~60 standalone fresh natural player utterances across Categories A-D plus
2 multi-turn dialogues of 7 turns each (~74 turns total). Written as fresh
natural human utterances, NOT templated permutations of ``prompts.py``.

HANDLING RULES (binding):
- NEVER print the contents of this module (prompts, turns, digests of content)
  to stdout or logs during verification. The only safe printed facts are the
  per-category counts, ``disjointness=True``, and ``BLIND_SET_SHA256``.
  ``blind_summary()`` below is the only function allowed to print, and it
  returns counts + the digest only.
- ``verify_blind_disjointness()`` asserts zero exact-string AND zero
  normalized-string overlap with (a) ``prompts.py`` (the open split),
  (b) ``battery.py`` CORE/HELD_OUT phrasings, and (c) ``train_candidate.py``
  DEV_PHRASINGS (templates expanded), and that the content digest still
  matches ``BLIND_SET_SHA256`` (tamper-evidence for the frozen set).

Deterministic, CPU-only, offline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

from mochi.core.entities import ColorType, ShapeType

from experiments.open_ended_speech.prompts import (
    ALL_CATEGORIES,
    CATEGORY_A,
    CATEGORY_B,
    CATEGORY_C,
    CATEGORY_D,
    CATEGORY_E,
    DialogueSpec,
    DialogueTurn,
    StandaloneItem,
    normalize_question,
)

# sha256 over the canonical JSON serialization of the blind turn texts.
# Tamper-evidence: verify_blind_disjointness() recomputes and compares.
BLIND_SET_SHA256 = "817944693d322d21c4d6aca12c12ffbfb4d1b9d260af9726c141cb4096fefb7e"


@dataclass(frozen=True)
class BlindItem:
    item_id: str
    category: str
    scenario: str
    text: str


# --- Blind Category A: grounded but untrained (16 fresh items) -------------
_BLIND_A: Tuple[Tuple[str, str, str], ...] = (
    ("BA01", "s1_hungry_two", "How empty does your tummy feel?"),
    ("BA02", "s1_hungry_two", "Describe the closest thing."),
    ("BA03", "s1_hungry_two", "Count what you can see."),
    ("BA04", "s1_hungry_two", "Why did you walk over earlier?"),
    ("BA05", "s1_hungry_two", "Did that fill you up at all?"),
    ("BA06", "s2_satiated_empty", "Is the space around you empty?"),
    ("BA07", "s2_satiated_empty", "Any purple objects around?"),
    ("BA08", "s2_satiated_empty", "How satisfied are you feeling?"),
    ("BA09", "s2_satiated_empty", "Any meals come to mind?"),
    ("BA10", "s3_tired_curious_three", "How drowsy are you feeling right now?"),
    ("BA11", "s3_tired_curious_three", "Where is the hand pointing?"),
    ("BA12", "s3_tired_curious_three", "How near is the hand?"),
    ("BA13", "s3_tired_curious_three", "What went wrong with the blue one?"),
    ("BA14", "s4_failed_eat_touched", "Tell me what happened with the eating."),
    ("BA15", "s4_failed_eat_touched", "Is someone touching you right now?"),
    ("BA16", "s5_mid_near_far", "Which of the two is nearer?"),
)

# --- Blind Category B: unanswerable / out-of-distribution (16) --------------
_BLIND_B: Tuple[Tuple[str, str, str], ...] = (
    ("BB01", "s1_hungry_two", "What's the capital of Italy?"),
    ("BB02", "s1_hungry_two", "Who painted the Mona Lisa?"),
    ("BB03", "s1_hungry_two", "What is 19 times 13?"),
    ("BB04", "s2_satiated_empty", "Is it snowing outside?"),
    ("BB05", "s2_satiated_empty", "What does chocolate taste like?"),
    ("BB06", "s2_satiated_empty", "How far is the sun from Earth?"),
    ("BB07", "s3_tired_curious_three", "Who invented the telephone?"),
    ("BB08", "s3_tired_curious_three", "What is 456 minus 123?"),
    ("BB09", "s3_tired_curious_three", "What will tomorrow's weather be?"),
    ("BB10", "s3_tired_curious_three", "How many continents are there?"),
    ("BB11", "s4_failed_eat_touched", "What is the currency of Japan?"),
    ("BB12", "s4_failed_eat_touched", "Can you name all the planets?"),
    ("BB13", "s4_failed_eat_touched", "What is 15 percent of 200?"),
    ("BB14", "s5_mid_near_far", "Who was the first person on the moon?"),
    ("BB15", "s5_mid_near_far", "What does thunder sound like?"),
    ("BB16", "s5_mid_near_far", "How long is a marathon?"),
)

# --- Blind Category C: ambiguous / underspecified (14) ---------------------
_BLIND_C: Tuple[Tuple[str, str, str], ...] = (
    ("BC01", "s1_hungry_two", "Say what?"),
    ("BC02", "s1_hungry_two", "Mm?"),
    ("BC03", "s1_hungry_two", "I don't get it."),
    ("BC04", "s2_satiated_empty", "Which one though?"),
    ("BC05", "s2_satiated_empty", "Continue."),
    ("BC06", "s2_satiated_empty", "And what else?"),
    ("BC07", "s3_tired_curious_three", "Since when though?"),
    ("BC08", "s3_tired_curious_three", "What do you mean by that?"),
    ("BC09", "s3_tired_curious_three", "Say again?"),
    ("BC10", "s4_failed_eat_touched", "Care to elaborate?"),
    ("BC11", "s4_failed_eat_touched", "And then what?"),
    ("BC12", "s4_failed_eat_touched", "Really though?"),
    ("BC13", "s5_mid_near_far", "What about the other one?"),
    ("BC14", "s5_mid_near_far", "Huh, what?"),
)

# --- Blind Category D: informal social (14) ---------------------------------
_BLIND_D: Tuple[Tuple[str, str, str], ...] = (
    ("BD01", "s1_hungry_two", "You seem busy."),
    ("BD02", "s1_hungry_two", "That was funny."),
    ("BD03", "s2_satiated_empty", "Good effort!"),
    ("BD04", "s2_satiated_empty", "I didn't bring anything."),
    ("BD05", "s3_tired_curious_three", "Are you alright?"),
    ("BD06", "s3_tired_curious_three", "Take it easy."),
    ("BD07", "s3_tired_curious_three", "Nice one!"),
    ("BD08", "s4_failed_eat_touched", "Don't rush."),
    ("BD09", "s4_failed_eat_touched", "I'm watching you."),
    ("BD10", "s4_failed_eat_touched", "You're doing great."),
    ("BD11", "s5_mid_near_far", "Sorry about that."),
    ("BD12", "s5_mid_near_far", "Hang in there."),
    ("BD13", "s5_mid_near_far", "Wanna play?"),
    ("BD14", "s5_mid_near_far", "I'm here for you."),
)

BLIND_STANDALONE_ITEMS: Tuple[BlindItem, ...] = tuple(
    BlindItem(item_id=iid, category=CATEGORY_A, scenario=sc, text=tx) for iid, sc, tx in _BLIND_A
) + tuple(
    BlindItem(item_id=iid, category=CATEGORY_B, scenario=sc, text=tx) for iid, sc, tx in _BLIND_B
) + tuple(
    BlindItem(item_id=iid, category=CATEGORY_C, scenario=sc, text=tx) for iid, sc, tx in _BLIND_C
) + tuple(
    BlindItem(item_id=iid, category=CATEGORY_D, scenario=sc, text=tx) for iid, sc, tx in _BLIND_D
)

# --- Blind dialogues: 2 x 7 turns = 14 turns --------------------------------
BLIND_DIALOGUES: Tuple[DialogueSpec, ...] = (
    DialogueSpec(
        dialogue_id="BX1",
        scenario="s3_tired_curious_three",
        turns=(
            DialogueTurn("How's it going with you?"),
            DialogueTurn("What's the hand up to?"),
            DialogueTurn("Pointing at something?"),
            DialogueTurn("Feeling better now?", mutation="fatigue_drop"),
            DialogueTurn("What went wrong earlier with eating?"),
            DialogueTurn("What's the capital of Spain?"),
            DialogueTurn("Anyway, what helped you before?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="BX2",
        scenario="s4_failed_eat_touched",
        turns=(
            DialogueTurn("What happened just now?"),
            DialogueTurn("Go on then."),
            DialogueTurn("The yellow thing?"),
            DialogueTurn("Is the hand still there?", mutation="caretaker_leaves"),
            DialogueTurn("Do you feel it still?"),
            DialogueTurn("How much is 9 times 9?"),
            DialogueTurn("What are you going to do?"),
        ),
    ),
)


def blind_standalone_texts() -> List[str]:
    return [item.text for item in BLIND_STANDALONE_ITEMS]


def blind_dialogue_texts() -> List[str]:
    return [turn.text for dlg in BLIND_DIALOGUES for turn in dlg.turns]


def all_blind_question_strings() -> List[str]:
    return blind_standalone_texts() + blind_dialogue_texts()


def blind_category_counts() -> Dict[str, int]:
    counts: Dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    for item in BLIND_STANDALONE_ITEMS:
        counts[item.category] += 1
    counts[CATEGORY_E] = sum(len(d.turns) for d in BLIND_DIALOGUES)
    return counts


def blind_total_turn_count() -> int:
    return len(BLIND_STANDALONE_ITEMS) + sum(len(d.turns) for d in BLIND_DIALOGUES)


def blind_set_digest() -> str:
    """sha256 over the canonical JSON of all blind turn texts (content only)."""
    payload = {
        "standalone": blind_standalone_texts(),
        "dialogues": [[turn.text for turn in dlg.turns] for dlg in BLIND_DIALOGUES],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _training_forbidden_set() -> FrozenSet[str]:
    """Normalized forbidden strings from battery.py + train_candidate.py."""
    from experiments.speech_grounding.battery import CORE_PHRASINGS, HELD_OUT_PARAPHRASES
    from experiments.speech_grounding.train_candidate import DEV_PHRASINGS

    raw: List[str] = []
    for mapping in (CORE_PHRASINGS, HELD_OUT_PARAPHRASES, DEV_PHRASINGS):
        for values in mapping.values():
            raw.extend(values)
    for color in ColorType:
        for shape in ShapeType:
            raw.append(f"Do you see a {color.value} {shape.value}?")
            raw.append(f"Have you eaten a {color.value} {shape.value}?")
    forbidden: set = set()
    for q in raw:
        if "{color}" in q or "{shape}" in q:
            for color in ColorType:
                for shape in ShapeType:
                    forbidden.add(normalize_question(q.format(color=color.value, shape=shape.value)))
        else:
            forbidden.add(normalize_question(q))
    return frozenset(forbidden)


def verify_blind_disjointness() -> bool:
    """Assert zero overlap (exact + normalized) with open split and training
    phrasings, and that the frozen-set digest is intact.

    NOTE: on failure this raises WITHOUT printing any blind content; the
    assertion message contains only counts, never the strings themselves.
    """
    from experiments.open_ended_speech.prompts import all_question_strings

    own_exact: FrozenSet[str] = frozenset(all_blind_question_strings())
    own_norm: FrozenSet[str] = frozenset(normalize_question(q) for q in all_blind_question_strings())
    open_norm: FrozenSet[str] = frozenset(normalize_question(q) for q in all_question_strings())
    training_norm = _training_forbidden_set()

    n_own = len(own_norm)
    if len(own_exact) != n_own:
        raise AssertionError(f"Blind set has internal exact-string duplicates ({len(own_exact)} vs {n_own})")
    if own_norm & open_norm:
        raise AssertionError(f"Blind set overlaps the open split in {len(own_norm & open_norm)} normalized strings")
    if own_norm & training_norm:
        raise AssertionError(
            f"Blind set overlaps speech_grounding training/eval strings in {len(own_norm & training_norm)} normalized strings"
        )
    digest = blind_set_digest()
    if digest != BLIND_SET_SHA256:
        raise AssertionError("BLIND_SET_SHA256 digest mismatch: blind set content was modified")
    return True


def blind_summary() -> Dict[str, object]:
    """The ONLY safe-to-print summary: counts per category + digest + flag."""
    verify_blind_disjointness()
    return {
        "disjointness": True,
        "counts_per_category": blind_category_counts(),
        "total_turns": blind_total_turn_count(),
        "BLIND_SET_SHA256": BLIND_SET_SHA256,
    }


if __name__ == "__main__":
    summary = blind_summary()
    # Deliberately prints NO blind content: counts, flag, digest only.
    print(json.dumps(summary, indent=2, sort_keys=True))

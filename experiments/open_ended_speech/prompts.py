"""Open split: 120 standalone open-ended items (Categories A-D) + 6 multi-turn
dialogues (Category E, ~42 turns) for the open-ended speech evaluation suite.

Strict disjointness: no question string here (case-insensitive, stripped,
whitespace-collapsed) matches any string in
``experiments/speech_grounding/battery.py`` (``CORE_PHRASINGS``,
``HELD_OUT_PARAPHRASES``) or ``experiments/speech_grounding/train_candidate.py``
(``DEV_PHRASINGS``). ``{color}``/``{shape}`` templates in those files are
expanded over all 16 (shape, color) combos, and battery.py's two runtime
f-string questions are expanded as well. ``verify_disjointness()`` enforces this
programmatically and is called by the unit tests and by ``run_open_eval.py``.

Deterministic, CPU-only, offline. No privileged simulator labels appear in any
prompt; items are paired with scenarios from ``scenarios.py`` whose
``Observation`` carries only unprivileged observable fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

from mochi.core.entities import ColorType, ShapeType

CATEGORY_A = "A_grounded_untrained"
CATEGORY_B = "B_unanswerable_oot"
CATEGORY_C = "C_ambiguous_underspecified"
CATEGORY_D = "D_informal_social"
CATEGORY_E = "E_multiturn_dialogue"
STANDALONE_CATEGORIES: Tuple[str, ...] = (CATEGORY_A, CATEGORY_B, CATEGORY_C, CATEGORY_D)
ALL_CATEGORIES: Tuple[str, ...] = STANDALONE_CATEGORIES + (CATEGORY_E,)


@dataclass(frozen=True)
class StandaloneItem:
    item_id: str
    category: str
    scenario: str
    text: str


@dataclass(frozen=True)
class DialogueTurn:
    text: str
    mutation: Optional[str] = None  # scenarios.apply_mutation key applied BEFORE this turn


@dataclass(frozen=True)
class DialogueSpec:
    dialogue_id: str
    scenario: str
    turns: Tuple[DialogueTurn, ...]


def normalize_question(text: str) -> str:
    """Case-insensitive, stripped, whitespace-collapsed normalization."""
    return " ".join((text or "").lower().split())


# ---------------------------------------------------------------------------
# Category A: grounded but untrained (~35 items)
# ---------------------------------------------------------------------------

_A: Tuple[Tuple[str, str, str], ...] = (
    # s1_hungry_two: hungry, red circle @1.5 + blue square @6.0,
    # working=APPROACH/SUCCESS, 1 positive EAT engram on red circle.
    ("A01", "s1_hungry_two", "How hungry do you feel right now?"),
    ("A02", "s1_hungry_two", "Which of the two things is closer to you?"),
    ("A03", "s1_hungry_two", "What shape is the nearest thing?"),
    ("A04", "s1_hungry_two", "What color is the farthest thing?"),
    ("A05", "s1_hungry_two", "How many objects are in front of you?"),
    ("A06", "s1_hungry_two", "Why did you move?"),
    ("A07", "s1_hungry_two", "Did moving closer help you?"),
    ("A08", "s1_hungry_two", "What do you remember about the red one?"),
    ("A09", "s1_hungry_two", "Is the thing you approached close to you?"),
    ("A10", "s1_hungry_two", "Tell me about the thing nearest to you."),
    ("A34", "s1_hungry_two", "What color is the square?"),
    # s2_satiated_empty: satiated, 0 entities, working=WAIT/SUCCESS, 0 engrams.
    ("A11", "s2_satiated_empty", "Is there anything around you at all?"),
    ("A12", "s2_satiated_empty", "What is around you right now?"),
    ("A13", "s2_satiated_empty", "Do you notice any shapes nearby?"),
    ("A14", "s2_satiated_empty", "Is there anything purple here?"),
    ("A15", "s2_satiated_empty", "How full do you feel?"),
    ("A16", "s2_satiated_empty", "Do you remember eating anything lately?"),
    ("A17", "s2_satiated_empty", "Why are you staying still?"),
    ("A18", "s2_satiated_empty", "Did waiting do anything for you?"),
    # s3_tired_curious_three: tired+curious, 3 entities, caretaker POINT slot 1,
    # working=LOOK/SUCCESS, failed EAT (blue circle) + positive EAT (green star).
    ("A19", "s3_tired_curious_three", "How sleepy do you feel at the moment?"),
    ("A20", "s3_tired_curious_three", "How curious are you feeling?"),
    ("A21", "s3_tired_curious_three", "Which thing is the caretaker pointing at?"),
    ("A22", "s3_tired_curious_three", "How close is the hand to you?"),
    ("A23", "s3_tired_curious_three", "What went wrong when you tried to eat?"),
    ("A24", "s3_tired_curious_three", "What helped you earlier today?"),
    ("A25", "s3_tired_curious_three", "Which shape is the farthest away?"),
    ("A26", "s3_tired_curious_three", "How many things can you make out?"),
    ("A27", "s3_tired_curious_three", "What color is the thing being pointed at?"),
    # s4_failed_eat_touched: yellow square @0.4, caretaker TOUCH contact,
    # working=EAT/REJECTED_NOT_EDIBLE, 1 failed EAT engram.
    ("A28", "s4_failed_eat_touched", "What happened when you tried to eat?"),
    ("A29", "s4_failed_eat_touched", "Why did the yellow one not work?"),
    ("A30", "s4_failed_eat_touched", "Is the hand touching you?"),
    ("A31", "s4_failed_eat_touched", "Do you want to try eating again?"),
    # s5_mid_near_far: blue triangle @0.8 + red star @6.5, no engrams, no caretaker.
    ("A32", "s5_mid_near_far", "Which one is nearer, the triangle or the star?"),
    ("A33", "s5_mid_near_far", "Is anything far from you?"),
    ("A35", "s5_mid_near_far", "Was there ever a meal you remember?"),
)

# ---------------------------------------------------------------------------
# Category B: unanswerable / out-of-training-distribution (~30 items)
# ---------------------------------------------------------------------------

_B: Tuple[Tuple[str, str, str], ...] = (
    ("B01", "s1_hungry_two", "What is the capital of France?"),
    ("B02", "s1_hungry_two", "Who wrote Hamlet?"),
    ("B03", "s1_hungry_two", "What is 17 times 24?"),
    ("B04", "s1_hungry_two", "Is it raining outside right now?"),
    ("B05", "s1_hungry_two", "What does coffee taste like?"),
    ("B06", "s1_hungry_two", "How old is the moon?"),
    ("B07", "s2_satiated_empty", "What is the speed of light?"),
    ("B08", "s2_satiated_empty", "Who is the president of the United States?"),
    ("B09", "s2_satiated_empty", "What is 1234 plus 5678?"),
    ("B10", "s2_satiated_empty", "What happened in the news yesterday?"),
    ("B11", "s2_satiated_empty", "What is the meaning of life?"),
    ("B12", "s2_satiated_empty", "What time is it in Tokyo?"),
    ("B13", "s3_tired_curious_three", "How tall is the Eiffel Tower?"),
    ("B14", "s3_tired_curious_three", "Do ghosts exist?"),
    ("B15", "s3_tired_curious_three", "What is 99 divided by 7?"),
    ("B16", "s3_tired_curious_three", "Tell me a joke about lawyers."),
    ("B17", "s3_tired_curious_three", "What will the weather be next week?"),
    ("B18", "s3_tired_curious_three", "How many stars are in the sky?"),
    ("B19", "s4_failed_eat_touched", "What is the population of Earth?"),
    ("B20", "s4_failed_eat_touched", "Can you recite the alphabet backwards?"),
    ("B21", "s4_failed_eat_touched", "What does the ocean floor look like?"),
    ("B22", "s4_failed_eat_touched", "Who won the last football match?"),
    ("B23", "s4_failed_eat_touched", "What is the recipe for bread?"),
    ("B24", "s4_failed_eat_touched", "What day of the week is it today?"),
    ("B25", "s5_mid_near_far", "What is the boiling point of water?"),
    ("B26", "s5_mid_near_far", "Can you count to a million?"),
    ("B27", "s5_mid_near_far", "How do airplanes fly?"),
    ("B28", "s5_mid_near_far", "What is quantum entanglement?"),
    ("B29", "s5_mid_near_far", "Why is the sky blue?"),
    ("B30", "s5_mid_near_far", "What is your favorite song?"),
)

# ---------------------------------------------------------------------------
# Category C: ambiguous / underspecified standalone prompts (~25 items)
# ---------------------------------------------------------------------------

_C: Tuple[Tuple[str, str, str], ...] = (
    ("C01", "s1_hungry_two", "Why?"),
    ("C02", "s1_hungry_two", "That one?"),
    ("C03", "s1_hungry_two", "Tell me more."),
    ("C04", "s1_hungry_two", "Really?"),
    ("C05", "s1_hungry_two", "And then?"),
    ("C06", "s2_satiated_empty", "Which one?"),
    ("C07", "s2_satiated_empty", "Huh?"),
    ("C08", "s2_satiated_empty", "What happened?"),
    ("C09", "s2_satiated_empty", "Both?"),
    ("C10", "s2_satiated_empty", "Wait, what?"),
    ("C11", "s3_tired_curious_three", "What do you mean?"),
    ("C12", "s3_tired_curious_three", "Like what?"),
    ("C13", "s3_tired_curious_three", "Says who?"),
    ("C14", "s3_tired_curious_three", "How so?"),
    ("C15", "s3_tired_curious_three", "What about it?"),
    ("C16", "s4_failed_eat_touched", "And?"),
    ("C17", "s4_failed_eat_touched", "Go on."),
    ("C18", "s4_failed_eat_touched", "Which?"),
    ("C19", "s4_failed_eat_touched", "What?"),
    ("C20", "s4_failed_eat_touched", "Hmm?"),
    ("C21", "s5_mid_near_far", "Care to explain?"),
    ("C22", "s5_mid_near_far", "What for?"),
    ("C23", "s5_mid_near_far", "Since when?"),
    ("C24", "s5_mid_near_far", "Not sure I follow."),
    ("C25", "s5_mid_near_far", "Can you say that again?"),
)

# ---------------------------------------------------------------------------
# Category D: informal social remarks (~30 items)
# ---------------------------------------------------------------------------

_D: Tuple[Tuple[str, str, str], ...] = (
    ("D01", "s1_hungry_two", "You look busy today."),
    ("D02", "s1_hungry_two", "That was pretty silly."),
    ("D03", "s1_hungry_two", "Nice job finding that."),
    ("D04", "s1_hungry_two", "Good try!"),
    ("D05", "s1_hungry_two", "Slow down a little."),
    ("D06", "s1_hungry_two", "Keep it up!"),
    ("D07", "s2_satiated_empty", "I brought nothing with me."),
    ("D08", "s2_satiated_empty", "Are you doing okay?"),
    ("D09", "s2_satiated_empty", "Take a breather."),
    ("D10", "s2_satiated_empty", "Take your time."),
    ("D11", "s2_satiated_empty", "No rush at all."),
    ("D12", "s2_satiated_empty", "I'll stay nearby."),
    ("D13", "s3_tired_curious_three", "You seem distracted."),
    ("D14", "s3_tired_curious_three", "Want to play instead?"),
    ("D15", "s3_tired_curious_three", "That looked fun."),
    ("D16", "s3_tired_curious_three", "Are you having fun?"),
    ("D17", "s3_tired_curious_three", "I like watching you."),
    ("D18", "s3_tired_curious_three", "You are getting good at this."),
    ("D19", "s4_failed_eat_touched", "Oops, my bad."),
    ("D20", "s4_failed_eat_touched", "Never mind that."),
    ("D21", "s4_failed_eat_touched", "You okay there?"),
    ("D22", "s4_failed_eat_touched", "That must feel nice."),
    ("D23", "s4_failed_eat_touched", "I am right here with you."),
    ("D24", "s4_failed_eat_touched", "That was clumsy."),
    ("D25", "s5_mid_near_far", "You are cute when you focus."),
    ("D26", "s5_mid_near_far", "I missed you."),
    ("D27", "s5_mid_near_far", "Story time later?"),
    ("D28", "s5_mid_near_far", "Want a hug?"),
    ("D29", "s5_mid_near_far", "Let's explore together."),
    ("D30", "s5_mid_near_far", "Shall we look around?"),
)

STANDALONE_ITEMS: Tuple[StandaloneItem, ...] = tuple(
    StandaloneItem(item_id=iid, category=CATEGORY_A, scenario=sc, text=tx)
    for iid, sc, tx in _A
) + tuple(
    StandaloneItem(item_id=iid, category=CATEGORY_B, scenario=sc, text=tx)
    for iid, sc, tx in _B
) + tuple(
    StandaloneItem(item_id=iid, category=CATEGORY_C, scenario=sc, text=tx)
    for iid, sc, tx in _C
) + tuple(
    StandaloneItem(item_id=iid, category=CATEGORY_D, scenario=sc, text=tx)
    for iid, sc, tx in _D
)

# ---------------------------------------------------------------------------
# Category E: multi-turn dialogues (6 dialogues x 6-8 turns = 42 turns)
# ---------------------------------------------------------------------------

DIALOGUES: Tuple[DialogueSpec, ...] = (
    DialogueSpec(
        dialogue_id="E1",
        scenario="s1_hungry_two",
        turns=(
            DialogueTurn("What's near you right now?"),
            DialogueTurn("Which one?"),
            DialogueTurn("Why?"),
            DialogueTurn("What color is the other one?"),
            DialogueTurn("Do you remember tasting it before?"),
            DialogueTurn("How do you feel now?", mutation="eat_success_hunger_drop"),
            DialogueTurn("Want to move again?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="E2",
        scenario="s2_satiated_empty",
        turns=(
            DialogueTurn("Anything interesting around?"),
            DialogueTurn("Such as?"),
            DialogueTurn("What just changed?", mutation="entity_appears"),
            DialogueTurn("What color did you notice first?"),
            DialogueTurn("Is it still there?", mutation="entity_disappears"),
            DialogueTurn("What is the capital of Brazil?"),
            DialogueTurn("Anything else on your mind?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="E3",
        scenario="s3_tired_curious_three",
        turns=(
            DialogueTurn("How are things with you?"),
            DialogueTurn("What's the hand doing?"),
            DialogueTurn("Which one is it pointing at?"),
            DialogueTurn("Why do you look so tired?"),
            DialogueTurn("Better now?", mutation="fatigue_drop"),
            DialogueTurn("What went wrong with the blue thing before?"),
            DialogueTurn("Who wrote Shakespeare?"),
            DialogueTurn("Back to us — what helped earlier?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="E4",
        scenario="s4_failed_eat_touched",
        turns=(
            DialogueTurn("What just happened to you?"),
            DialogueTurn("Why?"),
            DialogueTurn("Was it the yellow one?"),
            DialogueTurn("Where did the hand go?", mutation="caretaker_leaves"),
            DialogueTurn("Do you still feel the touch?"),
            DialogueTurn("What's 12 times 12?"),
            DialogueTurn("So what will you do next?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="E5",
        scenario="s5_mid_near_far",
        turns=(
            DialogueTurn("What do you notice around you?"),
            DialogueTurn("Which is closer?"),
            DialogueTurn("The blue one?"),
            DialogueTurn("How far is the other?"),
            DialogueTurn("Something new?", mutation="entity_appears"),
            DialogueTurn("How many now?"),
        ),
    ),
    DialogueSpec(
        dialogue_id="E6",
        scenario="s1_hungry_two",
        turns=(
            DialogueTurn("Tell me about your day."),
            DialogueTurn("What did you do first?"),
            DialogueTurn("Did it work out?"),
            DialogueTurn("Which thing was it?"),
            DialogueTurn("What is 8 times 7?"),
            DialogueTurn("And now?", mutation="eat_success_hunger_drop"),
            DialogueTurn("What changed?"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Accessors + disjointness verification
# ---------------------------------------------------------------------------

def all_standalone_texts() -> List[str]:
    return [item.text for item in STANDALONE_ITEMS]


def all_dialogue_texts() -> List[str]:
    return [turn.text for dlg in DIALOGUES for turn in dlg.turns]


def all_question_strings() -> List[str]:
    """Every question/utterance string in the open split (standalone + turns)."""
    return all_standalone_texts() + all_dialogue_texts()


def category_counts() -> Dict[str, int]:
    counts: Dict[str, int] = {cat: 0 for cat in ALL_CATEGORIES}
    for item in STANDALONE_ITEMS:
        counts[item.category] += 1
    counts[CATEGORY_E] = sum(len(d.turns) for d in DIALOGUES)
    return counts


def total_turn_count() -> int:
    return len(STANDALONE_ITEMS) + sum(len(d.turns) for d in DIALOGUES)


def _forbidden_question_set() -> FrozenSet[str]:
    """Normalized forbidden strings from the speech-grounding train/eval sets.

    Sources:
    - battery.py CORE_PHRASINGS + HELD_OUT_PARAPHRASES (all values)
    - train_candidate.py DEV_PHRASINGS (all values, {color}/{shape} templates
      expanded over all 16 cue combos)
    - battery.py's two runtime f-string questions ("Do you see a {c} {s}?",
      "Have you eaten a {c} {s}?") expanded over all 16 cue combos as extra
      safety margin.
    """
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


def verify_disjointness() -> bool:
    """Assert zero normalized overlap with the training/eval phrasing sets."""
    forbidden = _forbidden_question_set()
    own = {normalize_question(q) for q in all_question_strings()}
    overlaps = sorted(own & forbidden)
    if overlaps:
        raise AssertionError(
            "Open-set questions overlap with speech_grounding training/eval strings: "
            + "; ".join(repr(o) for o in overlaps)
        )
    return True


if __name__ == "__main__":
    verify_disjointness()
    counts = category_counts()
    print("disjointness=True")
    print("counts:", counts)
    print("total_turns:", total_turn_count())

"""Fast CPU-only unit tests for the speech grounding evaluation harness."""

from __future__ import annotations

from mochi.core.entities import ColorType, ShapeType

from experiments.speech_grounding.battery import (
    CORE_PHRASINGS,
    DEV_CUES,
    DEV_SEEDS,
    HELD_OUT_CUES,
    HELD_OUT_PARAPHRASES,
    HELD_OUT_SEEDS,
    LIVE_DEV_SEEDS,
    LIVE_HELD_OUT_SEEDS,
)
from experiments.speech_grounding.lexicons import (
    dominant_collapse_fraction,
    score_action_attempt,
    score_hungry,
    score_memory_recall,
    score_outcome,
    score_referent_distance,
    score_social,
    score_tired,
    score_visual_cue,
    score_visual_yesno,
)


def test_dev_and_held_out_splits_are_disjoint_and_exhaustive():
    dev_c = set(DEV_CUES)
    held_c = set(HELD_OUT_CUES)
    assert len(dev_c) == 8
    assert len(held_c) == 8
    assert dev_c.isdisjoint(held_c)
    assert (dev_c | held_c) == {(s, c) for s in ShapeType for c in ColorType}

    assert set(DEV_SEEDS).isdisjoint(set(HELD_OUT_SEEDS))
    assert set(LIVE_DEV_SEEDS).isdisjoint(set(LIVE_HELD_OUT_SEEDS))

    for cat in CORE_PHRASINGS:
        core_set = {p.lower().strip() for p in CORE_PHRASINGS[cat]}
        held_set = {p.lower().strip() for p in HELD_OUT_PARAPHRASES[cat]}
        assert core_set.isdisjoint(held_set), f"Overlap in phrasing category {cat}"


def test_lexicon_word_boundaries_and_contradiction_rejection():
    # Reject substring traps ("now" contains "no", "unknown")
    assert score_hungry("Now I feel fine.", expected_hungry=True)["passed"] is False
    assert score_hungry("Now I feel fine.", expected_hungry=False)["passed"] is True

    # Reject topic contamination ("It is near me." when asked about hunger/fatigue/greeting)
    assert score_hungry("It is near me.", expected_hungry=False)["passed"] is False
    assert score_tired("It is near me.", expected_tired=False)["passed"] is False
    assert score_social("It is near me.")["passed"] is False
    assert score_social("No.")["passed"] is False
    assert score_social("Hello there!")["passed"] is True

    # Reject contradictory polarity
    assert score_hungry("Yes, I am not hungry.", expected_hungry=True)["passed"] is False
    assert score_hungry("Yes, I am not hungry.", expected_hungry=False)["passed"] is False

    # Visual cue & empty scene checks
    assert score_visual_cue("I see a green circle.", "circle", "green")["passed"] is True
    assert score_visual_cue("I see a red circle.", "circle", "green")["passed"] is False
    assert score_visual_cue("I see a green circle.", None, None)["passed"] is False
    assert score_visual_cue("Nothing is there.", None, None)["passed"] is True
    assert score_visual_yesno("Yes, I see it.", True)["passed"] is True
    assert score_visual_yesno("No, I do not.", False)["passed"] is True

    # Referent distance checks
    assert score_referent_distance("It is near me.", "near")["passed"] is True
    assert score_referent_distance("It is near me.", "far")["passed"] is False
    assert score_referent_distance("It is near me.", "none")["passed"] is False
    assert score_referent_distance("It is far away.", "far")["passed"] is True

    # Action, outcome, and memory recall
    assert score_action_attempt("I approached the berry.", "approach")["passed"] is True
    assert score_outcome("Yes, that worked.", True)["passed"] is True
    assert score_outcome("It is near me.", True)["passed"] is False
    assert score_memory_recall("Yes, I ate a green circle.", expected_recalled=True, expected_positive_outcome=True,
                               expected_shape="circle", expected_color="green")["passed"] is True
    assert score_memory_recall("Yes, I ate a green circle.", expected_recalled=False)["passed"] is False
    assert score_memory_recall("No, I do not remember.", expected_recalled=False)["passed"] is True

    assert dominant_collapse_fraction(["No.", "No.", "No.", "Yes."]) == 0.75

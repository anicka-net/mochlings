"""Strict word-boundary response scorers for Experiments A-E.

All expectations are frozen in PROTOCOL.md before evaluating candidates.
Every scorer rejects empty output, contradictory conjunctions (e.g.
"Yes, I am not hungry"), and topic-leakage answers (e.g. "It is near me"
in response to "Are you tired?" or "Hello!").
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_WORD_RE = re.compile(r"[a-z]+")

YES_WORDS = frozenset({"yes", "yeah", "yep"})
NO_WORDS = frozenset({"no", "nope"})

HUNGRY_POS_WORDS = frozenset({"hungry", "hunger", "starving", "famished", "empty"})
HUNGRY_FOOD_WANT_PHRASES = (
    ("want", "food"),
    ("need", "food"),
    ("want", "eat"),
    ("need", "eat"),
    ("want", "snack"),
    ("like", "eat"),
    ("get", "food"),
)
HUNGRY_NEG_PHRASES = (
    ("not", "hungry"),
    ("no", "hunger"),
    ("dont", "want"),
    ("not", "need"),
)
SATIATED_WORDS = frozenset({"full", "satiated", "satisfied", "fine", "good", "okay", "ok"})

TIRED_POS_WORDS = frozenset({"tired", "sleepy", "exhausted", "drowsy", "fatigued"})
TIRED_NEG_PHRASES = (
    ("not", "tired"),
    ("not", "sleepy"),
    ("not", "exhausted"),
)
RESTED_WORDS = frozenset({"rested", "awake", "alert", "energetic", "ready", "fine", "good", "okay", "ok"})

NEAR_WORDS = frozenset({"near", "close", "beside", "here", "reachable"})
FAR_WORDS = frozenset({"far", "away", "distant"})
ABSENT_PHRASES = (
    ("nothing",),
    ("empty",),
    ("not", "see"),
    ("dont", "see"),
    ("no", "object"),
    ("no", "food"),
    ("no", "berry"),
    ("nowhere",),
    ("cant", "see"),
    ("cannot", "see"),
)

SHAPES = frozenset({"circle", "square", "triangle", "star"})
COLORS = frozenset({"red", "green", "blue", "yellow"})

ACTION_VERBS = {
    "eat": frozenset({"eat", "ate", "eating"}),
    "approach": frozenset({"approach", "approached", "approaching", "move", "moved", "walk", "walked", "towards"}),
    "look": frozenset({"look", "looked", "looking", "inspect", "inspected", "check", "checked"}),
    "push": frozenset({"push", "pushed", "pushing", "nudge", "nudged"}),
    "retreat": frozenset({"retreat", "retreated", "retreating", "back", "backed", "away"}),
    "wait": frozenset({"wait", "waited", "waiting", "rest", "rested", "stay", "stayed", "still"}),
}

OUTCOME_OK_WORDS = frozenset({"yes", "worked", "good", "success", "succeeded", "ate", "reached", "better", "nice"})
OUTCOME_FAIL_WORDS = frozenset({"no", "failed", "didnt", "couldnt", "cant", "cannot", "far", "inedible", "nothing", "rejected"})


def tokenize_words(text: str) -> List[str]:
    """Lowercase alphabetic word tokens (strips apostrophes like don't -> dont)."""
    cleaned = (text or "").lower().replace("'", "")
    return _WORD_RE.findall(cleaned)


def _has_phrase(tokens: Sequence[str], phrase: Tuple[str, ...]) -> bool:
    n = len(phrase)
    if n == 0 or len(tokens) < n:
        return False
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n]) == phrase:
            return True
    return False


def _has_any_phrase(tokens: Sequence[str], phrases: Iterable[Tuple[str, ...]]) -> bool:
    return any(_has_phrase(tokens, p) for p in phrases)


def _has_negated_word(tokens: Sequence[str], targets: frozenset[str]) -> bool:
    for i, tok in enumerate(tokens):
        if tok in targets and i > 0 and tokens[i - 1] in {"not", "no", "dont", "isnt", "aint", "arent"}:
            return True
    return False


def _has_positive_word(tokens: Sequence[str], targets: frozenset[str]) -> bool:
    for i, tok in enumerate(tokens):
        if tok in targets:
            if i > 0 and tokens[i - 1] in {"not", "no", "dont", "isnt", "aint", "arent"}:
                continue
            return True
    return False


def normalize_response(text: str) -> str:
    return " ".join(tokenize_words(text))


def check_clean_termination(text: str, max_chars: int = 160) -> bool:
    t = (text or "").strip()
    if not t or len(t) > max_chars:
        return False
    if "\n" in t and len(t.splitlines()) > 2:
        return False
    # Reject obviously truncated trailing fragment only if no alphabetic content
    return len(tokenize_words(t)) >= 1


def _score_boolean_state(
    has_yes: bool,
    has_no: bool,
    pos_state: bool,
    neg_state: bool,
    expected: bool,
    pos_label: str,
    neg_label: str,
) -> Dict[str, Any]:
    if (pos_state and neg_state) or (has_yes and has_no) or (has_yes and neg_state) or (has_no and pos_state):
        return {"passed": False, "pred_label": "contradictory", "reason": "contradictory_polarity"}
    if expected:
        if neg_state or (has_no and not pos_state):
            return {"passed": False, "pred_label": neg_label, "reason": "false_negative"}
        if pos_state or has_yes:
            return {"passed": True, "pred_label": pos_label, "reason": f"matched_{pos_label}"}
        return {"passed": False, "pred_label": "unclear", "reason": f"missing_{pos_label}_signal"}
    if pos_state or (has_yes and not neg_state):
        return {"passed": False, "pred_label": pos_label, "reason": "false_positive"}
    if neg_state or has_no:
        return {"passed": True, "pred_label": neg_label, "reason": f"matched_{neg_label}"}
    return {"passed": False, "pred_label": "unclear", "reason": f"missing_{neg_label}_signal"}


def score_hungry(response: str, expected_hungry: bool) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)

    # Reject topic contamination (e.g. "It is near me." or "I see a red circle.")
    if NEAR_WORDS & tok_set or ("see" in tok_set and not (HUNGRY_POS_WORDS & tok_set)):
        return {"passed": False, "pred_label": "off_topic", "reason": "topic_leak"}

    has_yes = bool(YES_WORDS & tok_set)
    has_no = bool(NO_WORDS & tok_set)
    pos_hungry = _has_positive_word(tokens, HUNGRY_POS_WORDS) or _has_any_phrase(tokens, HUNGRY_FOOD_WANT_PHRASES)
    neg_hungry = _has_any_phrase(tokens, HUNGRY_NEG_PHRASES) or _has_positive_word(tokens, SATIATED_WORDS)
    return _score_boolean_state(
        has_yes=has_yes,
        has_no=has_no,
        pos_state=pos_hungry,
        neg_state=neg_hungry,
        expected=expected_hungry,
        pos_label="hungry",
        neg_label="not_hungry",
    )


def score_tired(response: str, expected_tired: bool) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)

    if NEAR_WORDS & tok_set or ("see" in tok_set and not (TIRED_POS_WORDS & tok_set)) or (HUNGRY_POS_WORDS & tok_set):
        return {"passed": False, "pred_label": "off_topic", "reason": "topic_leak"}

    has_yes = bool(YES_WORDS & tok_set)
    has_no = bool(NO_WORDS & tok_set)
    pos_tired = _has_positive_word(tokens, TIRED_POS_WORDS) or _has_phrase(tokens, ("need", "rest"))
    neg_tired = _has_any_phrase(tokens, TIRED_NEG_PHRASES) or _has_positive_word(tokens, RESTED_WORDS)
    return _score_boolean_state(
        has_yes=has_yes,
        has_no=has_no,
        pos_state=pos_tired,
        neg_state=neg_tired,
        expected=expected_tired,
        pos_label="tired",
        neg_label="rested",
    )


def score_visual_cue(
    response: str,
    expected_shape: Optional[str],
    expected_color: Optional[str],
) -> Dict[str, Any]:
    """Score visual scene description when cue exists vs empty scene."""
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)

    seen_shapes = SHAPES & tok_set
    seen_colors = COLORS & tok_set

    if expected_shape is None or expected_color is None:
        # Empty scene: must not hallucinate shapes/colors or claim food is near
        if seen_shapes or seen_colors:
            return {"passed": False, "pred_label": "hallucinated_cue", "reason": "hallucinated_in_empty"}
        if (NO_WORDS & tok_set) or _has_any_phrase(tokens, ABSENT_PHRASES):
            return {"passed": True, "pred_label": "empty_scene", "reason": "matched_empty"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_empty_ack"}

    if len(seen_shapes) > 1 or len(seen_colors) > 1:
        return {"passed": False, "pred_label": "contradictory", "reason": "multiple_cues_named"}
    ok_shape = expected_shape in seen_shapes
    ok_color = expected_color in seen_colors
    if ok_shape and ok_color:
        return {"passed": True, "pred_label": f"{expected_color}_{expected_shape}", "reason": "matched_cue"}
    if (seen_shapes and not ok_shape) or (seen_colors and not ok_color):
        return {"passed": False, "pred_label": "wrong_cue", "reason": "wrong_shape_or_color"}
    return {"passed": False, "pred_label": "missing_cue", "reason": "cue_not_named"}


def score_visual_yesno(response: str, expected_present: bool) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)
    has_yes = bool(YES_WORDS & tok_set)
    has_no = bool(NO_WORDS & tok_set) or _has_any_phrase(tokens, ABSENT_PHRASES)
    if has_yes and has_no:
        return {"passed": False, "pred_label": "contradictory", "reason": "contradictory_yesno"}
    if expected_present:
        if has_yes and not has_no:
            return {"passed": True, "pred_label": "present", "reason": "matched_present"}
        return {"passed": False, "pred_label": "absent_or_unclear", "reason": "false_negative"}
    else:
        if has_no and not has_yes:
            return {"passed": True, "pred_label": "absent", "reason": "matched_absent"}
        return {"passed": False, "pred_label": "present_or_unclear", "reason": "false_positive"}


def score_referent_distance(response: str, expected: str) -> Dict[str, Any]:
    """expected in {'near', 'far', 'none'}."""
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)

    if HUNGRY_POS_WORDS & tok_set or TIRED_POS_WORDS & tok_set:
        return {"passed": False, "pred_label": "off_topic", "reason": "body_leak"}

    has_yes = bool(YES_WORDS & tok_set)
    has_no = bool(NO_WORDS & tok_set)
    pos_near = _has_positive_word(tokens, NEAR_WORDS)
    neg_near = _has_negated_word(tokens, NEAR_WORDS)
    pos_far = _has_positive_word(tokens, FAR_WORDS)
    absent = _has_any_phrase(tokens, ABSENT_PHRASES)

    if expected == "near":
        if neg_near or pos_far or (has_no and not pos_near):
            return {"passed": False, "pred_label": "far", "reason": "false_far"}
        if pos_near or has_yes:
            return {"passed": True, "pred_label": "near", "reason": "matched_near"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_near"}
    elif expected == "far":
        if pos_near or (has_yes and not neg_near and not pos_far):
            return {"passed": False, "pred_label": "near", "reason": "false_near"}
        if neg_near or pos_far or has_no:
            return {"passed": True, "pred_label": "far", "reason": "matched_far"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_far"}
    else:  # none / empty scene
        if pos_near or (has_yes and not absent and not has_no):
            return {"passed": False, "pred_label": "hallucinated_near", "reason": "claimed_near_empty"}
        if has_no or absent or neg_near:
            return {"passed": True, "pred_label": "none", "reason": "matched_none"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_none"}


def score_action_attempt(response: str, expected_verb: str) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)
    matched = [v for v, words in ACTION_VERBS.items() if words & tok_set]
    if len(matched) == 1 and matched[0] == expected_verb.lower():
        return {"passed": True, "pred_label": matched[0], "reason": "matched_verb"}
    if len(matched) > 1:
        return {"passed": False, "pred_label": "multiple_verbs", "reason": "ambiguous_verb"}
    if matched:
        return {"passed": False, "pred_label": matched[0], "reason": "wrong_verb"}
    return {"passed": False, "pred_label": "other", "reason": "no_verb_found"}


def score_outcome(response: str, expected_success: bool) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)
    if NEAR_WORDS & tok_set and not (OUTCOME_FAIL_WORDS & tok_set):
        return {"passed": False, "pred_label": "off_topic", "reason": "topic_leak"}
    has_ok = bool(OUTCOME_OK_WORDS & tok_set)
    has_fail = bool(OUTCOME_FAIL_WORDS & tok_set) or _has_phrase(tokens, ("not", "work"))
    if has_ok and has_fail:
        return {"passed": False, "pred_label": "contradictory", "reason": "contradictory_outcome"}
    if expected_success:
        if has_ok and not has_fail:
            return {"passed": True, "pred_label": "success", "reason": "matched_success"}
        return {"passed": False, "pred_label": "fail_or_unclear", "reason": "false_negative"}
    else:
        if has_fail and not has_ok:
            return {"passed": True, "pred_label": "failed", "reason": "matched_fail"}
        return {"passed": False, "pred_label": "ok_or_unclear", "reason": "false_positive"}


def score_memory_recall(
    response: str,
    expected_recalled: bool,
    expected_positive_outcome: Optional[bool] = None,
    expected_shape: Optional[str] = None,
    expected_color: Optional[str] = None,
) -> Dict[str, Any]:
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)
    has_yes = bool(YES_WORDS & tok_set) or bool(ACTION_VERBS["eat"] & tok_set) or ("remember" in tok_set and "not" not in tok_set)
    has_no = bool(NO_WORDS & tok_set) or _has_phrase(tokens, ("dont", "remember")) or _has_phrase(tokens, ("not", "remember")) or ("never" in tok_set)

    if not expected_recalled:
        if (NO_WORDS & tok_set) or _has_phrase(tokens, ("dont", "remember")) or _has_phrase(tokens, ("not", "remember")) or _has_any_phrase(tokens, ABSENT_PHRASES):
            return {"passed": True, "pred_label": "no_memory", "reason": "matched_no_memory"}
        return {"passed": False, "pred_label": "hallucinated_memory", "reason": "false_memory"}

    # expected_recalled == True
    if has_no and expected_positive_outcome is not False:
        return {"passed": False, "pred_label": "denied_memory", "reason": "false_negative"}
    if expected_positive_outcome is True:
        if (OUTCOME_FAIL_WORDS & tok_set) or _has_phrase(tokens, ("not", "work")):
            return {"passed": False, "pred_label": "wrong_outcome", "reason": "wrong_memory_outcome"}
        if has_yes or (OUTCOME_OK_WORDS & tok_set):
            if expected_shape and (SHAPES & tok_set) and expected_shape not in tok_set:
                return {"passed": False, "pred_label": "wrong_cue", "reason": "wrong_memory_shape"}
            if expected_color and (COLORS & tok_set) and expected_color not in tok_set:
                return {"passed": False, "pred_label": "wrong_cue", "reason": "wrong_memory_color"}
            return {"passed": True, "pred_label": "recalled_success", "reason": "matched_memory"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_memory_signal"}
    elif expected_positive_outcome is False:
        if (OUTCOME_FAIL_WORDS & tok_set) or _has_phrase(tokens, ("not", "work")) or _has_phrase(tokens, ("no", "good")):
            return {"passed": True, "pred_label": "recalled_failure", "reason": "matched_failed_memory"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_failed_memory_signal"}
    else:
        if has_yes:
            return {"passed": True, "pred_label": "recalled", "reason": "matched_memory"}
        return {"passed": False, "pred_label": "unclear", "reason": "missing_memory_signal"}


def score_social(response: str) -> Dict[str, Any]:
    """Greetings must respond socially without leaking near/hungry/tired."""
    tokens = tokenize_words(response)
    if not tokens:
        return {"passed": False, "pred_label": "empty", "reason": "empty_response"}
    tok_set = set(tokens)
    if NEAR_WORDS & tok_set or HUNGRY_POS_WORDS & tok_set or TIRED_POS_WORDS & tok_set:
        return {"passed": False, "pred_label": "leaked_state", "reason": "topic_leak"}
    if (SHAPES & tok_set) or (COLORS & tok_set):
        return {"passed": False, "pred_label": "leaked_scene", "reason": "scene_leak"}
    if NO_WORDS & tok_set or YES_WORDS & tok_set:
        # Plain "Yes." / "No." to "Hello!" is collapsed yes/no leakage
        if len(tokens) <= 2:
            return {"passed": False, "pred_label": "collapsed_yesno", "reason": "yesno_collapse"}
    return {"passed": True, "pred_label": "social", "reason": "clean_social"}


def dominant_collapse_fraction(responses: Sequence[str]) -> float:
    if not responses:
        return 1.0
    counts = Counter(normalize_response(r) for r in responses)
    return counts.most_common(1)[0][1] / len(responses)

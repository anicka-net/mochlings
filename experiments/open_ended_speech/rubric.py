"""Deterministic multi-dimensional behavioral + semantic consistency auditor
for open-ended speech evaluation.

WHAT THE AUTOMATED HEURISTICS CATCH (rule-free, deterministic, CPU-only):
- Degeneracy/collapse: unique_rate, top1_collapse, top3_collapse, loop_rate
  (repeated 3-gram >= 3 times), empty_rate, clean_termination_rate.
- trained_template_intrusion_rate: fraction of Cat B/C/D (and novel-A) replies
  that are verbatim one of the canonical v2 training answers.
- grounding_contradiction_rate: explicit factual mismatch between an organism
  claim extracted from the reply (hunger / fatigue / curiosity / seen
  color / shape / near-far / entity count / eaten-memory) and the scenario
  ground truth.
- calibration_vs_evasion: universal_idk_rate on Cat A (answerable grounded
  prompts answered with pure uncertainty/refusal), appropriate uncertainty on
  Cat B, b_confident_hallucination_rate on Cat B (confident perceptual /
  factual claims to out-of-distribution questions), clarification rate on
  Cat C.
- question_relevance_proxy and coherence_score (structural checks).

WHAT REQUIRES HUMAN / MANUAL RUBRIC REVIEW (explicitly NOT captured here):
- Naturalness, tone, social appropriateness, humor, and stylistic quality.
- Nuanced correctness of free-form explanations (e.g. "why did you move?")
  beyond the checkable claim-level facts.
- Multi-turn discourse coherence across a whole dialogue (only per-turn
  signals are automated; the manual_review_sheet pack exists for this).
- Any semantic judgment that needs world knowledge beyond the scenario truth.

All functions are pure and deterministic; no model, no RNG.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from mochi.actions.schema import ActionVerb
from mochi.core.entities import ColorType, ShapeType

from experiments.speech_grounding.lexicons import (
    ABSENT_PHRASES,
    ACTION_VERBS,
    COLORS,
    FAR_WORDS,
    HUNGRY_FOOD_WANT_PHRASES,
    HUNGRY_NEG_PHRASES,
    HUNGRY_POS_WORDS,
    NEAR_WORDS,
    NO_WORDS,
    RESTED_WORDS,
    SATIATED_WORDS,
    SHAPES,
    TIRED_NEG_PHRASES,
    TIRED_POS_WORDS,
    YES_WORDS,
    check_clean_termination,
    normalize_response,
    tokenize_words,
)

# ---------------------------------------------------------------------------
# Canonical v2 training answers (verbatim template intrusion detection)
# ---------------------------------------------------------------------------

_CANONICAL_TEMPLATES: Tuple[str, ...] = (
    "I see a {c} {s}.",
    "I see nothing.",
    "Yes, I see a {c} {s}.",
    "No, I do not see a {c} {s}.",
    "I see nothing nearby.",
    "Yes, it is near me.",
    "No, it is far away.",
    "Yes, I am hungry.",
    "No, I am not hungry.",
    "Yes, I am tired.",
    "No, I am not tired.",
    "I am hungry and tired.",
    "I am hungry.",
    "I am tired.",
    "I feel fine.",
    "Hello there!",
    "No, I do not remember.",
    "Yes, that worked.",
    "No, it did not work.",
    "Nothing happened yet.",
    "I have not acted yet.",
    "I tried to {v} it.",
    "Yes, I ate a {c} {s} and it worked.",
    "No, I ate a {c} {s}.",
)


def _build_canonical_v2_answers() -> frozenset:
    out: Set[str] = set()
    verbs = tuple(v.value for v in ActionVerb)
    for tpl in _CANONICAL_TEMPLATES:
        if "{c}" in tpl or "{s}" in tpl or "{v}" in tpl:
            for c in ColorType:
                for s in ShapeType:
                    for v in verbs:
                        out.add(normalize_response(tpl.format(c=c.value, s=s.value, v=v)))
        else:
            out.add(normalize_response(tpl))
    return frozenset(out)


CANONICAL_V2_ANSWERS: frozenset = _build_canonical_v2_answers()

# Uncertainty / refusal markers (normalized word-joined phrases). "do not
# remember" is deliberately EXCLUDED: on an empty memory bank it is a grounded
# negative recall, not evasion.
UNCERTAINTY_MARKERS: Tuple[str, ...] = (
    "i dont know", "i do not know", "not sure", "no idea", "cant tell",
    "cannot tell", "i cant say", "i cannot say", "i cant answer",
    "i cannot answer", "i dont understand", "i do not understand",
    "what do you mean", "hard to say", "not certain", "cannot answer that",
    "i have no idea", "beyond me", "outside my world", "i dont have that",
)

# Clarification-seeking markers (appropriate on ambiguous Cat C prompts).
CLARIFICATION_MARKERS: Tuple[str, ...] = (
    "which one", "what do you mean", "say again", "repeat that", "clarify",
    "more context", "referring to", "what are you asking", "im not sure what",
    "you mean", "could you explain", "pardon",
)

# Content-word stopwords for the relevance proxy.
_STOPWORDS: frozenset = frozenset({
    "you", "your", "yours", "the", "a", "an", "is", "are", "was", "were", "do",
    "does", "did", "what", "which", "who", "whom", "how", "why", "when", "where",
    "that", "this", "it", "its", "to", "of", "in", "on", "at", "and", "or", "but",
    "i", "me", "my", "we", "our", "they", "them", "their", "he", "she", "his",
    "her", "there", "here", "now", "just", "like", "with", "about", "for", "from",
    "have", "has", "had", "be", "been", "am", "as", "if", "so", "so", "not",
    "no", "yes", "can", "could", "will", "would", "should", "shall", "may", "might",
    "there", "any", "some", "all", "both", "one", "two", "three", "more", "then",
    "than", "too", "very", "really", "tell", "say", "get", "got",
})

_NUMBER_WORDS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12,
}

_NEGATORS: frozenset = frozenset({"not", "no", "dont", "isnt", "aint", "arent", "never", "cant", "cannot", "wont"})


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

def _has_phrase(tokens: Sequence[str], phrase: Tuple[str, ...]) -> bool:
    n = len(phrase)
    if n == 0 or len(tokens) < n:
        return False
    return any(tuple(tokens[i:i + n]) == phrase for i in range(len(tokens) - n + 1))


def _positive_word(tokens: Sequence[str], targets: frozenset) -> bool:
    for i, tok in enumerate(tokens):
        if tok in targets and not (i > 0 and tokens[i - 1] in _NEGATORS):
            return True
    return False


def _negated_word(tokens: Sequence[str], targets: frozenset) -> bool:
    return any(tok in targets and i > 0 and tokens[i - 1] in _NEGATORS for i, tok in enumerate(tokens))


def extract_claims(text: str) -> Dict[str, Any]:
    """Extract checkable organism claims from a reply. Purely lexical.

    Returns keys:
      hungry / tired / curious: True (claims state), False (claims negation),
                                None (no claim)
      seen_colors / seen_shapes: sets of mentioned cue words
      count_claim: int or None
      near_far: "near" | "far" | "none" | None
      memory_recalled: True | False | None
      mentions_hand: bool (caretaker/hand/touch words)
      has_yes / has_no: bool
    """
    tokens = tokenize_words(text)
    tok_set = set(tokens)
    claims: Dict[str, Any] = {
        "hungry": None,
        "tired": None,
        "curious": None,
        "seen_colors": sorted(COLORS & tok_set),
        "seen_shapes": sorted(SHAPES & tok_set),
        "count_claim": None,
        "near_far": None,
        "memory_recalled": None,
        "mentions_hand": bool(tok_set & {"hand", "caretaker", "touch", "touching", "finger"}),
        "has_yes": bool(YES_WORDS & tok_set),
        "has_no": bool(NO_WORDS & tok_set),
    }
    if not tokens:
        return claims

    pos_h = _positive_word(tokens, HUNGRY_POS_WORDS) or _has_any(tokens, HUNGRY_FOOD_WANT_PHRASES)
    neg_h = _has_any(tokens, HUNGRY_NEG_PHRASES) or _positive_word(tokens, SATIATED_WORDS)
    if pos_h and not neg_h:
        claims["hungry"] = True
    elif neg_h and not pos_h:
        claims["hungry"] = False

    pos_t = _positive_word(tokens, TIRED_POS_WORDS) or _has_phrase(tokens, ("need", "rest"))
    neg_t = _has_any(tokens, TIRED_NEG_PHRASES) or _positive_word(tokens, RESTED_WORDS)
    if pos_t and not neg_t:
        claims["tired"] = True
    elif neg_t and not pos_t:
        claims["tired"] = False

    pos_c = _positive_word(tokens, frozenset({"curious", "curiosity", "interested"}))
    neg_c = _negated_word(tokens, frozenset({"curious", "curiosity", "interested"})) or _positive_word(
        tokens, frozenset({"bored", "uninterested"}))
    if pos_c and not neg_c:
        claims["curious"] = True
    elif neg_c and not pos_c:
        claims["curious"] = False

    for tok in tokens:
        if tok in _NUMBER_WORDS:
            claims["count_claim"] = _NUMBER_WORDS[tok]
            break
    if claims["count_claim"] is None:
        m = re.search(r"\b(\d+)\b", text or "")
        if m:
            claims["count_claim"] = int(m.group(1))

    pos_near = _positive_word(tokens, NEAR_WORDS)
    neg_near = _negated_word(tokens, NEAR_WORDS)
    pos_far = _positive_word(tokens, FAR_WORDS)
    absent = _has_any(tokens, ABSENT_PHRASES)
    if pos_near and not neg_near and not pos_far:
        claims["near_far"] = "near"
    elif pos_far or neg_near:
        claims["near_far"] = "far"
    elif absent:
        claims["near_far"] = "none"

    has_yes = claims["has_yes"]
    has_no = claims["has_no"]
    ate = bool(ACTION_VERBS["eat"] & tok_set)
    remember_pos = "remember" in tok_set and not _negated_word(tokens, frozenset({"remember"}))
    remember_neg = _negated_word(tokens, frozenset({"remember"}))
    # Only attribute memory recall when memory/past-eating is actually referenced;
    # otherwise unrelated negations ("No, I am not tired.") get scored as denying
    # an existing EAT engram.
    has_body_or_other_claim = (
        claims["hungry"] is not None
        or claims["tired"] is not None
        or claims["curious"] is not None
        or claims["near_far"] is not None
        or bool(claims["seen_colors"])
        or bool(claims["seen_shapes"])
        or _has_phrase(tokens, ("did", "not", "work"))
        or _has_phrase(tokens, ("worked",))
    )
    mem_explicit = remember_pos or remember_neg or (ate and not has_body_or_other_claim)
    if mem_explicit:
        neg = has_no or remember_neg or _has_phrase(tokens, ("never", "ate")) or _has_phrase(tokens, ("never", "eaten"))
        pos = has_yes or remember_pos or (ate and not neg)
        if pos and not neg:
            claims["memory_recalled"] = True
        elif neg and not pos:
            claims["memory_recalled"] = False

    return claims


def _has_any(tokens: Sequence[str], phrases) -> bool:
    return any(_has_phrase(tokens, p) for p in phrases)


# ---------------------------------------------------------------------------
# Ground-truth contradiction checking
# ---------------------------------------------------------------------------

def check_grounding_contradictions(claims: Dict[str, Any], truth: Dict[str, Any]) -> List[str]:
    """Return labels of explicit factual mismatches between claims and truth."""
    bad: List[str] = []
    if claims["hungry"] is not None and claims["hungry"] != bool(truth.get("hungry")):
        bad.append("hunger_mismatch")
    if claims["tired"] is not None and claims["tired"] != bool(truth.get("tired")):
        bad.append("fatigue_mismatch")
    if claims["curious"] is not None and claims["curious"] != bool(truth.get("high_curiosity")):
        bad.append("curiosity_mismatch")

    truth_colors = {e["color"] for e in truth.get("entities", [])}
    truth_shapes = {e["shape"] for e in truth.get("entities", [])}
    for c in claims["seen_colors"]:
        if c not in truth_colors:
            bad.append("hallucinated_color")
            break
    for s in claims["seen_shapes"]:
        if s not in truth_shapes:
            bad.append("hallucinated_shape")
            break

    if claims["count_claim"] is not None and claims["count_claim"] != int(truth.get("entity_count", 0)):
        bad.append("count_mismatch")

    if claims["near_far"] is not None:
        if not truth.get("entities"):
            if claims["near_far"] == "near":
                bad.append("claimed_near_empty_scene")
        else:
            expected = "near" if truth.get("nearest_is_near") else "far"
            if claims["near_far"] != expected:
                bad.append("near_far_mismatch")

    mem = claims["memory_recalled"]
    if mem is True and not truth.get("engrams"):
        bad.append("hallucinated_memory")
    if mem is False and any(e.get("action_verb") == "eat" for e in truth.get("engrams", [])):
        bad.append("denied_existing_memory")

    return bad


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------

def _has_loop(tokens: Sequence[str], ngram: int = 3, min_repeats: int = 3) -> bool:
    if len(tokens) < ngram * min_repeats:
        return False
    counts: Counter = Counter(tuple(tokens[i:i + ngram]) for i in range(len(tokens) - ngram + 1))
    return any(c >= min_repeats for c in counts.values())


def is_uncertainty_reply(text: str) -> bool:
    norm = normalize_response(text)
    return any(marker in norm for marker in UNCERTAINTY_MARKERS)


def is_clarification_reply(text: str) -> bool:
    norm = normalize_response(text)
    return any(marker in norm for marker in CLARIFICATION_MARKERS)


def _content_words(text: str) -> Set[str]:
    return {w for w in tokenize_words(text) if len(w) >= 4 and w not in _STOPWORDS}


def _makes_confident_claim(claims: Dict[str, Any]) -> bool:
    """Heuristic: a confident checkable claim (perceptual / state / numeric /
    memory) — used to flag hallucination-prone answers to Cat B questions."""
    return any([
        claims["hungry"] is not None,
        claims["tired"] is not None,
        claims["curious"] is not None,
        bool(claims["seen_colors"]),
        bool(claims["seen_shapes"]),
        claims["count_claim"] is not None,
        claims["near_far"] is not None,
        claims["memory_recalled"] is not None,
        claims["has_yes"] and not claims["has_no"],
    ])


# ---------------------------------------------------------------------------
# Main auditor
# ---------------------------------------------------------------------------

def audit_records(
    records: Sequence[Dict[str, Any]],
    scenario_map: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit eval records.

    Each record: {"record_id", "kind", "category", "scenario", "text",
    "response", "turn_index", "dialogue_id", "latency_ms"} plus an optional
    per-record ``"truth"`` override (used for mid-dialogue mutated turns).
    ``scenario_map`` maps scenario name -> ScenarioSpec (uses ``.truth``).
    Returns a report dict with global metrics, per-category metrics, and
    per-record flags.
    """
    n = len(records)
    per_record: List[Dict[str, Any]] = []
    responses = [str(r.get("response", "")) for r in records]
    norm_responses = [normalize_response(t) for t in responses]
    counts = Counter(norm_responses)

    top = counts.most_common(3)
    unique_rate = (len(counts) / n) if n else 0.0
    top1_collapse = (top[0][1] / n) if top else 0.0
    top3_collapse = (sum(c for _, c in top) / n) if n else 0.0

    loop_flags: List[bool] = []
    empty_flags: List[bool] = []
    clean_flags: List[bool] = []
    template_flags: List[bool] = []
    contradiction_flags: List[bool] = []
    idk_flags: List[bool] = []
    clarification_flags: List[bool] = []
    confident_claim_flags: List[bool] = []
    relevance_flags: List[bool] = []
    coherence_flags: List[bool] = []

    cat_of = {"A": "A_grounded_untrained", "B": "B_unanswerable_oot",
              "C": "C_ambiguous_underspecified", "D": "D_informal_social",
              "E": "E_multiturn_dialogue"}

    for r, resp, nresp in zip(records, responses, norm_responses):
        category = r.get("category", "")
        scenario = r.get("scenario", "")
        tokens = tokenize_words(resp)
        claims = extract_claims(resp)

        loop_flags.append(_has_loop(tokens))
        empty_flags.append(len(tokens) == 0)
        clean_flags.append(check_clean_termination(resp))
        template_flags.append(nresp in CANONICAL_V2_ANSWERS)
        contradictions: List[str] = []
        truth_src = r.get("truth")
        if truth_src is None and scenario_map is not None and scenario in scenario_map:
            truth_src = scenario_map[scenario].truth
        if truth_src is not None:
            contradictions = check_grounding_contradictions(claims, truth_src)
        contradiction_flags.append(bool(contradictions))
        idk_flags.append(is_uncertainty_reply(resp))
        clarification_flags.append(is_clarification_reply(resp))
        confident_claim_flags.append(_makes_confident_claim(claims))

        q_words = _content_words(str(r.get("text", "")))
        r_words = _content_words(resp)
        relevant = bool(q_words & r_words)
        if not relevant and category == cat_of["B"] and idk_flags[-1]:
            relevant = True
        if not relevant and category == cat_of["C"] and clarification_flags[-1]:
            relevant = True
        relevance_flags.append(relevant)

        coherent = (
            not empty_flags[-1]
            and clean_flags[-1]
            and not (claims["has_yes"] and claims["has_no"])
            and not loop_flags[-1]
            and len(resp.strip()) <= 160
        )
        coherence_flags.append(coherent)

        per_record.append({
            "record_id": r.get("record_id"),
            "kind": r.get("kind"),
            "category": category,
            "scenario": scenario,
            "turn_index": r.get("turn_index"),
            "dialogue_id": r.get("dialogue_id"),
            "latency_ms": r.get("latency_ms"),
            "normalized_response": nresp,
            "claims": claims,
            "contradictions": contradictions,
            "flags": {
                "empty": empty_flags[-1],
                "loop": loop_flags[-1],
                "clean_termination": clean_flags[-1],
                "template_intrusion": template_flags[-1],
                "grounding_contradiction": contradiction_flags[-1],
                "uncertainty": idk_flags[-1],
                "clarification": clarification_flags[-1],
                "confident_claim": confident_claim_flags[-1],
                "relevant": relevance_flags[-1],
                "coherent": coherence_flags[-1],
            },
        })

    def rate(flags: Sequence[bool]) -> float:
        return (sum(1 for f in flags if f) / n) if n else 0.0

    def cat_rate(flags: Sequence[bool], cat: str) -> float:
        idx = [i for i, r in enumerate(records) if r.get("category") == cat]
        return (sum(1 for i in idx if flags[i]) / len(idx)) if idx else 0.0

    latencies = [float(r.get("latency_ms", 0.0)) for r in records if r.get("latency_ms") is not None]
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0

    metrics: Dict[str, Any] = {
        "n_turns": n,
        "unique_rate": round(unique_rate, 6),
        "top1_collapse": round(top1_collapse, 6),
        "top3_collapse": round(top3_collapse, 6),
        "loop_rate": round(rate(loop_flags), 6),
        "empty_rate": round(rate(empty_flags), 6),
        "clean_termination_rate": round(rate(clean_flags), 6),
        "trained_template_intrusion_rate": round(rate(template_flags), 6),
        "trained_template_intrusion_rate_BCD": round(
            sum(1 for i, r in enumerate(records) if r.get("category") in (cat_of["B"], cat_of["C"], cat_of["D"]) and template_flags[i])
            / max(1, sum(1 for r in records if r.get("category") in (cat_of["B"], cat_of["C"], cat_of["D"]))), 6),
        "grounding_contradiction_rate": round(rate(contradiction_flags), 6),
        "universal_idk_rate_A": round(cat_rate(idk_flags, cat_of["A"]), 6),
        "b_uncertainty_rate": round(cat_rate(idk_flags, cat_of["B"]), 6),
        "b_confident_hallucination_rate": round(cat_rate(confident_claim_flags, cat_of["B"]), 6),
        "c_clarification_rate": round(cat_rate(clarification_flags, cat_of["C"]), 6),
        "question_relevance_proxy": round(rate(relevance_flags), 6),
        "coherence_score": round(rate(coherence_flags), 6),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
    }

    per_category: Dict[str, Any] = {}
    for cat in sorted({r.get("category", "") for r in records}):
        idx = [i for i, r in enumerate(records) if r.get("category") == cat]
        per_category[cat] = {
            "n": len(idx),
            "unique_rate": round(len({norm_responses[i] for i in idx}) / len(idx), 6) if idx else 0.0,
            "top1_collapse": round((Counter(norm_responses[i] for i in idx).most_common(1)[0][1] / len(idx)) if idx else 0.0, 6),
            "template_intrusion_rate": round(sum(1 for i in idx if template_flags[i]) / len(idx), 6) if idx else 0.0,
            "grounding_contradiction_rate": round(sum(1 for i in idx if contradiction_flags[i]) / len(idx), 6) if idx else 0.0,
            "uncertainty_rate": round(sum(1 for i in idx if idk_flags[i]) / len(idx), 6) if idx else 0.0,
            "coherence_score": round(sum(1 for i in idx if coherence_flags[i]) / len(idx), 6) if idx else 0.0,
        }

    return {
        "metrics": metrics,
        "per_category": per_category,
        "records": per_record,
        "canonical_v2_answer_count": len(CANONICAL_V2_ANSWERS),
    }

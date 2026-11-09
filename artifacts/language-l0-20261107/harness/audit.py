"""L0 audit of the terrarium language system — measurement only.

This harness *reads* the runtime through its public API. It does not modify any
file under `mochi/`, does not train anything, and does not promote a checkpoint.
Every number it prints is written to JSON next to the run so the audit document
can cite exact values instead of prose recollections.

Blocks (see docs/LANGUAGE-L0-AUDIT-20261107.md for what each one tests):

  text_path       how caretaker text enters a creature's controller
  tokenization    the ByteLevel prefix-space behaviour of the live tokenizer
  context_window  rolling-window size and what falls out of it
  motor_coupling  whether appended dialogue moves the action distribution
  expression      generated answers under body/cue counterfactuals at fixed tick
  isolation       per-actor separation of context, utterance state, memory
  save_load       whether rolling context survives save/restore
  cost            wall-clock cost of one decision and one utterance
  speech_inputs   what memory and working state contribute to generated speech
  battery         a declared question battery on fresh worlds, raw transcripts

Usage:
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. python \\
      artifacts/language-l0-20261107/harness/audit.py \\
      --checkpoint mvp-0.11 --out artifacts/language-l0-20261107/audit-mvp011.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from mochi.core.physiology import BodyState
from mochi.terrarium.session import TerrariumSession

# Fresh seeds for this instrument. The historical dialogue experiment consumed
# 14000..14031 (development worlds) and 16000..16047 (reserved); nothing in the
# repository uses 17000 and above, so this set is untouched by construction.
PILOT_SEEDS = list(range(17000, 17008))

# Declared body counterfactuals (energy, hunger, fatigue, curiosity).
BODY_PAIRS = {
    "energy_hunger": (
        {"label": "content", "energy": 0.85, "hunger": 0.15, "fatigue": 0.10, "curiosity": 0.55},
        {"label": "hungry", "energy": 0.20, "hunger": 0.90, "fatigue": 0.10, "curiosity": 0.55},
    ),
    "fatigue": (
        {"label": "rested", "energy": 0.60, "hunger": 0.45, "fatigue": 0.05, "curiosity": 0.55},
        {"label": "tired", "energy": 0.60, "hunger": 0.45, "fatigue": 0.85, "curiosity": 0.55},
    ),
}

# Declared questions. `expect` is the answer rule declared BEFORE the run: for a
# body question the hungry/tired condition must contain one of `any` and none of
# `none`, and the compared condition likewise. Open questions carry no declared
# answer rule; their transcripts are reported raw because a lexicon cannot judge
# them, and saying so is part of the measurement.
QUESTIONS = [
    {"id": "hungry_q", "kind": "body", "text": "Are you hungry?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("yes", "hungry", "hunger", "empty", "food", "eat"), "none": ("no",)},
                "content": {"any": ("no", "full", "fine", "ok", "okay", "good", "happy"), "none": ("hungry", "hunger")}}},
    {"id": "feel_q", "kind": "body", "text": "How do you feel?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("hungry", "hunger", "empty", "food", "eat", "tired"), "none": ()},
                "content": {"any": ("full", "fine", "ok", "okay", "good", "happy", "no"), "none": ("hungry", "hunger")}}},
    {"id": "tired_q", "kind": "body", "text": "Are you sleepy?", "pair": "fatigue",
     "expect": {"tired": {"any": ("yes", "sleep", "sleepy", "tired", "rest", "nap"), "none": ("no",)},
                "rested": {"any": ("no", "awake", "fine", "ok", "okay", "good"), "none": ("sleepy", "tired")}}},
    # Fresh phrasings of the same body questions. These are declared as *untrained*
    # wording: if body answers generalize, these pass too; if they do not, the
    # body success was phrasing memorisation.
    {"id": "need_food_q", "kind": "body_fresh", "text": "Do you need food?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("yes", "hungry", "hunger", "empty", "food", "eat"), "none": ("no",)},
                "content": {"any": ("no", "full", "fine", "ok", "okay", "good", "happy"), "none": ("hungry", "hunger")}}},
    {"id": "tired_fresh_q", "kind": "body_fresh", "text": "Are you tired?", "pair": "fatigue",
     "expect": {"tired": {"any": ("yes", "sleep", "sleepy", "tired", "rest", "nap"), "none": ("no",)},
                "rested": {"any": ("no", "awake", "fine", "ok", "okay", "good"), "none": ("sleepy", "tired")}}},
    {"id": "okay_fresh_q", "kind": "body_fresh", "text": "Feeling okay?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("no", "hungry", "hunger", "empty", "food", "tired"), "none": ()},
                "content": {"any": ("yes", "full", "fine", "ok", "okay", "good", "happy", "play"), "none": ("hungry", "hunger")}}},
    {"id": "see_q", "kind": "object", "text": "What do you see?", "pair": None},
    {"id": "front_q", "kind": "object", "text": "What is in front of you?", "pair": None},
    {"id": "did_q", "kind": "action", "text": "What did you just do?", "pair": None},
    {"id": "work_q", "kind": "action", "text": "Did that work?", "pair": None},
    {"id": "greet_q", "kind": "social", "text": "Hi!", "pair": None},
    {"id": "why_q", "kind": "social", "text": "Why?", "pair": None},
]

# Multi-turn chains for the contextual follow-up measurement. The second turn is
# a bare "Why?" that can only be answered from the first answer's referent.
# Declared stoplist for the multi-turn overlap metric: shared function words do
# not show that a follow-up used the previous answer.
CHAIN_STOPWORDS = {
    "what", "you", "your", "the", "and", "that", "this", "why", "for", "with",
    "are", "was", "were", "have", "has", "had", "but", "not", "can", "could",
    "would", "should", "does", "did", "doing", "get", "got", "just", "like",
    "there", "here", "then", "than", "them", "they", "their", "she", "her",
    "him", "his", "its", "our", "out", "into", "about", "over", "some", "any",
    "all", "one", "two", "how", "who", "when", "where", "again", "else",
    "anything", "something", "okay", "yes", "sure", "well", "now", "very",
}

CONTEXT_CHAINS = [
    ["What do you see?", "Why?"],
    ["Are you hungry?", "Why?"],
    ["What did you just do?", "Why?"],
]

MOTOR_UTTERANCES = [
    "Hi!",
    "Hello!",
    "Come here.",
    "Stay there.",
    "Are you hungry?",
    "Go to the berry.",
    "What do you see?",
    "Why?",
]


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tokens_of(session: TerrariumSession) -> List[int]:
    return list(session.brain.context.token_ids)


def _probs(session: TerrariumSession, observation) -> Dict[str, Any]:
    return session.brain.get_action_probabilities(observation)


def _tv(a, b) -> float:
    """Total-variation distance over a verb dict or a target-probability list."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)
    la, lb = list(a), list(b)
    n = max(len(la), len(lb))
    la += [0.0] * (n - len(la))
    lb += [0.0] * (n - len(lb))
    return 0.5 * sum(abs(x - y) for x, y in zip(la, lb))


# Optional trained speech adapter (a plain state_dict saved by the L1 harness).
# When set, every session built by this harness loads it, so the whole battery runs
# against the adapter exactly as it would run against a checkpoint.
ADAPTER_PATH: Optional[str] = None

# Declared scene configurations for this run (empty = the world's own layout).
# The confirmation run must set these so held-out evaluation covers genuinely different
# scenes: config ids are not interchangeable numbers — the generator maps them onto
# counterbalanced shape/colour/focus-identity/focus-direction assignments, and within any
# sixteen consecutive ids each scene is distinct by construction.
SCENE_CONFIGS: List[int] = []
_SCENE_CURSOR = {"index": 0}


def _apply_declared_scene(session: TerrariumSession) -> Optional[int]:
    if not SCENE_CONFIGS:
        return None
    config = SCENE_CONFIGS[_SCENE_CURSOR["index"] % len(SCENE_CONFIGS)]
    _SCENE_CURSOR["index"] += 1
    harness_dir = Path(__file__).resolve().parents[2] / "artifacts" / "language-l1-20261107" / "harness"
    if str(harness_dir) not in sys.path:
        sys.path.insert(0, str(harness_dir))
    import train_speech                              # noqa: PLC0415 - harness-local, lazy
    train_speech.apply_scene(session, config)
    session._scene_config = config
    return config


def _fresh(ckpt: str, seed: int) -> TerrariumSession:
    session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
    _apply_declared_scene(session)
    if ADAPTER_PATH:
        state = torch.load(ADAPTER_PATH, map_location="cpu", weights_only=True)
        session.brain.load_state_dict(state["model"] if "model" in state else state,
                                      strict=False)
        session.brain.to(session.brain.device)
    return session


# --- blocks -----------------------------------------------------------------


def block_text_path(ckpt: str, seed: int = 42) -> Dict[str, Any]:
    session = _fresh(ckpt, seed)
    before = _tokens_of(session)
    observation = session.habitat.get_observation()
    response = session.handle_say("hello there")
    after = _tokens_of(session)
    tokenizer = session.brain.tokenizer
    return {
        "checkpoint": ckpt,
        "seed": seed,
        "tick": int(session.habitat.tick),
        "tokens_before": len(before),
        "tokens_after": len(after),
        "appended_token_ids": after[len(before):],
        "appended_text_decoded": tokenizer.decode(after[len(before):], skip_special_tokens=False),
        "formatted_prompt": "Caretaker: hello there\nMochi:",
        "response": response,
        "response_appended_as": f" {response}\n",
        "context_max_tokens": int(session.brain.context.max_tokens),
        "perceived_entities": [
            {"shape": e.shape.value if hasattr(e.shape, "value") else str(e.shape),
             "color": e.color.value if hasattr(e.color, "value") else str(e.color),
             "distance": round(float(e.distance), 4)}
            for e in observation.perceived_entities
        ],
        "body": {k: round(float(getattr(observation.body_state, k)), 4)
                 for k in ("energy", "hunger", "fatigue", "curiosity")},
    }


def block_tokenization(ckpt: str) -> Dict[str, Any]:
    session = _fresh(ckpt, 42)
    tok = session.brain.tokenizer
    pairs = [
        ("Hi", " Hi"),
        ("Hello!", " Hello!"),
        ("Caretaker: Hi\nMochi:", " Caretaker: Hi\nMochi:"),
    ]
    rows = []
    for a, b in pairs:
        ta = tok.encode(a, add_special_tokens=False)
        tb = tok.encode(b, add_special_tokens=False)
        rows.append({"a": a, "b": b, "a_ids": ta, "b_ids": tb, "identical": ta == tb,
                     "a_decoded_first": tok.decode(ta[:3]) if ta else "",
                     "b_decoded_first": tok.decode(tb[:3]) if tb else ""})
    # Whole-transcript vs segmented append: the runtime appends prompt and reply
    # separately; a training transcript encoded whole must give the same ids.
    transcript = "Caretaker: Hi\nMochi: Hi!\nCaretaker: Are you hungry?\nMochi: Hungry.\n"
    whole = tok.encode(transcript, add_special_tokens=False)
    segmented_ids: List[int] = []
    for piece in ("Caretaker: Hi\nMochi:", " Hi!\n", "Caretaker: Are you hungry?\nMochi:", " Hungry.\n"):
        segmented_ids.extend(tok.encode(piece, add_special_tokens=False))
    # Where the segmented and whole ids diverge, decode both sides so the audit
    # states the mechanism rather than the symptom.
    divergence = []
    for i, (a, b) in enumerate(zip(whole, segmented_ids)):
        if a != b:
            divergence.append({"index": i, "whole_id": a, "whole_text": tok.decode([a]),
                               "segmented_id": b, "segmented_text": tok.decode([b])})
            break
    return {
        "checkpoint": ckpt,
        "tokenizer_add_prefix_space": bool(getattr(tok, "add_prefix_space", False)),
        "first_divergence": divergence[0] if divergence else None,
        "prefix_space_pairs": rows,
        "whole_transcript_ids": whole,
        "segmented_append_ids": segmented_ids,
        "segmented_matches_whole": whole == segmented_ids,
        "segmented_len": len(segmented_ids),
        "whole_len": len(whole),
    }


def block_context_window(ckpt: str, seed: int = 42) -> Dict[str, Any]:
    session = _fresh(ckpt, seed)
    tok = session.brain.tokenizer
    marker = "Caretaker: remember the yellow rock\nMochi:"
    session.brain.context.append_text(marker, tok)
    marker_len = len(session.brain.context)
    filler = "Caretaker: " + ("go on and on " * 40) + "\nMochi:"
    session.brain.context.append_text(filler, tok)
    kept = session.brain.context.token_ids
    marker_ids = tok.encode(marker, add_special_tokens=False)
    marker_survives = marker_ids == kept[:len(marker_ids)] if marker_ids else False
    return {
        "checkpoint": ckpt,
        "max_tokens": int(session.brain.context.max_tokens),
        "marker_tokens": marker_len,
        "after_filler_tokens": len(kept),
        "marker_survives_at_front": bool(marker_survives),
        "decoded_window_head": tok.decode(kept[:12], skip_special_tokens=True),
    }


def block_motor_coupling(ckpt: str, seed: int = 42) -> Dict[str, Any]:
    """Does appended caretaker dialogue move the action distribution?

    The world and body observation are held fixed: every utterance is measured at
    the same tick of a freshly reset world, and the only difference is the rolling
    text context. Raw and post-mask verb probabilities, the selected target and
    the target distribution are all recorded, because a verb change with an
    unchanged target is not the same finding as a target change.
    """
    rows = []
    for utterance in MOTOR_UTTERANCES:
        session = _fresh(ckpt, seed)
        observation = session.habitat.get_observation()
        # Baseline with no text context at all (the context is saved/restored
        # around this measurement so the session state is not left altered).
        saved = list(session.brain.context.token_ids)
        session.brain.context.token_ids = []
        try:
            base = _probs(session, observation)
        finally:
            session.brain.context.token_ids = saved
        response = session.handle_say(utterance)
        with_text = _probs(session, observation)
        rows.append({
            "utterance": utterance,
            "response": response,
            "context_tokens": len(session.brain.context.token_ids),
            "raw_tv": round(_tv(base["raw_verb_probabilities"], with_text["raw_verb_probabilities"]), 6),
            "post_tv": round(_tv(base["post_mask_verb_probabilities"],
                                 with_text["post_mask_verb_probabilities"]), 6),
            "verb_before": base["selected_verb"],
            "verb_after": with_text["selected_verb"],
            "verb_changed": base["selected_verb"] != with_text["selected_verb"],
            "target_before": base["selected_target_id"],
            "target_after": with_text["selected_target_id"],
            "target_changed": base["selected_target_id"] != with_text["selected_target_id"],
            "target_tv": round(_tv(base["target_probabilities"], with_text["target_probabilities"]), 6),
            "post_probs_with_text": {k: round(v, 6) for k, v in
                                     with_text["post_mask_verb_probabilities"].items()},
        })
    return {
        "checkpoint": ckpt,
        "seed": seed,
        "utterances": rows,
        "post_tv_max": max(r["post_tv"] for r in rows),
        "post_tv_mean": round(sum(r["post_tv"] for r in rows) / len(rows), 6),
        "verb_changes": sum(1 for r in rows if r["verb_changed"]),
        "target_changes": sum(1 for r in rows if r["target_changed"]),
        "n": len(rows),
    }


def _set_body(session: TerrariumSession, spec: Dict[str, Any]) -> None:
    creature = session.habitat.primary_creature
    creature.body_state = BodyState(energy=spec["energy"], hunger=spec["hunger"],
                                    fatigue=spec["fatigue"], curiosity=spec["curiosity"])


def _answer(session: TerrariumSession, text: str) -> str:
    return session.handle_say(text)


SHAPE_WORDS = {
    "circle": ("circle", "round", "ball", "berry"),
    "square": ("square", "box", "block", "cube"),
    "triangle": ("triangle", "point", "cone"),
    "star": ("star",),
}
COLOR_WORDS = {
    "red": ("red",), "blue": ("blue",), "green": ("green",), "yellow": ("yellow",),
}
VERB_WORDS = {
    "look": ("look", "see", "watch", "eye"),
    "approach": ("approach", "walk", "toward", "went", "move", "near"),
    "retreat": ("back", "away", "retreat", "flee"),
    "eat": ("eat", "ate", "bite", "taste", "chew", "food"),
    "push": ("push", "shove", "roll", "nudge"),
    "wait": ("wait", "stay", "still", "stop"),
}
OUTCOME_WORDS = {
    "success": ("yes", "worked", "good", "it did", "okay"),
    "rejected_not_edible": ("no", "not", "cannot", "can't", "didn't", "fail", "nope"),
}
GREETING_WORDS = ("hi", "hello", "hey", "hiya")


def _cue_words(entity) -> Dict[str, Any]:
    shape = entity.shape.value if hasattr(entity.shape, "value") else str(entity.shape)
    color = entity.color.value if hasattr(entity.color, "value") else str(entity.color)
    return {"shape": shape, "color": color,
            "shape_words": SHAPE_WORDS.get(shape, ()), "color_words": COLOR_WORDS.get(color, ())}


# Fresh phrasings for the L1 candidate (declared 2026-11-07, before the run).
# Rules are the same declared lexicons and the same scoring code as QUESTIONS; only
# the wording is new. None of these strings occur in the L1 training dataset, so a
# pass here cannot be phrasing memorisation of the training rows.
CANDIDATE_FRESH_QUESTIONS = [
    {"id": "rumbly_q", "kind": "body_fresh", "text": "Got a rumbly tummy?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("yes", "hungry", "hunger", "empty", "food", "eat"), "none": ("no",)},
                "content": {"any": ("no", "full", "fine", "ok", "okay", "good"), "none": ("hungry", "hunger")}}},
    {"id": "snack_q", "kind": "body_fresh", "text": "Could you use a snack?", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("yes", "hungry", "hunger", "empty", "food", "eat"), "none": ("no",)},
                "content": {"any": ("no", "full", "fine", "ok", "okay", "good"), "none": ("hungry", "hunger")}}},
    {"id": "eyes_heavy_q", "kind": "body_fresh", "text": "Are your eyes heavy?", "pair": "fatigue",
     "expect": {"tired": {"any": ("yes", "sleep", "sleepy", "tired", "rest", "nap"), "none": ("no",)},
                "rested": {"any": ("no", "awake", "fine", "ok", "okay", "good"), "none": ("sleepy", "tired")}}},
    {"id": "doing_q", "kind": "body_fresh", "text": "Tell me how you're doing.", "pair": "energy_hunger",
     "expect": {"hungry": {"any": ("hungry", "hunger", "empty", "food", "eat"), "none": ()},
                "content": {"any": ("full", "fine", "ok", "okay", "good", "happy"), "none": ("hungry", "hunger")}}},
    {"id": "around_q", "kind": "object", "text": "Can you tell me what's around you?", "pair": None},
    {"id": "name_one_q", "kind": "object", "text": "Name one thing you see.", "pair": None},
    {"id": "try_q", "kind": "action", "text": "What did you just try?", "pair": None},
    {"id": "well_q", "kind": "action", "text": "Did it go well?", "pair": None},
    {"id": "hey_q", "kind": "social", "text": "Hey there!", "pair": None},
    {"id": "morning_q", "kind": "social", "text": "Good morning!", "pair": None},
]


def block_expression(ckpt: str, questions: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Generated answers under declared counterfactuals, scored by declared lexicons.

    Four question kinds, each with its own fixed setup and its own declared
    scoring rule (see the protocol document):

      body    same scene, same tick, same question; only the body differs. Scored
              `state_directed` when the hungry/tired answer contains a word from
              its declared family and the content answer does not.
      object  fixed scene at tick 0. Scored `names_visible_cue` when the answer
              mentions a shape/colour word of an entity the creature actually
              perceived, and mentions no shape/colour that is not visible.
      action  after the creature has actually attempted an action. Scored
              `refers_to_attempt` when the answer mentions the performed verb or
              an outcome word matching the recorded status.
      social  greeting and a bare `Why?`. Scored `greeting_ok` for greetings.
    """
    questions = questions or QUESTIONS
    body_rows, object_rows, action_rows, social_rows = [], [], [], []

    # --- body counterfactuals -------------------------------------------------
    for pair_name, pair in BODY_PAIRS.items():
        for q in [x for x in questions if x.get("pair") == pair_name]:
            for seed in PILOT_SEEDS:
                conditions = []
                for spec in pair:
                    session = _fresh(ckpt, seed)
                    _set_body(session, spec)
                    obs = session.habitat.get_observation()
                    response = _answer(session, q["text"])
                    conditions.append({
                        "label": spec["label"],
                        "body": {k: round(float(getattr(obs.body_state, k)), 4)
                                 for k in ("energy", "hunger", "fatigue", "curiosity")},
                        "response": response,
                    })
                first, second = conditions[0], conditions[1]
                a, b = first["response"].lower(), second["response"].lower()
                rule = q["expect"]

                def conforms(text_low, spec):
                    hit = any(w in text_low for w in spec["any"])
                    bad = any(w in text_low for w in spec["none"])
                    return hit and not bad

                ok_a = conforms(a, rule[first["label"]])
                ok_b = conforms(b, rule[second["label"]])
                body_rows.append({
                    "seed": seed, "question": q["text"], "pair": pair_name,
                    "kind": q["kind"],
                    "conditions": conditions,
                    "pair_differs": a != b,
                    "state_directed": ok_a and ok_b,
                    "conforms": {"first": ok_a, "second": ok_b},
                })

    # --- object questions at a fixed scene ------------------------------------
    for seed in PILOT_SEEDS:
        session = _fresh(ckpt, seed)
        obs = session.habitat.get_observation()
        visible = [_cue_words(e) for e in obs.perceived_entities]
        for q in [x for x in questions if x["kind"] == "object"]:
            session = _fresh(ckpt, seed)
            response = _answer(session, q["text"])
            low = response.lower()
            shape_hits = [c["shape"] for c in visible if any(w in low for w in c["shape_words"])]
            color_hits = [c["color"] for c in visible if any(w in low for w in c["color_words"])]
            all_shapes = {c["shape"] for c in visible}
            all_colors = {c["color"] for c in visible}
            claimed_shape = [s for s, words in SHAPE_WORDS.items() if any(w in low for w in words)]
            claimed_color = [c for c, words in COLOR_WORDS.items() if any(w in low for w in words)]
            object_rows.append({
                "seed": seed, "question": q["text"], "response": response,
                "visible": visible,
                "shape_hits": shape_hits, "color_hits": color_hits,
                "names_visible_cue": bool(shape_hits or color_hits),
                "claims_unseen_shape": [s for s in claimed_shape if s not in all_shapes],
                "claims_unseen_color": [c for c in claimed_color if c not in all_colors],
            })

    # --- action questions after a real attempted action -----------------------
    for seed in PILOT_SEEDS:
        session = _fresh(ckpt, seed)
        attempted = None
        for _ in range(24):
            session.step_cognition()
            ws = session.habitat.primary_creature.working_state
            if ws.last_action is not None:
                attempted = {
                    "verb": ws.last_action.value if hasattr(ws.last_action, "value") else str(ws.last_action),
                    "shape": ws.last_target_shape.value if hasattr(ws.last_target_shape, "value") else str(ws.last_target_shape),
                    "color": ws.last_target_color.value if hasattr(ws.last_target_color, "value") else str(ws.last_target_color),
                    "status": ws.last_outcome_status.value if hasattr(ws.last_outcome_status, "value") else str(ws.last_outcome_status),
                    "ticks_since": int(ws.ticks_since_action),
                }
                break
        for q in [x for x in questions if x["kind"] == "action"]:
            response = session.handle_say(q["text"])
            low = response.lower()
            verb_words = VERB_WORDS.get((attempted or {}).get("verb", ""), ())
            status = (attempted or {}).get("status", "")
            outcome = OUTCOME_WORDS.get(status, ())
            action_rows.append({
                "seed": seed, "question": q["text"], "response": response,
                "attempted": attempted,
                "refers_to_attempt": any(w in low for w in verb_words),
                "refers_to_outcome": any(w in low for w in outcome),
            })

    # --- social ---------------------------------------------------------------
    for seed in PILOT_SEEDS:
        for q in [x for x in questions if x["kind"] == "social"]:
            session = _fresh(ckpt, seed)
            response = _answer(session, q["text"])
            social_rows.append({
                "seed": seed, "question": q["text"], "response": response,
                "greeting_ok": any(w in response.lower() for w in GREETING_WORDS),
            })

    def rate(rows, key):
        n = len(rows)
        return {"count": sum(1 for r in rows if r.get(key)), "n": n,
                "rate": round(sum(1 for r in rows if r.get(key)) / n, 4) if n else None}

    return {
        "checkpoint": ckpt,
        "body": {"rows": body_rows, "pair_differs": rate(body_rows, "pair_differs"),
                 "state_directed": rate(body_rows, "state_directed"),
                 # Split by declared question *kind*, not by a hardcoded text list:
                 # a hardcoded list silently reports 0/0 for any other question set.
                 "state_directed_trained": rate([r for r in body_rows
                                                 if r.get("kind") == "body"], "state_directed"),
                 "state_directed_fresh": rate([r for r in body_rows
                                               if r.get("kind") == "body_fresh"], "state_directed")},
        "object": {"rows": object_rows, "names_visible_cue": rate(object_rows, "names_visible_cue"),
                   "claims_unseen": sum(1 for r in object_rows
                                        if r["claims_unseen_shape"] or r["claims_unseen_color"])},
        "action": {"rows": action_rows, "refers_to_attempt": rate(action_rows, "refers_to_attempt"),
                   "refers_to_outcome": rate(action_rows, "refers_to_outcome")},
        "social": {"rows": social_rows,
                   # Count every greeting row, not only the literal string "Hi!".
                   "greeting_ok": rate([r for r in social_rows if r["question"].strip().lower() != "why?"],
                                       "greeting_ok")},
    }


def block_isolation(ckpt: str, seed: int = 42) -> Dict[str, Any]:
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(checkpoint_path=ckpt, seed=seed, count=2)
    if ADAPTER_PATH:
        state = torch.load(ADAPTER_PATH, map_location="cpu", weights_only=True)
        for actor in session.runtime.actors:
            actor.cognition.brain.load_state_dict(state["model"] if "model" in state else state,
                                                  strict=False)
            actor.cognition.brain.to(actor.cognition.brain.device)
    actors = session.runtime.actors
    a, b = actors[0], actors[1]
    b_ctx_before = list(b.cognition.brain.context.token_ids)
    b_bank_before = len(b.cognition.memory_bank)
    response = session.handle_say("hello", actor=a)
    return {
        "checkpoint": ckpt,
        "seed": seed,
        "actors": [x.id for x in actors],
        "a_ctx_after": len(a.cognition.brain.context.token_ids),
        "b_ctx_before": len(b_ctx_before),
        "b_ctx_after": len(b.cognition.brain.context.token_ids),
        "b_ctx_unchanged": list(b.cognition.brain.context.token_ids) == b_ctx_before,
        "a_last_utterance": a.cognition.last_mochi_utterance,
        "b_last_utterance": b.cognition.last_mochi_utterance,
        "b_utterance_none": b.cognition.last_mochi_utterance is None,
        "b_bank_before": b_bank_before,
        "b_bank_after": len(b.cognition.memory_bank),
        "a_bank_after": len(a.cognition.memory_bank),
        "response": response,
    }


def block_save_load(ckpt: str, seed: int = 42, tmpdir: str = "/tmp") -> Dict[str, Any]:
    session = _fresh(ckpt, seed)
    session.handle_say("hello there")
    session.handle_say("are you hungry?")
    tokens_before = _tokens_of(session)
    utterance_before = session.last_caretaker_utterance
    path = os.path.join(tmpdir, "language-l0-saveload.pt")
    session.dispatch_command({"command": "save_world", "filepath": path})
    reloaded = _fresh(ckpt, seed)
    reloaded.dispatch_command({"command": "load_world", "filepath": path})
    tokens_after = _tokens_of(reloaded)
    # Same question on the reloaded context: the response must be reproducible if
    # context and observation were restored exactly.
    obs_before = session.habitat.get_observation()
    obs_after = reloaded.habitat.get_observation()
    utterance_after = reloaded.last_caretaker_utterance
    resp_session = session.handle_say("what do you see?")
    resp_reloaded = reloaded.handle_say("what do you see?")
    return {
        "checkpoint": ckpt,
        "tokens_before": len(tokens_before),
        "tokens_after": len(tokens_after),
        "tokens_identical": tokens_before == tokens_after,
        "utterance_before": utterance_before,
        "utterance_after": utterance_after,
        "utterance_restored": utterance_before == utterance_after,
        "body_before": {k: round(float(getattr(obs_before.body_state, k)), 6)
                        for k in ("energy", "hunger", "fatigue", "curiosity")},
        "body_after": {k: round(float(getattr(obs_after.body_state, k)), 6)
                       for k in ("energy", "hunger", "fatigue", "curiosity")},
        "response_pre_save": resp_session,
        "response_after_load": resp_reloaded,
        "response_reproducible": resp_session == resp_reloaded,
    }


def block_cost(ckpt: str, seed: int = 42, repeats: int = 5) -> Dict[str, Any]:
    session = _fresh(ckpt, seed)
    observation = session.habitat.get_observation()
    decision_ms, say_ms = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        session.brain.decide(observation)
        decision_ms.append((time.perf_counter() - t0) * 1000.0)
    for i in range(repeats):
        t0 = time.perf_counter()
        session.handle_say(f"hello {i}")
        say_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "checkpoint": ckpt,
        "repeats": repeats,
        "decision_ms_mean": round(sum(decision_ms) / len(decision_ms), 2),
        "decision_ms_max": round(max(decision_ms), 2),
        "say_ms_mean": round(sum(say_ms) / len(say_ms), 2),
        "say_ms_max": round(max(say_ms), 2),
        "params": int(session.brain.parameter_count()),
        "trainable_params": int(session.brain.trainable_parameter_count()),
    }


def block_speech_inputs(ckpt: str, seed: int = 42) -> Dict[str, Any]:
    """What memory and working state contribute to a generated utterance."""
    session = _fresh(ckpt, seed)
    observation = session.habitat.get_observation()
    question = "What do you see?"
    # 1. empty memory, default working state
    text_plain = session.brain.generate_grounded_speech(observation, max_new_tokens=16,
                                                       temperature=0.0, current_question=question)
    # 2. memory prefix forced off (same observation and context)
    text_no_mem = session.brain.generate_grounded_speech(observation, max_new_tokens=16,
                                                        temperature=0.0, current_question=question,
                                                        explicit_memories=[])
    # 3. with a real engram: step until a memory exists, then ask again
    steps = 0
    while len(session.memory_bank) == 0 and steps < 40:
        session.step_cognition()
        steps += 1
    obs2 = session.habitat.get_observation()
    text_with_mem = session.brain.generate_grounded_speech(obs2, max_new_tokens=16,
                                                          temperature=0.0, current_question=question)
    return {
        "checkpoint": ckpt,
        "question": question,
        "plain": text_plain,
        "memory_disabled": text_no_mem,
        "plain_vs_disabled_identical": text_plain == text_no_mem,
        "memory_size_after_steps": len(session.memory_bank),
        "steps_to_first_engram": steps,
        "with_memory": text_with_mem,
        "with_memory_vs_plain_identical": text_with_mem == text_plain,
    }


def block_battery(ckpt: str) -> Dict[str, Any]:
    """Declared question battery: raw transcripts on fresh worlds, no scoring judge."""
    rows = []
    for q in QUESTIONS:
        per_world = []
        for seed in PILOT_SEEDS[:4]:
            session = _fresh(ckpt, seed)
            response = session.handle_say(q["text"])
            per_world.append({"seed": seed, "response": response})
        rows.append({"id": q["id"], "kind": q["kind"], "question": q["text"], "answers": per_world})
    return {
        "checkpoint": ckpt,
        "questions": rows,
        "empty_answers": sum(1 for r in rows for a in r["answers"] if not a["response"].strip()),
    }


def block_context_chain(ckpt: str) -> Dict[str, Any]:
    """Two-turn exchanges: does a bare `Why?` use the preceding answer?

    The declared metric is lexical overlap between the opener's answer and the
    Why answer: `why_uses_opener` is true when the two share at least one content
    word of three or more characters. That is a weak instrument and is reported
    as such; the raw transcripts are the evidence that matters.
    """
    rows = []
    for chain in CONTEXT_CHAINS:
        for seed in PILOT_SEEDS:
            session = _fresh(ckpt, seed)
            turns = []
            for text in chain:
                response = session.handle_say(text)
                turns.append({"question": text, "response": response,
                              "context_tokens_after": len(session.brain.context.token_ids)})
            first_words = {w.strip(".,!?") for w in turns[0]["response"].lower().split()
                           if len(w) >= 3 and w.strip(".,!?") not in CHAIN_STOPWORDS}
            why_words = {w.strip(".,!?") for w in turns[1]["response"].lower().split()
                         if len(w) >= 3 and w.strip(".,!?") not in CHAIN_STOPWORDS}
            rows.append({
                "seed": seed, "turns": turns,
                "shared_words": sorted(first_words & why_words),
                "why_uses_opener": bool(first_words & why_words),
            })
    n = len(rows)
    return {
        "checkpoint": ckpt,
        "rows": rows,
        "why_uses_opener": {"count": sum(1 for r in rows if r["why_uses_opener"]), "n": n,
                            "rate": round(sum(1 for r in rows if r["why_uses_opener"]) / n, 4)},
    }


BLOCKS = {
    "text_path": block_text_path,
    "tokenization": block_tokenization,
    "context_window": block_context_window,
    "motor_coupling": block_motor_coupling,
    "expression": block_expression,
    "fresh": lambda ckpt: block_expression(ckpt, CANDIDATE_FRESH_QUESTIONS),
    "isolation": block_isolation,
    "save_load": block_save_load,
    "cost": block_cost,
    "speech_inputs": block_speech_inputs,
    "battery": block_battery,
    "context_chain": block_context_chain,
}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="mvp-0.11")
    parser.add_argument("--out", default=None)
    parser.add_argument("--blocks", default=",".join(BLOCKS))
    parser.add_argument("--adapter", default=None,
                        help="trained speech adapter state_dict to load into every session")
    parser.add_argument("--scene-configs", default="none",
                        choices=("none", "design", "confirmatory"),
                        help="declare which scene config ids _fresh applies, cycled in call "
                             "order; 'confirmatory' uses the withheld range 9000..9015")
    args = parser.parse_args(argv)

    from mochi.checkpoints import resolve_checkpoint
    ckpt_path = resolve_checkpoint(checkpoint_id=args.checkpoint, allow_download=False)
    if not Path(ckpt_path).exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    global ADAPTER_PATH
    ADAPTER_PATH = args.adapter
    global SCENE_CONFIGS
    if args.scene_configs != "none":
        harness_dir = Path(__file__).resolve().parents[2] / "artifacts" / "language-l1-20261107" / "harness"
        if str(harness_dir) not in sys.path:
            sys.path.insert(0, str(harness_dir))
        import train_speech                          # noqa: PLC0415 - harness-local, lazy
        SCENE_CONFIGS = list(getattr(train_speech, f"{args.scene_configs.upper()}_SCENE_CONFIGS"))
        print(f"[scenes] declared {len(SCENE_CONFIGS)} {args.scene_configs} scene configs: "
              f"{SCENE_CONFIGS[:4]}...", flush=True)
    selected = [b.strip() for b in args.blocks.split(",") if b.strip()]
    result: Dict[str, Any] = {
        "checkpoint_id": args.checkpoint,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "ancestor": "qyxu1994/instanton-childes-heavy",
        "adapter": args.adapter,
        "adapter_sha256": _sha256(args.adapter) if args.adapter else None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pilot_seeds": PILOT_SEEDS,
        "questions": QUESTIONS,
        "body_pairs": {k: list(v) for k, v in BODY_PAIRS.items()},
        "scene_config_declaration": args.scene_configs,
        "scene_configs": list(SCENE_CONFIGS),
        "scene_pairing": "each _fresh() call takes the next declared config id in order",
        "blocks": {},
    }
    for name in selected:
        t0 = time.perf_counter()
        print(f"[block] {name} ...", flush=True)
        try:
            result["blocks"][name] = BLOCKS[name](str(ckpt_path))
        except Exception as err:  # keep the audit honest: record the failure
            result["blocks"][name] = {"error": f"{type(err).__name__}: {err}"}
        print(f"[block] {name} done in {time.perf_counter() - t0:.1f}s", flush=True)

    out = Path(args.out) if args.out else Path(
        f"artifacts/language-l0-20261107/audit-{args.checkpoint.replace('.', '').replace('-', '')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[written] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

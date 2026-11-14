"""Unit tests for the bounded speech-generalization repair dataset
(``experiments/open_ended_speech/train_repaired.py``).

Covers:
- all 5 blocks (Block1..Block5) present with balanced representation and cleanly
  mixed ``is_sensory_grounded`` flags;
- ``_assert_zero_leakage`` passes: zero normalized-question overlap with
  ``HELD_OUT_PARAPHRASES`` (+ battery runtime f-strings over ``HELD_OUT_CUES``),
  the open split (``prompts.py``) AND the frozen blind split
  (``blind_prompts.py``);
- zero privileged tokens (``entity_type`` / ``is_edible`` / ``nutrition``) in
  any prompt-side text, and perceived entities carry only DEV_CUES with
  non-privileged TOY / is_edible=False placeholders;
- deterministic rebuild under the same seed;
- ``train_repaired.py --dry-run`` exits 0 cleanly (and never prints blind
  strings).

CPU-only, offline, fast (no model checkpoint is loaded).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.open_ended_speech import blind_prompts, prompts as open_prompts
from experiments.open_ended_speech.train_repaired import (
    BLOCK_FRACTIONS,
    OOD_QUESTIONS,
    PRIVILEGED_TOKENS,
    _assert_zero_leakage,
    _context_caretaker_questions,
    _held_out_forbidden_set,
    _norm,
    build_repaired_dataset,
)
from experiments.speech_grounding.battery import DEV_CUES, HELD_OUT_CUES
from mochi.core.entities import EntityType


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def examples():
    return build_repaired_dataset(seed=20261115, n_examples=1200)


def _all_question_strings(examples):
    """Normalized question strings incl. caretaker lines inside context_text."""
    out = set()
    for ex in examples:
        out.add(_norm(ex.question))
        for q in _context_caretaker_questions(ex.context_text):
            out.add(_norm(q))
    return out


# ---------------------------------------------------------------------------
# Block structure & balance
# ---------------------------------------------------------------------------

def test_all_five_blocks_present_and_balanced(examples):
    blocks = {name: 0 for name, _ in BLOCK_FRACTIONS}
    for ex in examples:
        assert ex.block in blocks
        blocks[ex.block] += 1
    assert set(blocks) == {"Block1", "Block2", "Block3", "Block4", "Block5"}
    n = len(examples)
    assert n == 1200
    for name, frac in BLOCK_FRACTIONS:
        got = blocks[name] / n
        assert abs(got - frac) <= 0.02, f"{name}: {got:.3f} vs target {frac:.2f}"


def test_grounded_flags_mixed_cleanly(examples):
    by_block: dict = {name: {"True": 0, "False": 0} for name, _ in BLOCK_FRACTIONS}
    for ex in examples:
        assert isinstance(ex.is_sensory_grounded, bool)
        by_block[ex.block][str(ex.is_sensory_grounded)] += 1
    # Grounded blocks are fully grounded; OOD block fully ungrounded.
    assert by_block["Block1"]["False"] == 0
    assert by_block["Block2"]["False"] == 0
    assert by_block["Block3"]["True"] == 0
    # Blocks 4 & 5 mix both flags cleanly.
    assert by_block["Block4"]["True"] > 0 and by_block["Block4"]["False"] > 0
    assert by_block["Block5"]["True"] > 0 and by_block["Block5"]["False"] > 0
    # Overall mix.
    total_true = sum(1 for ex in examples if ex.is_sensory_grounded)
    assert 0 < total_true < len(examples)


def test_block3_has_at_least_65_ood_prompts():
    assert len(OOD_QUESTIONS) >= 65


# ---------------------------------------------------------------------------
# Zero leakage
# ---------------------------------------------------------------------------

def test_assert_zero_leakage_passes(examples):
    # Must not raise.
    _assert_zero_leakage(examples)


def test_questions_disjoint_from_held_out_open_and_blind(examples):
    own = _all_question_strings(examples)
    held_out = _held_out_forbidden_set()
    open_set = {_norm(q) for q in open_prompts.all_question_strings()}
    blind_set = {_norm(q) for q in blind_prompts.all_blind_question_strings()}
    assert own.isdisjoint(held_out), f"held-out collisions: {len(own & held_out)}"
    assert own.isdisjoint(open_set), f"open collisions: {len(own & open_set)}"
    assert own.isdisjoint(blind_set), f"blind collisions: {len(own & blind_set)}"


def test_blind_failure_message_never_contains_blind_strings(examples):
    # Tamper one question to collide with the blind set; the raised message must
    # contain only count + sha256, never the blind string itself.
    import copy
    blind_q = blind_prompts.all_blind_question_strings()[0]
    tampered = [copy.copy(ex) for ex in examples[:1]]
    tampered[0].question = blind_q
    with pytest.raises(AssertionError) as excinfo:
        _assert_zero_leakage(tampered)
    msg = str(excinfo.value)
    assert blind_q not in msg
    assert "sha256=" in msg


# ---------------------------------------------------------------------------
# Privileged-label hygiene
# ---------------------------------------------------------------------------

def test_zero_privileged_tokens_in_prompt_text(examples):
    for ex in examples:
        encoded_prompt = f"{ex.context_text}Caretaker: {ex.question}\nMochi:"
        blob = " ".join([ex.question, ex.target, ex.context_text, encoded_prompt]).lower()
        for tok in PRIVILEGED_TOKENS:
            assert tok not in blob, f"privileged token {tok!r} in {ex.block}:{ex.category}"


def test_entities_use_dev_cues_and_neutral_placeholders(examples):
    dev = set(DEV_CUES)
    held = set(HELD_OUT_CUES)
    for ex in examples:
        for ent in ex.observation.perceived_entities:
            assert (ent.shape, ent.color) in dev
            assert (ent.shape, ent.color) not in held
            assert ent.entity_type == EntityType.TOY
            assert ent.is_edible is False


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_dataset_build_is_deterministic():
    a = build_repaired_dataset(seed=20261115, n_examples=300)
    b = build_repaired_dataset(seed=20261115, n_examples=300)
    assert [(e.block, e.category, e.question, e.target, e.is_sensory_grounded) for e in a] == [
        (e.block, e.category, e.question, e.target, e.is_sensory_grounded) for e in b
    ]


# ---------------------------------------------------------------------------
# CLI dry-run
# ---------------------------------------------------------------------------

def test_dry_run_cli_exits_zero_cleanly():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, "experiments/open_ended_speech/train_repaired.py",
         "--dry-run", "--n-examples", "400"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=280,
    )
    assert proc.returncode == 0, f"dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "zero-leakage: OK" in proc.stdout
    # The blind set must never be printed, even on success.
    for q in blind_prompts.all_blind_question_strings():
        assert q not in proc.stdout
        assert q not in proc.stderr

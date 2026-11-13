"""Regression tests for the L1 dataset-variance census.

An independent review of PR #44 found that the first L1 training set used 160 rows
that collapsed to 20 distinct `(observation, question, target)` triples across six
distinct observations, and that its follow-up rows carried no preceding turn. Both
defects are invisible to a row count and were invisible to the harness that built
the data.

These tests pin the checker's behaviour, not the dataset's quality:

- the committed 2026-11-07 dataset must FAIL the declared census with the expected
  named reasons (a dataset that trains constants is rejected before training);
- a synthetic varied dataset with the same block families must PASS;
- follow-up rows without a `preceded_by` turn must be rejected even when their
  target/observation variance is otherwise fine.

A second review found three further blockers in the L1v2 builder, and these tests pin
them too, against the *real* defective artefacts preserved from that round:

- one identical input supervising three different facts (the builder reused a session's
  final observation for every attempt it had collected);
- follow-up rows that were answerable from the body alone, so they could not measure
  history use at all;
- a dataset artefact that described 154 rows while the trained report described 156.

Nothing here loads a model or runs a simulation: the census is pure JSON arithmetic.
The report-level parity assertions read evidence produced by the harness run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
L1_HARNESS = REPO_ROOT / "artifacts" / "language-l1-20261107" / "harness"
L1_ARTEFACTS = REPO_ROOT / "artifacts" / "language-l1-20261107"

sys.path.insert(0, str(L1_HARNESS))

import census  # noqa: E402


def _load_recorded() -> list[dict]:
    path = L1_ARTEFACTS / "dataset.json"
    if not path.exists():
        pytest.skip(f"recorded dataset not present at {path}")
    return json.loads(path.read_text())["rows"]


def _varied_dataset() -> list[dict]:
    """A minimal dataset that satisfies every declared family rule."""
    rows: list[dict] = []
    shapes = [("circle", "red"), ("square", "blue"), ("triangle", "green"), ("star", "yellow")]
    verbs = [("approach", "success"), ("eat", "rejected_not_edible"), ("push", "success")]
    bodies = [("content", "No."), ("hungry", "Yes."), ("rested", "No."), ("tired", "Yes.")]

    for i in range(20):
        obs = f"obs-{i:03d}"
        seed = 18000 + i
        shape, colour = shapes[i % len(shapes)]
        verb, status = verbs[i % len(verbs)]
        label, answer = bodies[i % len(bodies)]
        rows.append({"seed": seed, "observation_sha256": obs, "condition": "scene",
                     "question": "What do you see?", "target": f"I see a {colour} {shape}."})
        rows.append({"seed": seed, "observation_sha256": f"{obs}-b", "condition": "attempt:" + verb,
                     "question": "What did you just try?", "target": f"I tried to {verb} it."})
        rows.append({"seed": seed, "observation_sha256": f"{obs}-c", "condition": "outcome:" + status,
                     "question": "Did that work?",
                     "target": "It worked." if status == "success" else "It did not work."})
        rows.append({"seed": seed, "observation_sha256": f"{obs}-d", "condition": label,
                     "question": "Are you hungry?", "target": answer})
        rows.append({"seed": seed, "observation_sha256": f"{obs}-e", "condition": "social",
                     "question": "Hi!", "target": f"Hi{i}!"})
        # A follow-up must be one half of a paired contextual counterfactual: identical
        # observation and question, different preceding exchange, different answer.
        other_shape, other_colour = shapes[(i + 1) % len(shapes)]
        rows.append({"seed": seed, "observation_sha256": f"{obs}-f", "condition": "follow_up:near",
                     "question": "Is it near you?", "target": "Yes, it is near me.",
                     "preceded_by": {"question": "What do you see?",
                                     "answer": f"I see a {colour} {shape}."}})
        rows.append({"seed": seed, "observation_sha256": f"{obs}-f", "condition": "follow_up:far",
                     "question": "Is it near you?", "target": "No, it is far away.",
                     "preceded_by": {"question": "What do you see?",
                                     "answer": f"I see a {other_colour} {other_shape}."}})
    return rows


def test_recorded_dataset_fails_census():
    """The 2026-11-07 L1 dataset must be rejected, for the reasons the review found."""
    rows = _load_recorded()
    verdict = census.check(rows)

    assert verdict["pass"] is False
    c = verdict["census"]
    assert c["rows"] == 160
    assert c["distinct_seeds"] == 8
    assert c["distinct_observations"] < 8
    assert c["effective_size"] < census.MIN_EFFECTIVE_ROWS

    reasons = " | ".join(verdict["reasons"])
    assert "effective size" in reasons
    assert "distinct observations" in reasons
    assert "duplicate fraction" in reasons
    assert "supervision is constant" in reasons
    assert "inputs do not vary" in reasons

    # No follow-up row carried the turn it followed: the answer could not have been
    # conditioned on anything but body state, so it was never a follow-up example.
    assert "no `preceded_by` turn" in reasons


def test_recorded_dataset_blocks_are_degenerate():
    """Name the exact constant blocks, so the diagnosis stays checkable."""
    blocks = census.census(_load_recorded())["blocks"]
    assert blocks["scene"]["distinct_targets"] == 2
    assert blocks["scene"]["distinct_observations"] == 1
    assert blocks["attempt"]["distinct_targets"] == 1
    assert blocks["outcome"]["distinct_targets"] == 1
    assert blocks["body"]["distinct_observations"] == 4


def test_varied_dataset_passes():
    verdict = census.check(_varied_dataset())
    assert verdict["pass"] is True, verdict["reasons"]


def test_missing_preceded_by_is_rejected_even_when_variance_is_fine():
    rows = _varied_dataset()
    for i, row in enumerate(rows):
        if str(row["condition"]).startswith("follow_up"):
            rows[i] = {k: v for k, v in row.items() if k != "preceded_by"}
            break
    verdict = census.check(rows)
    assert verdict["pass"] is False
    assert any("no `preceded_by` turn" in r for r in verdict["reasons"])


def test_assert_varied_raises_before_training():
    with pytest.raises(ValueError) as exc:
        census.assert_varied(_load_recorded())
    assert "dataset failed variance census" in str(exc.value)


# --------------------------------------------------------------------------------------
# Second review: contradiction, history, and artefact/evidence consistency
# --------------------------------------------------------------------------------------

DEFECTIVE_REPORT = L1_ARTEFACTS / "report-v2-smoke-defective-20261108.json"
CURRENT_DATASET = L1_ARTEFACTS / "dataset-v2.json"
CURRENT_REPORT = L1_ARTEFACTS / "report-v2-smoke.json"


def _load(path: Path) -> dict:
    if not path.exists():
        pytest.skip(f"artefact not present at {path}")
    return json.loads(path.read_text())


def test_defective_smoke_evidence_shows_one_input_supervising_three_facts():
    """The real conflicting rows from the round the review rejected.

    The builder collected several attempts from a session, then encoded every one of
    them over that session's *final* observation. Seed 17500 therefore taught
    `What did you just try?` three different answers for one identical input.
    """
    report = _load(DEFECTIVE_REPORT)
    verdict = census.check(report["dataset"])

    assert verdict["pass"] is False
    conflict = next((g for g in verdict["contradictions"]
                     if g["observation_sha256"] == "63c2c32557e02afc"
                     and g["question"] == "What did you just try?"), None)
    assert conflict is not None, [g["question"] for g in verdict["contradictions"][:5]]
    assert conflict["rows"] == 3
    assert len(conflict["facts"]) == 3
    assert any("eat" in f for f in conflict["facts"])
    assert any("approach" in f for f in conflict["facts"])
    assert any("wait" in f for f in conflict["facts"])

    # The review counted 19 conflicting input/question pairs by hand; that count is exact.
    # The checker finds 43 groups on this fact-less artefact because the scene block's two
    # templates look like different facts to the legacy fallback. 19 real + 24 artefacts.
    genuine = [g for g in verdict["contradictions"]
               if g["question"] in ("What did you just try?", "Did that work?")]
    assert len(genuine) == 19
    assert sum(1 for g in genuine if g["question"] == "What did you just try?") == 12
    assert sum(1 for g in genuine if g["question"] == "Did that work?") == 7
    assert len(verdict["contradictions"]) == 43


def test_current_v2_dataset_has_no_contradictions_and_declares_facts():
    dataset = _load(CURRENT_DATASET)
    verdict = census.check(dataset["rows"], require_fact=True)

    assert verdict["pass"] is True, verdict["reasons"]
    assert verdict["contradictions"] == []
    assert verdict["missing_fact"] == 0
    # Paraphrase tolerance is real: several wordings of one fact are present and are
    # *not* treated as contradictions.
    assert len(verdict["paraphrases"]) >= 1
    reasons = " | ".join(verdict["reasons"]) if verdict["reasons"] else ""
    assert "contradiction" not in reasons


def test_attempt_and_outcome_frames_are_per_attempt():
    """Each attempt row must carry the frame that followed *that* attempt."""
    dataset = _load(CURRENT_DATASET)
    rows = dataset["rows"]
    attempts = [r for r in rows if str(r["condition"]).startswith("attempt")]
    outcomes = [r for r in rows if str(r["condition"]).startswith("outcome")]

    # No *question* over one frame teaches two different facts. (One frame legitimately
    # teaches two facts at two questions: what was tried, and whether it worked.)
    by_input: dict[tuple, set] = {}
    for r in rows:
        if str(r["condition"]).startswith(("attempt", "outcome")):
            by_input.setdefault((r["observation_sha256"], r["question"]), set()).add(r["fact"])
    assert all(len(facts) == 1 for facts in by_input.values()), "a question still teaches two facts"

    # More than one verb and more than one outcome status are actually supervised.
    assert len({r["fact"] for r in attempts}) >= 2
    assert len({r["fact"] for r in outcomes}) >= 2
    # Context variants re-ask the *same* attempt after a preceding exchange, so
    # they legitimately share its frame; the per-attempt property is that each
    # (frame, dialogue context) pair is its own attempt.
    attempt_keys = {(r["observation_sha256"], census.context_key(r)) for r in attempts}
    assert len(attempt_keys) >= len(attempts) - 1


def test_history_pairs_cannot_be_answered_without_their_preceding_exchange():
    """The pair must be a genuine counterfactual, not a body question in disguise.

    Removing every `preceded_by` from the paired rows makes the dataset contradictory:
    the same input then carries two different answers. That is the proof that the answer
    depends on the preceding exchange rather than on the frame, the body or the question.
    """
    dataset = _load(CURRENT_DATASET)
    follow = [r for r in dataset["rows"] if str(r["condition"]).startswith("follow_up")]
    assert follow, "no follow-up rows"

    pairs: dict[tuple, list] = {}
    for r in follow:
        assert r["preceded_by"]["question"] and r["preceded_by"]["answer"]
        assert r.get("history_dependent") is True
        pairs.setdefault((r["observation_sha256"], r["question"]), []).append(r)

    assert len(pairs) >= 3
    for key, group in pairs.items():
        assert len(group) >= 2, f"unpaired follow-up at {key}"
        assert len({census.context_key(r) for r in group}) == len(group)
        assert len({r["target"] for r in group}) == len(group)

    stripped = [{k: v for k, v in r.items() if k != "preceded_by"} for r in follow]
    verdict = census.check(stripped, require_fact=True)
    assert verdict["contradictions"], "history pairs survived without their context"
    assert verdict["pass"] is False


def test_dataset_artefact_and_smoke_report_describe_the_same_rows():
    """One build must produce both artefacts; 154 vs 156 is the defect this pins."""
    dataset = _load(CURRENT_DATASET)
    report = _load(CURRENT_REPORT)

    assert dataset["dataset_content_digest"] == report["dataset_content_digest"]
    assert len(dataset["rows"]) == report["rows"]
    assert report["dataset_file_rows"] == report["rows"]
    assert report["dataset_file_digest"] == report["dataset_content_digest"]
    assert census.dataset_digest(report["dataset"]) == dataset["dataset_content_digest"]
    assert dataset.get("source_commit"), "dataset must record the commit that built it"


def test_smoke_report_parity_covers_multi_turn_and_rollover_content():
    report = _load(CURRENT_REPORT)
    parity = report["runtime_parity"]

    assert parity["parity"] is True, json.dumps(parity)[:800]
    assert parity["single_checked"] >= 1
    assert parity["multi_checked"] >= 1
    assert parity["mismatches"] == 0
    assert parity["multi_turn_feature_mismatches"] == []
    rollover = parity["rollover"]
    assert rollover["tokens_equal"] is True
    assert rollover["start_dropped"] is True
    assert rollover["end_kept"] is True
    assert rollover["current_question_kept"] is True
    assert rollover["previous_question_feature_kept"] is True
    assert rollover["window_tokens"] == rollover["window_capacity"]
    sensitivity = parity["history_sensitivity"]
    assert sensitivity["ok"] is True
    assert sensitivity["token_sequences_differ"] is True
    assert sensitivity["utterance_features_differ"] is True
    assert sensitivity["with_context_tokens"] > sensitivity["without_context_tokens"]
    assert report["source_commit"], "report must record the commit that produced it"


def test_previous_question_feature_matches_the_runtime_semantics():
    """Training must feed the same `previous_question` the runtime passes."""
    try:
        import train_speech  # noqa: PLC0415 - import inside the test, harness-local
    except Exception as exc:                              # noqa: BLE001 - recorded, not hidden
        pytest.skip(f"harness not importable here: {exc!r}")

    assert train_speech.previous_question_of({"question": "Hi!"}) is None
    assert train_speech.previous_question_of(
        {"question": "Why?", "preceded_by": {"question": "Are you hungry?", "answer": "Yes."}}
    ) == "Are you hungry?"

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

Nothing here loads a model or runs a simulation: the census is pure JSON arithmetic.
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
        rows.append({"seed": seed, "observation_sha256": f"{obs}-f", "condition": "follow_up:" + label,
                     "question": "Why?", "target": f"Because {i % 2 == 0 and 'yes' or 'no'}.",
                     "preceded_by": {"question": "What do you see?",
                                     "answer": f"I see a {colour} {shape}."}})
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

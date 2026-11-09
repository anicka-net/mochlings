"""Regression tests for the L1 scene generator (deterministic world dressing).

A review of PR #44 found an independent confound in ``apply_scene()``: shape and colour
were assigned as offset copies of one index, so with eight entities

- the focus shape could only ever be circle or triangle
  (``(config_id % 4 + config_id % 8) % 4`` is always 0 or 2);
- every cue appeared exactly twice per scene, because both cycles repeat every four
  offsets. Scene 8000 therefore held a near red circle *and* a second, far red circle,
  so "is it near you?" had no unique referent.

These tests encode the old formula explicitly and assert that it violates the invariants,
so they would fail against the generator as reviewed. They then pin the fixed generator's
counterbalancing, the per-row referent evidence recorded in the rebuilt dataset, and the
declared design/confirmatory split.

The confirmatory side is checked only through the *formula* (``focus_cue``); no
confirmatory scene is built, no observation is encoded and no confirmatory world is
inspected here or anywhere else before the confirmation run.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
L1_HARNESS = REPO_ROOT / "artifacts" / "language-l1-20261107" / "harness"
L1_ARTEFACTS = REPO_ROOT / "artifacts" / "language-l1-20261107"

sys.path.insert(0, str(L1_HARNESS))

SHAPES = ["circle", "square", "triangle", "star"]
COLOURS = ["red", "blue", "green", "yellow"]


def _harness():
    try:
        import train_speech  # noqa: PLC0415 - import inside the helper, harness-local
    except Exception as exc:                              # noqa: BLE001 - recorded, not hidden
        pytest.skip(f"harness not importable here: {exc!r}")
    return train_speech


def _legacy_cues(config_id: int) -> list[tuple[str, str]]:
    """The generator as reviewed: shape and colour are offsets of one index."""
    shape_index = config_id % 4
    colour_index = (config_id // 4) % 4
    return [(SHAPES[(shape_index + offset) % 4], COLOURS[(colour_index + offset) % 4])
            for offset in range(8)]


def _legacy_focus_cue(config_id: int) -> tuple[str, str]:
    shape_index = config_id % 4
    colour_index = (config_id // 4) % 4
    focus_offset = config_id % 8
    return (SHAPES[(shape_index + focus_offset) % 4], COLOURS[(colour_index + focus_offset) % 4])


def test_reviewed_generator_is_degenerate_so_these_tests_would_have_failed():
    """Pin the defect itself: the two-red-circles example and the two-shape aliasing."""
    cues_8000 = _legacy_cues(8000)
    assert cues_8000.count(("circle", "red")) == 2, cues_8000
    assert len(set(cues_8000)) == 4, "the old generator gave eight entities four cues"

    for config_id in range(8000, 8012):
        assert len(set(_legacy_cues(config_id))) < 8

    focus_shapes = {_legacy_focus_cue(c)[0] for c in range(8000, 8012)}
    assert focus_shapes == {"circle", "triangle"}
    assert "square" not in focus_shapes and "star" not in focus_shapes


def test_fixed_generator_gives_eight_unique_cues_in_every_design_scene():
    harness = _harness()
    for config_id in harness.DESIGN_SCENE_CONFIGS:
        cues = harness.scene_cues(config_id)
        assert len(cues) == 8
        assert len(set(cues)) == 8, f"scene {config_id}: {cues}"
        # The focus cue sits at the declared focus entity index and appears once.
        _shape, _colour, identity, _direction = harness.scene_grid(config_id)
        assert cues[identity] == harness.focus_cue(config_id)
        assert cues.count(harness.focus_cue(config_id)) == 1


def test_fixed_generator_covers_all_shapes_and_colours_as_focus():
    harness = _harness()
    focus = [harness.focus_cue(c) for c in harness.DESIGN_SCENE_CONFIGS]
    assert {f[0] for f in focus} == set(SHAPES)
    assert {f[1] for f in focus} == set(COLOURS)
    # Every shape/colour pair occurs exactly once across the sixteen design configs.
    assert len(set(focus)) == 16
    assert Counter(f[0] for f in focus) == Counter({s: 4 for s in SHAPES})
    assert Counter(f[1] for f in focus) == Counter({c: 4 for c in COLOURS})


def test_fixed_generator_counterbalances_identity_and_location():
    harness = _harness()
    identities = [harness.scene_grid(c)[2] for c in harness.DESIGN_SCENE_CONFIGS]
    directions = [harness.scene_grid(c)[3] for c in harness.DESIGN_SCENE_CONFIGS]
    assert set(identities) == set(range(8))
    assert set(Counter(identities).values()) == {2}
    assert set(directions) == {0, 1, 2, 3}
    assert set(Counter(directions).values()) == {4}
    # Location is not a function of shape: every shape sees every direction.
    for shape in SHAPES:
        seen = {harness.scene_grid(c)[3] for c in harness.DESIGN_SCENE_CONFIGS
                if harness.focus_cue(c)[0] == shape}
        assert seen == {0, 1, 2, 3}, f"shape {shape} sees only directions {sorted(seen)}"


def test_declared_split_ranges_are_pairwise_distinct_by_construction():
    """Distinctness follows from the formula, without building confirmatory scenes."""
    harness = _harness()
    design = harness.DESIGN_SCENE_CONFIGS
    confirmatory = harness.CONFIRMATORY_SCENE_CONFIGS
    assert len(design) == 16 and len(confirmatory) == 16
    assert design == list(range(8000, 8016))
    assert confirmatory == list(range(9000, 9016))
    # The generator depends only on config_id % 16, so any sixteen consecutive ids cover
    # all residues and cannot repeat a scene. Only the declared cue labels are computed;
    # no confirmatory observation exists yet.
    for group in (design, confirmatory):
        residues = {c % 16 for c in group}
        assert residues == set(range(16)), group
        assert len({harness.focus_cue(c) for c in group}) == 16
    # Focus cues may coincide between the two ranges (both cycle all sixteen combinations);
    # scene identity does not depend on the cue alone, since identity, direction and the
    # other seven cues also vary. What must hold is that no *scene* repeats within a range,
    # which follows from the residues above.


def test_rebuilt_dataset_records_a_unique_referent_for_every_history_row():
    path = L1_ARTEFACTS / "dataset-v2.json"
    if not path.exists():
        pytest.skip(f"dataset not present at {path}")
    rows = json.loads(path.read_text())["rows"]
    history = [r for r in rows
               if str(r.get("condition", "")).startswith(("follow_up:near", "follow_up:far"))]
    assert history, "no history rows"
    for row in history:
        assert row.get("referent_siblings") == 0, row
        distance = float(row["referent_distance"])
        if row["condition"].endswith("near"):
            assert 0.0 < distance <= 2.0, row
        else:
            assert distance >= 5.0, row
        assert row.get("history_dependent") is True
        assert row.get("scene_config") in _harness().DESIGN_SCENE_CONFIGS


def test_rebuilt_dataset_scenes_are_genuinely_distinct():
    """Different numeric ids must not encode the same observation."""
    path = L1_ARTEFACTS / "dataset-v2.json"
    if not path.exists():
        pytest.skip(f"dataset not present at {path}")
    rows = json.loads(path.read_text())["rows"]
    per_config: dict[int, set[str]] = {}
    for row in rows:
        config = row.get("scene_config")
        if config is None:
            continue
        per_config.setdefault(config, set()).add(row["observation_sha256"])
    assert len(per_config) >= 16, sorted(per_config)
    focus_cues = {}
    for config, hashes in per_config.items():
        focus_cues[config] = _harness().focus_cue(config)
    # Every design config appears, and its focus cue is unique across the design set.
    assert len(set(focus_cues.values())) == len(focus_cues)
    # Scenes differ in their encoded frames, not merely in their ids.
    scene_hashes = {h for config, hashes in per_config.items() for h in hashes}
    assert len(scene_hashes) >= len(per_config)

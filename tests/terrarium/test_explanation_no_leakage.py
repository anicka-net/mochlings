"""L1a explanation no-leakage: the read-side assembler can never write back.

Three walls, each tested:

* the import wall — no core subsystem (perception, brain, memory, reward
  computation, actions, sim, core) may import the explanation assembler, and
  nothing outside ``mochi/terrarium`` may import it at all;
* the schema wall — the typed structures that cross the brain/environment
  seam (Observation, EngramContent, Action) carry no explanation field;
* the purity wall — assembling (and even rendering) an event every tick
  leaves the trajectory, the body, the memory bank and the selector RNG
  byte-identical, and the pinned cards never carry utterances or the hidden
  g2 ripeness truth.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import fields
from pathlib import Path

import pytest

from mochi.actions.schema import Action
from mochi.memory.engram import EngramContent
from mochi.perception.observation import Observation
from mochi.terrarium import explanation as expl
from mochi.terrarium.session import TerrariumSession

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO / "checkpoints/grounding/childes_mvp011_bridge.pt"

# Subsystems whose import graph must never reach mochi.terrarium at all.
CORE_SUBSYSTEMS = ("perception", "brain", "memory", "sim", "core", "actions")


def _imports_of(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _py_files(*packages: str):
    for package in packages:
        for path in (REPO / "mochi" / package).rglob("*.py"):
            yield package, path


def test_core_subsystems_never_import_the_terrarium():
    for package, path in _py_files(*CORE_SUBSYSTEMS):
        for module in _imports_of(path):
            assert not module.startswith("mochi.terrarium"), \
                f"{path} imports {module}: the terrarium is the client layer"


def test_nothing_outside_terrarium_imports_the_explanation_assembler():
    terrarium = REPO / "mochi" / "terrarium"
    for path in (REPO / "mochi").rglob("*.py"):
        if terrarium in path.parents:
            continue
        for module in _imports_of(path):
            assert module != "mochi.terrarium.explanation", \
                f"{path} imports the explanation assembler"


def test_explanation_module_imports_nothing_from_mochi():
    for module in _imports_of(REPO / "mochi" / "terrarium" / "explanation.py"):
        assert not module.startswith("mochi"), \
            "the assembler must stay a pure read-side function of plain dicts"


def test_seam_schemas_carry_no_explanation_field():
    for schema in (Observation, EngramContent, Action):
        names = {f.name for f in fields(schema)}
        assert not any("explanation" in name for name in names), \
            f"{schema.__name__} grew an explanation field"
        assert not any("caption" in name or "title" in name for name in names)


def test_assembling_and_rendering_every_tick_changes_no_trajectory(monkeypatch):
    """Extra assembly work must not feed back into the run (S3)."""
    def run(render_extra: bool):
        session = TerrariumSession(seed=9, checkpoint_path=CHECKPOINT)
        if render_extra:
            real = expl.assemble_for_tick

            def noisy(evidence, include_quiet=False):
                event = real(evidence, include_quiet=True)
                if event is not None:
                    expl.render_title(event)
                    expl.render_caption(event)
                return real(evidence, include_quiet=include_quiet)

            monkeypatch.setattr("mochi.terrarium.session.assemble_for_tick", noisy)
        for _ in range(30):
            session.step()
        return (
            copy.deepcopy(session.decision_history),
            session.habitat.body_state.to_dict(),
            [e.to_dict() for e in session.memory_bank.engrams],
            session.brain.action_selector.rng.getstate(),
            session.habitat.tick,
        )

    plain = run(render_extra=False)
    noisy = run(render_extra=True)
    assert plain == noisy


def _walk(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _walk(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item)


def test_action_cards_never_carry_utterances():
    session = TerrariumSession(seed=5, checkpoint_path=CHECKPOINT)
    events = []
    for _ in range(30):
        session.step()
        event = session.primary_cognition.last_explanation
        if event is not None:
            events.append(copy.deepcopy(event))
    # Utterance state exists while later ticks keep assembling cards.
    session.handle_say("I love you little one")
    assert session.last_caretaker_utterance == "I love you little one"
    for _ in range(10):
        session.step()
        event = session.primary_cognition.last_explanation
        if event is not None:
            events.append(copy.deepcopy(event))
    assert events, "40 steps must pin at least one event"
    for event in events:
        assert "last_caretaker_utterance" not in event
        assert "last_mochi_utterance" not in event
        assert "I love you little one" not in " ".join(
            str(v) for v in _walk(event) if isinstance(v, str))
        for key in _walk(event):
            assert "utterance" not in str(key)


HIDDEN_GARDEN_KEYS = ("portions", "ripe", "regrow_remaining", "regrowth_seconds",
                      "is_edible", "entity_type", "nutrition")


def test_g2_events_never_leak_hidden_ripeness_truth():
    session = TerrariumSession(seed=3, garden_mode="g2", checkpoint_path=CHECKPOINT)
    assert session.habitat.garden.observation_mode == "g2_hidden"
    events = []
    for _ in range(40):
        session.step()
        event = session.primary_cognition.last_explanation
        if event is not None:
            events.append(copy.deepcopy(event))
    assert events
    for event in events:
        if event["event_kind"] == "care_hand_feed":
            continue  # the caretaker's own receipt may name the fed nutrition
        keys = {str(key) for key in _walk(event)}
        assert not keys & set(HIDDEN_GARDEN_KEYS), \
            f"{event['event_kind']} leaked hidden world truth: {keys & set(HIDDEN_GARDEN_KEYS)}"
        # The observable cue is licensed; the plant's true state is not.
        assert "plant" not in keys

"""Tests for the population session telemetry mirror and the hungry-Mochling run recipe.

The telemetry mirror is a diagnostic aid for human playtests: it must be off by
default, and it must not change a single decision. These tests drive the real
population runtime on CPU and compare logged against unlogged runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2
from mochi.terrarium.population_session import PopulationSession

HABITAT_PROFILE = "layered_habitat"
DECISIONS = 12


def _session(tmp_path: Path, log_session: bool) -> PopulationSession:
    session = PopulationSession(
        seed=81, count=2, habitat_profile=HABITAT_PROFILE, family_demo=True,
        log_session=log_session, log_dir=tmp_path / "logs")
    session.runtime.family.care_profile = CARE_PROFILE_COZY_V2
    return session


def _prepare(session: PopulationSession) -> None:
    seq = session.last_applied_player_seq
    for command in ("pause", "step", "step"):
        seq += 1
        ack = session.dispatch_command({"command": command, "player_seq": seq})
        assert ack.get("status") == "ok", ack
    seq += 1
    ack = session.dispatch_command({"command": "pair_mochlings", "player_seq": seq,
                                    "parent_a": "mochi-1", "parent_b": "mochi-2"})
    assert ack.get("status") == "ok", ack
    for _ in range(22):
        seq += 1
        session.dispatch_command({"command": "step", "player_seq": seq})
    # The wall-frame path only advances while resumed; `step` still forces.
    seq += 1
    ack = session.dispatch_command({"command": "resume", "player_seq": seq})
    assert ack.get("status") == "ok", ack


def _decisions(session: PopulationSession) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            executed = audit["executed_action"]
            outcome = audit["outcome"]
            body = audit["body_state"]
            gates = audit["body_gates"]
            out.setdefault(actor_id, []).append((
                audit["tick"],
                (audit["proposed_action"] or {}).get("verb"),
                (audit["proposed_action"] or {}).get("target_id"),
                executed.get("verb"), executed.get("target_id"), executed.get("status"),
                round(float(outcome.get("nutrition_gained") or 0.0), 9),
                round(float(body.get("energy") or 0.0), 9),
                bool((gates.get("exhaustion") or {}).get("active")),
                bool((gates.get("fatigue_rest") or {}).get("active")),
            ))
    return out


def test_session_logging_is_off_by_default(tmp_path: Path):
    session = _session(tmp_path, log_session=False)
    assert session.log_session is False
    assert session.log_file is None


def test_enabling_session_logging_does_not_change_any_decision(tmp_path: Path):
    """A logged run and an unlogged run must be decision-identical, seed for seed."""
    plain = _session(tmp_path / "a", log_session=False)
    logged = _session(tmp_path / "b", log_session=True)
    assert logged.log_file is not None and plain.log_file is None
    _prepare(plain)
    _prepare(logged)
    assert _decisions(plain) == _decisions(logged)


def test_logged_lines_describe_every_actor_and_boundary(tmp_path: Path):
    session = _session(tmp_path, log_session=True)
    _prepare(session)
    # Preparation itself advances real boundaries, so count from here.
    prepared = len(session.log_file.read_text().splitlines())
    actors = _decisions(session)
    lines = [json.loads(line) for line in session.log_file.read_text().splitlines()]
    assert len(lines) == prepared + DECISIONS
    assert all(len(line["actors"]) == len(actors) for line in lines[prepared:])
    assert {row["actor"] for row in lines[-1]["actors"]} == set(actors)
    first = lines[0]["actors"][0]
    for key in ("tick", "proposed_verb", "executed_verb", "status", "nutrition_gained",
                "energy_before", "energy_after", "exhausted", "resting"):
        assert key in first


def test_logged_energy_matches_the_audited_body(tmp_path: Path):
    session = _session(tmp_path, log_session=True)
    _prepare(session)
    session.step(force_step=True)
    last = json.loads(session.log_file.read_text().splitlines()[-1])
    assert len(last["actors"]) == len(session.runtime.last_step_audits)
    for row in last["actors"]:
        audit = session.runtime.last_step_audits[row["actor"]]
        assert row["tick"] == audit["tick"]
        assert row["energy_before"] == pytest.approx(audit["body_state"]["energy"])
        after = (audit["outcome"] or {}).get("body_state_after") or {}
        assert row["energy_after"] == pytest.approx(after.get("energy"))


def test_cli_accepts_log_session_for_the_family_demo():
    from mochi.terrarium.cli import parse_args
    parsed = parse_args(["--family-demo", "--creatures", "2", "--log-session"])
    assert parsed.log_session is True
    assert parsed.family_demo is True


def test_logging_survives_partial_physics_frames(tmp_path: Path):
    """The live server advances 0.05 s at a time; cognition needs 0.4 s.

    On the early frames `last_step_audits` is still None and on the frames in
    between it holds the previous boundary's audits. Logging once per `_advance`
    call therefore crashes on the first frame and duplicates stale rows on the
    rest. The logger must emit exactly one line per cognition boundary.
    """
    session = _session(tmp_path, log_session=True)
    _prepare(session)
    before = len(session.log_file.read_text().splitlines())
    # 0.05 s wall frames against a 0.4 s cognition cadence: the eighth frame
    # crosses exactly one boundary.
    for _ in range(8):
        session.step_physics(0.05)
    after = len(session.log_file.read_text().splitlines())
    assert after == before + 1, (before, after)
    # Frames that do not reach the next boundary must not add a line.
    for _ in range(3):
        session.step_physics(0.05)
    assert len(session.log_file.read_text().splitlines()) == after


def test_audited_memories_follow_retrieval_rank(tmp_path: Path):
    """The audit must store engrams in the order the brain consumed them.

    `retrieve()` returns similarity-ranked engrams and the causal transformer is
    order-sensitive. Filtering the memory bank by membership re-orders the memory
    tokens and makes a faithful replay impossible. This test bites only if some
    row's insertion order differs from its retrieval order.
    """
    session = _session(tmp_path, log_session=False)
    _prepare(session)
    differing = 0
    checked = 0
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for audit in session.runtime.last_step_audits.values():
            inputs = audit["model_inputs"]
            retrieved = (inputs.get("memory_state") or {}).get("engrams_retrieved") or []
            audited = inputs.get("memories_retrieved") or []
            if len(audited) < 2:
                continue
            checked += 1
            assert [m.get("id") for m in audited] == [m.get("id") for m in retrieved]
            bank_order = [e.id for e in session.runtime.actors[0].cognition.memory_bank.engrams]
            if [m.get("id") for m in audited] != [i for i in bank_order
                                                   if i in {m.get("id") for m in audited}]:
                differing += 1
    assert checked > 0
    assert differing > 0, "test never observed an insertion/retrieval order difference"

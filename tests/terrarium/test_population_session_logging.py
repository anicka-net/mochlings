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
            own_bank = next(a for a in session.runtime.actors if a.id == audit["mochling_id"])
            bank_order = [e.id for e in own_bank.cognition.memory_bank.engrams]
            if [m.get("id") for m in audited] != [i for i in bank_order
                                                   if i in {m.get("id") for m in audited}]:
                differing += 1
    assert checked > 0
    assert differing > 0, "test never observed an insertion/retrieval order difference"


def test_reset_world_does_not_suppress_logged_decisions(tmp_path: Path):
    """Tick numbers restart on reset, so a tick-only key silently drops a decision.

    The collision this test forces: log boundary tick 1, reset the world, and the
    first boundary of the new timeline is tick 1 again. A key of `tick` alone sees
    "same tick as last time" and skips it; the key must include the timeline epoch.
    """
    session = _session(tmp_path, log_session=True)
    session.step(force_step=True)          # first boundary of timeline 1: tick 1
    lines = [json.loads(line) for line in session.log_file.read_text().splitlines()]
    assert lines[-1]["world_tick"] == 1
    epoch_before = lines[-1]["timeline_epoch"]

    session.reset_world(seed=81)
    session.step(force_step=True)          # first boundary of timeline 2: tick 1 again

    after = [json.loads(line) for line in session.log_file.read_text().splitlines()]
    assert len(after) == len(lines) + 1, "the post-reset boundary was suppressed"
    assert after[-1]["world_tick"] == 1, "the collision was not reproduced"
    assert after[-1]["timeline_epoch"] == epoch_before + 1
    keys = [(line["timeline_epoch"], line["world_tick"]) for line in after]
    assert len(keys) == len(set(keys)), "a boundary was logged twice"


def test_load_world_does_not_suppress_logged_decisions(tmp_path: Path):
    """The same collision through save/load: the loaded world replays a logged tick."""
    session = _session(tmp_path, log_session=True)
    session.step(force_step=True)          # tick 1
    session.step(force_step=True)          # tick 2
    save_path = tmp_path / "world.json"
    session.step(force_step=True)          # tick 3
    ack = session.dispatch_command({"command": "save_world", "player_seq": 100,
                                    "filepath": str(save_path)})
    assert ack.get("status") == "ok", ack
    session.step(force_step=True)          # tick 4
    lines_before = [json.loads(line) for line in session.log_file.read_text().splitlines()]
    assert lines_before[-1]["world_tick"] == 4
    epoch_before = lines_before[-1]["timeline_epoch"]

    ack = session.dispatch_command({"command": "load_world", "player_seq": 101,
                                    "filepath": str(save_path)})
    assert ack.get("status") == "ok", ack
    session.step(force_step=True)          # tick 4 again
    session.step(force_step=True)          # tick 5

    after = [json.loads(line) for line in session.log_file.read_text().splitlines()]
    new_lines = after[len(lines_before):]
    assert [line["world_tick"] for line in new_lines] == [4, 5], (
        "a post-load decision was suppressed", [line["world_tick"] for line in new_lines])
    assert new_lines[0]["timeline_epoch"] == epoch_before + 1


def test_archive_restore_advances_the_audit_epoch_with_the_session(tmp_path: Path):
    """Archiving an actor changes the population, so it is a timeline event.

    `archive_mochling` / `restore_mochling` advanced `PopulationSession.timeline_epoch`
    but left `runtime.timeline_epoch` at the old value, unlike reset and load. The
    audits then carried the stale epoch while the IPC state and the JSONL envelope
    carried the new one, so any `(epoch, tick)` key disagreed with itself.
    """
    session = _session(tmp_path, log_session=False)
    session.step(force_step=True)
    audit = next(iter(session.runtime.last_step_audits.values()))
    epoch_before = session.runtime.timeline_epoch
    assert audit["timeline_epoch"] == epoch_before

    seq = session.last_applied_player_seq
    ack = session.dispatch_command({"command": "archive_mochling", "player_seq": seq + 1,
                                   "mochling_id": "mochi-2"})
    assert ack.get("status") == "ok", ack
    assert session.timeline_epoch == epoch_before + 1
    assert session.runtime.timeline_epoch == session.timeline_epoch, (
        "the runtime kept publishing the pre-archive epoch")

    session.step(force_step=True)
    audit = next(iter(session.runtime.last_step_audits.values()))
    assert audit["timeline_epoch"] == session.timeline_epoch

    seq = session.last_applied_player_seq
    ack = session.dispatch_command({"command": "restore_mochling", "player_seq": seq + 1,
                                   "mochling_id": "mochi-2"})
    assert ack.get("status") == "ok", ack
    assert session.runtime.timeline_epoch == session.timeline_epoch


def test_recapture_is_not_overwritten_by_the_gzipped_original(tmp_path: Path, monkeypatch):
    """A fresh `--capture` must win over the checked-in `.json.gz` for the same seed.

    `load_captures()` sorted by name, so the plain `.json` loaded first and the
    gzipped original silently replaced it ("last wins"): every re-capture of a seed
    that already had a compressed capture was ignored by `--analyse`, `--ablate`
    and `--crossover`.
    """
    harness = (Path(__file__).resolve().parents[2]
               / "artifacts" / "hungry-mochling-20261027" / "harness")
    import sys
    if str(harness) not in sys.path:
        sys.path.insert(0, str(harness))
    import snapshot_probe

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "captured-seed-81.json").write_text(json.dumps({"seed": 81, "fresh": True}))
    import gzip
    (probe_dir / "captured-seed-81.json.gz").write_bytes(
        gzip.compress(json.dumps({"seed": 81, "fresh": False}).encode()))
    (probe_dir / "captured-seed-82.json.gz").write_bytes(
        gzip.compress(json.dumps({"seed": 82, "fresh": False}).encode()))

    monkeypatch.setattr(snapshot_probe, "ARTIFACT_DIR", tmp_path)
    captures = snapshot_probe.load_captures()
    by_seed = {capture["seed"]: capture for capture in captures}
    assert by_seed[81]["fresh"] is True, "the gzipped original overwrote the fresh capture"
    assert by_seed[82]["fresh"] is False, "a gzip-only seed must still load"


def test_two_sessions_with_the_same_seed_in_the_same_second_write_different_files(
        tmp_path: Path, monkeypatch):
    """A time-only session id collides when two sessions start in the same second.

    `time.time()` is frozen so the collision is deterministic rather than dependent on
    how long a session takes to construct.
    """
    import mochi.terrarium.population_session as session_module
    monkeypatch.setattr(session_module.time, "time", lambda: 1_800_000_000)
    first = _session(tmp_path, log_session=True)
    second = _session(tmp_path, log_session=True)
    assert first.log_file != second.log_file
    _prepare(first)
    _prepare(second)
    assert _decisions(first) == _decisions(second)
    first_lines = first.log_file.read_text().splitlines()
    second_lines = second.log_file.read_text().splitlines()
    assert len(first_lines) == len(second_lines)
    assert json.loads(first_lines[-1])["actors"] == json.loads(second_lines[-1])["actors"]


def test_colliding_session_ids_get_a_suffixed_file(tmp_path: Path, monkeypatch):
    """Even with a forced nonce collision, the exclusive create finds a free name."""
    import uuid as uuid_module

    import mochi.terrarium.population_session as session_module
    monkeypatch.setattr(session_module.time, "time", lambda: 1_800_000_000)
    monkeypatch.setattr(session_module.uuid, "uuid4",
                        lambda: uuid_module.UUID(int=0))
    first = _session(tmp_path, log_session=True)
    second = _session(tmp_path, log_session=True)
    assert first.log_file != second.log_file
    assert second.log_file.exists() and first.log_file.exists()

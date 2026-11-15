"""CPU-only tests for the playable Control Lab backend.

Covers the validated steering-direction catalog, sham vs active steering,
non-mutating counterfactual previews, one-shot vs continuous modes, per-actor
isolation in population sessions, physiology experiment overrides (with
honest exhaustion/rest gate reconciliation and zero fabricated engrams),
experiment snapshot capture/restore semantics, paused-server TCP integration,
and affect honesty (no happiness state anywhere).
"""

from __future__ import annotations

import json
import socket
import time

import pytest
import torch

from mochi.brain.steering import MAX_ABS_ALPHA, SteeringConfig
from mochi.core.physiology import BodyState
from mochi.terrarium.control_lab import (
    CONTROL_LAB_DIRECTIONS,
    compute_counterfactual_preview,
    default_control_lab_state,
    describe_steering_availability,
    resolve_steering_vector,
)
from mochi.terrarium.day_cycle import (
    EXHAUSTION_ENTER_ENERGY,
    REST_ENTER_FATIGUE,
)
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import parse_player_command
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession

# mvp-0.11 is the checkpoint the validated d_explore artifact was derived from
# (expected_checkpoint_sha256 matches), so steering is available with it.
CKPT = "checkpoints/grounding/childes_mvp011_bridge.pt"
# A different checkpoint: provenance mismatch -> steering unavailable.
CKPT_MISMATCH = "checkpoints/grounding/childes_mvp07b_bridge.pt"
ANCESTOR = "qyxu1994/instanton-childes-heavy"
DIRECTION = "satiety_action_query"


@pytest.fixture
def session(tmp_path):
    return TerrariumSession(
        checkpoint_path=CKPT, ancestor_name=ANCESTOR, seed=42, device="cpu",
        log_session=True, log_dir=tmp_path / "logs",
    )


@pytest.fixture(scope="module")
def mismatch_session():
    return TerrariumSession(
        checkpoint_path=CKPT_MISMATCH, ancestor_name=ANCESTOR, seed=42, device="cpu",
    )


@pytest.fixture
def population(tmp_path):
    return PopulationSession(
        checkpoint_path=CKPT, seed=42, count=2, care_profile="cozy-v2",
        log_session=True, log_dir=tmp_path / "pop_logs",
    )


# --- 1. Steering catalog safety ---------------------------------------------


def test_catalog_rejects_unknown_direction_ids():
    with pytest.raises(ValueError, match="Unknown Control Lab direction_id"):
        resolve_steering_vector("happiness_direction")
    with pytest.raises(ValueError, match="Unknown Control Lab direction_id"):
        describe_steering_availability(object(), "../../etc/passwd")
    assert set(CONTROL_LAB_DIRECTIONS) == {DIRECTION}
    spec = CONTROL_LAB_DIRECTIONS[DIRECTION]
    assert spec["label"] == "Satiety-related neural direction (experimental)"
    assert "happiness" not in spec["label"].lower()
    assert spec["locus"] == "action_query_final"
    assert spec["max_abs_alpha"] == MAX_ABS_ALPHA == 25.0
    # The catalog never stores an absolute path; resolution is repo-rooted.
    assert not spec["artifact_relpath"].startswith("/")


def test_real_artifact_loads_and_verifies_sha256():
    sv = resolve_steering_vector(DIRECTION)
    assert sv.sha256 == "899915fec7722ef2330e1f855529a0427caecc17eb9d540fc6686b98171596d0"
    assert sv.locus == "action_query_final"
    assert sv.vector.device == torch.device("cpu")
    # Verified vectors are cached safely (same object on reload).
    assert resolve_steering_vector(DIRECTION) is sv


def test_availability_and_provenance_mismatch(session, mismatch_session):
    avail = describe_steering_availability(session.brain, DIRECTION)
    assert avail["available"] is True
    assert avail["sha256"] == CONTROL_LAB_DIRECTIONS[DIRECTION]["expected_sha256"]

    bad = describe_steering_availability(mismatch_session.brain, DIRECTION)
    assert bad["available"] is False
    assert "provenance mismatch" in bad["reason"]

    # An active steering request against the mismatched brain is rejected and
    # consumes no sequence number and mutates nothing.
    seq_before = mismatch_session.last_applied_player_seq
    ack = mismatch_session.dispatch_command(
        {"command": "set_steering", "enabled": True, "alpha": 5.0, "player_seq": 1})
    assert ack["status"] == "error"
    assert "not available" in ack["message"]
    assert mismatch_session.brain.steering_config is None
    assert mismatch_session.last_applied_player_seq == seq_before


# --- Protocol parsing ---------------------------------------------------------


def test_protocol_parses_and_rejects_control_lab_commands():
    cmd = parse_player_command({"command": "set_body_state", "mochling_id": "mochi-1",
                                "hunger": 0.1, "energy": 1, "player_seq": 3})
    assert cmd.command == "set_body_state" and cmd.hunger == 0.1 and cmd.energy == 1.0
    assert parse_player_command({"command": "restore_body_baseline", "player_seq": 1}).command == "restore_body_baseline"
    steer = parse_player_command({"command": "set_steering", "enabled": True, "alpha": -25.0,
                                  "mode": "one_shot", "player_seq": 2})
    assert steer.alpha == -25.0 and steer.mode == "one_shot" and steer.preview is True
    prev = parse_player_command({"command": "preview_control_lab", "alpha": 2.5, "enabled": True})
    assert prev.alpha == 2.5 and prev.enabled is True and prev.direction_id is None
    assert parse_player_command({"command": "capture_experiment_snapshot"}).command == "capture_experiment_snapshot"
    assert parse_player_command({"command": "restore_experiment_snapshot"}).command == "restore_experiment_snapshot"

    # Rejections: bools, NaN/inf, out-of-range, no drives, oversized alpha, bad mode.
    for bad in (
        {"command": "set_body_state", "hunger": True},
        {"command": "set_body_state", "hunger": float("nan")},
        {"command": "set_body_state", "energy": float("inf")},
        {"command": "set_body_state", "curiosity": 1.5},
        {"command": "set_body_state", "hunger": -0.1},
        {"command": "set_body_state"},
        {"command": "set_steering", "alpha": True},
        {"command": "set_steering", "alpha": MAX_ABS_ALPHA + 0.5},
        {"command": "set_steering", "enabled": 1},
        {"command": "set_steering", "mode": "forever"},
        {"command": "preview_control_lab", "enabled": "yes"},
        {"command": "capture_experiment_snapshot", "mochling_id": "mochi-1"},
        {"command": "set_body_state", "mochling_id": "mochi-1", "hunger": 0.5, "extra": 1},
    ):
        with pytest.raises(ValueError):
            parse_player_command(bad)


# --- 2. Sham equivalence ------------------------------------------------------


def test_sham_steering_is_bit_identical(session):
    session.step()
    obs = session.habitat.get_observation()
    brain = session.brain

    base_preview = compute_counterfactual_preview(brain, obs, None, DIRECTION)
    assert base_preview["is_sham"] is True and base_preview["is_active"] is False
    assert all(v == 0.0 for v in base_preview["prob_deltas"].values())
    assert base_preview["action_changed"] is False

    sv = resolve_steering_vector(DIRECTION)
    for sham in (SteeringConfig(steering_vector=sv, alpha=0.0, enabled=True),
                 SteeringConfig(steering_vector=sv, alpha=5.0, enabled=False)):
        assert sham.is_sham and not sham.is_active
        preview = compute_counterfactual_preview(brain, obs, sham, DIRECTION)
        assert preview["is_sham"] is True and preview["is_active"] is False
        assert preview["baseline"] == preview["steered"]
        assert all(v == 0.0 for v in preview["prob_deltas"].values())
        assert all(v == 0.0 for v in preview["raw_prob_deltas"].values())
        assert preview["action_changed"] is False

    # Through the command path: enabled=False produces a sham step with zero
    # deltas and no extra forward passes.
    ack = session.dispatch_command({"command": "set_steering", "enabled": False, "alpha": 0.0,
                                    "player_seq": 1})
    assert ack["status"] == "ok" and ack["steering"]["is_sham"] is True
    assert session.brain.steering_config is None
    session.step()
    diff = session.primary_cognition.control_lab["last_execution_diff"]
    assert diff["steering_was_active"] is False
    assert diff["prob_deltas"] == {}
    assert diff["baseline_probs"] == diff["steered_probs"]


# --- 3. Active steering & non-mutating counterfactual preview -----------------


def test_active_steering_changes_probs_and_preview_does_not_mutate(session):
    session.step()
    brain = session.brain
    obs = session.habitat.get_observation()
    sv = resolve_steering_vector(DIRECTION)
    cfg = SteeringConfig(steering_vector=sv, alpha=8.0, enabled=True)

    rng_before = brain.action_selector.rng.getstate()
    ctx_before = list(brain.context.token_ids)
    tel_before = brain.get_last_selection_telemetry()
    mem_tel_before = brain.get_last_memory_state()
    mem_count = len(session.memory_bank)
    tick_before = session.habitat.tick
    cfg_before = brain.steering_config

    preview = compute_counterfactual_preview(brain, obs, cfg, DIRECTION)

    # Non-mutation: RNG, context, telemetry, memory bank, tick, steering all
    # restored exactly; no engram was written by the preview.
    assert brain.action_selector.rng.getstate() == rng_before
    assert list(brain.context.token_ids) == ctx_before
    assert brain.get_last_selection_telemetry() == tel_before
    assert brain.get_last_memory_state() == mem_tel_before
    assert len(session.memory_bank) == mem_count
    assert session.habitat.tick == tick_before
    assert brain.steering_config is cfg_before
    assert preview["tick"] == obs.tick

    # Active steering really moves the post-mask distribution.
    assert preview["is_active"] is True and preview["is_sham"] is False
    assert preview["enabled"] is True and preview["alpha"] == 8.0
    assert any(abs(v) > 1e-6 for v in preview["prob_deltas"].values())
    assert preview["baseline"]["proposed_action"]["verb"] in preview["baseline"]["post_mask_verb_probs"]

    # Command path: arm continuous steering with preview, then step.
    ack = session.dispatch_command({"command": "set_steering", "enabled": True, "alpha": 8.0,
                                    "mode": "continuous", "preview": True, "player_seq": 1})
    assert ack["status"] == "ok" and ack["steering"]["is_active"] is True
    assert brain.steering_config is not None and brain.steering_config.is_active
    session.step()
    diff = session.primary_cognition.control_lab["last_execution_diff"]
    assert diff["steering_was_active"] is True
    assert diff["steering_alpha"] == 8.0
    assert diff["direction_id"] == DIRECTION
    assert diff["mode"] == "continuous"
    # The steered probabilities the decision actually used match the preview.
    assert diff["prob_deltas"] == pytest.approx(
        session.primary_cognition.control_lab["last_preview"]["prob_deltas"])
    assert diff["baseline_probs"] == session.primary_cognition.control_lab["last_preview"]["baseline"]["post_mask_verb_probs"]
    assert set(diff["body_deltas"]) == {"delta_energy", "delta_hunger", "delta_fatigue", "delta_curiosity"}
    assert "body_before" in diff and "body_after" in diff

    # Continuous mode stays active across further ticks.
    session.step()
    assert brain.steering_config is not None and brain.steering_config.is_active
    assert session.primary_cognition.control_lab["last_execution_diff"]["steering_was_active"] is True

    # Reset (enabled=False) restores the baseline immediately.
    ack = session.dispatch_command({"command": "set_steering", "enabled": False, "alpha": 0.0,
                                    "player_seq": 2})
    assert ack["status"] == "ok"
    assert brain.steering_config is None
    session.step()
    diff = session.primary_cognition.control_lab["last_execution_diff"]
    assert diff["steering_was_active"] is False and diff["prob_deltas"] == {}


def test_one_shot_auto_clears_after_exactly_one_step(session):
    ack = session.dispatch_command({"command": "set_steering", "enabled": True, "alpha": 8.0,
                                    "mode": "one_shot", "player_seq": 1})
    assert ack["status"] == "ok" and ack["steering"]["one_shot_armed"] is True
    clab = session.primary_cognition.control_lab

    session.step()
    assert session.brain.steering_config is None
    assert clab["steering_enabled"] is False
    assert clab["one_shot_armed"] is False
    assert clab["one_shot_consumed_tick"] == session.habitat.tick
    assert clab["last_execution_diff"]["steering_was_active"] is True

    # The very next tick is strictly baseline again.
    session.step()
    diff = clab["last_execution_diff"]
    assert diff["steering_was_active"] is False
    assert diff["prob_deltas"] == {}
    assert session.brain.steering_config is None


# --- 4. Per-actor isolation in PopulationSession ------------------------------


def test_population_per_actor_isolation(population):
    a1, a2 = population.actors
    ack = population.dispatch_command(
        {"command": "set_steering", "mochling_id": "mochi-1", "enabled": True,
         "alpha": 8.0, "player_seq": 1})
    assert ack["status"] == "ok" and ack["mochling_id"] == "mochi-1"
    assert a1.cognition.brain.steering_config is not None and a1.cognition.brain.steering_config.is_active
    assert a2.cognition.brain.steering_config is None

    body2_before = a2.state.body_state.to_dict()
    ack = population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-1", "energy": 0.0, "player_seq": 2})
    assert ack["status"] == "ok"
    assert a1.state.body_state.energy == 0.0
    assert a2.state.body_state.to_dict() == body2_before

    # Invalid mochling_id: error ACK, no seq consumed, no mutation.
    seq_before = population.last_applied_player_seq
    ack = population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-9", "hunger": 0.1, "player_seq": 3})
    assert ack["status"] == "error" and "Unknown mochling_id" in ack["message"]
    assert population.last_applied_player_seq == seq_before
    ack = population.dispatch_command(
        {"command": "set_steering", "mochling_id": "mochi-9", "enabled": True, "alpha": 1.0,
         "player_seq": 4})
    assert ack["status"] == "error"
    assert population.last_applied_player_seq == seq_before

    # Stale replay is rejected and does not re-apply.
    ack = population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-1", "energy": 0.5, "player_seq": 2})
    assert ack["status"] == "stale"
    assert a1.state.body_state.energy == 0.0

    # Stepping: only mochi-1 records an active execution diff.
    population.step()
    d1 = a1.cognition.control_lab["last_execution_diff"]
    d2 = a2.cognition.control_lab["last_execution_diff"]
    assert d1["steering_was_active"] is True and d1["prob_deltas"]
    assert d2["steering_was_active"] is False and d2["prob_deltas"] == {}

    # Envelope views carry per-actor control_lab blocks.
    ws = population.get_world_state()
    assert len(ws.mochlings) == 2
    assert ws.mochlings[0].control_lab["steering"]["is_active"] is True
    assert ws.mochlings[1].control_lab["steering"]["is_active"] is False
    assert ws.control_lab == ws.mochlings[0].control_lab


# --- 5. Physiology overrides ---------------------------------------------------


def test_body_override_reconciles_gates_and_writes_zero_engrams(population, tmp_path):
    a1 = population.actors[0]
    world_id = population.world_id
    epoch = population.timeline_epoch

    # Exhaustion + rest reconciliation under cozy-v2: energy 0.0 enters the
    # exhaustion gate and supersedes rest; fatigue >= REST_ENTER_FATIGUE alone
    # enters the fatigue-rest reflex.
    ack = population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-1",
         "energy": EXHAUSTION_ENTER_ENERGY, "fatigue": REST_ENTER_FATIGUE, "player_seq": 1})
    assert ack["status"] == "ok"
    assert a1.state.is_exhausted is True
    assert a1.state.is_resting is False  # exhaustion supersedes rest
    assert len(a1.cognition.memory_bank) == 0  # NEVER a fabricated engram
    assert population.world_id == world_id and population.timeline_epoch == epoch

    baseline = a1.cognition.control_lab["body_baseline"]
    assert baseline is not None and baseline["energy"] != 0.0
    intervention = a1.cognition.control_lab["last_body_intervention"]
    assert intervention["source"] == "experiment_body_override"
    assert intervention["after"]["energy"] == 0.0
    assert intervention["deltas"]["delta_energy"] < 0
    assert len(a1.cognition.control_lab["history"]) == 1
    # The UI preview was refreshed for the edited body state.
    assert a1.cognition.control_lab["last_preview"] is not None

    # Rest-only override: fatigue high, energy healthy -> rest reflex on.
    ack = population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-1",
         "energy": 0.8, "fatigue": REST_ENTER_FATIGUE, "player_seq": 2})
    assert ack["status"] == "ok"
    assert a1.state.is_exhausted is False  # energy above the exit threshold
    assert a1.state.is_resting is True
    assert len(a1.cognition.memory_bank) == 0

    # Restore returns exactly to the auto-captured baseline and clears it.
    ack = population.dispatch_command(
        {"command": "restore_body_baseline", "mochling_id": "mochi-1", "player_seq": 3})
    assert ack["status"] == "ok"
    assert a1.state.body_state.to_dict() == {k: pytest.approx(v) for k, v in baseline.items()}
    assert a1.cognition.control_lab["body_baseline"] is None
    assert a1.cognition.control_lab["last_body_intervention"]["source"] == "restore_body_baseline"
    assert len(a1.cognition.memory_bank) == 0

    # Restoring with no baseline is a clean error, not a crash.
    ack = population.dispatch_command(
        {"command": "restore_body_baseline", "mochling_id": "mochi-1", "player_seq": 4})
    assert ack["status"] == "error" and "no body baseline" in ack["message"]

    # JSONL telemetry audit lines were written for every intervention.
    lines = population.log_file.read_text().strip().split("\n")
    events = [json.loads(line) for line in lines]
    cl_events = [e for e in events if e.get("event_type") == "control_lab_intervention"]
    assert len(cl_events) == 3
    assert {e["command"] for e in cl_events} == {"set_body_state", "restore_body_baseline"}
    assert all(e["mochling_id"] == "mochi-1" for e in cl_events)


def test_body_override_legacy_profile_has_no_gates(session):
    creature = session.habitat.primary_creature
    ack = session.dispatch_command(
        {"command": "set_body_state", "energy": 0.0, "fatigue": 1.0, "player_seq": 1})
    assert ack["status"] == "ok"
    # Legacy care profile: no exhaustion gate, no fatigue rest reflex.
    assert creature.is_exhausted is False
    assert creature.is_resting is False
    assert creature.body_state.energy == 0.0
    assert len(session.memory_bank) == 0


# --- 6. Experiment snapshot capture/restore ------------------------------------


def test_snapshot_capture_restore_and_reset_invalidation(session):
    session.step()
    session.step()
    ack = session.dispatch_command({"command": "capture_experiment_snapshot", "player_seq": 1})
    assert ack["status"] == "ok"
    summary = ack["snapshot"]
    assert summary["has_snapshot"] is True
    assert summary["captured_tick"] == session.habitat.tick == 2
    captured_body = session.habitat.body_state.to_dict()
    captured_entities = {eid: (e.position.x, e.position.y) for eid, e in session.habitat.entities.items()}
    captured_world_id = session.world_id
    epoch_before = session.timeline_epoch

    # Mutate the world: steer, edit body, advance.
    session.dispatch_command({"command": "set_steering", "enabled": True, "alpha": 8.0, "player_seq": 2})
    session.dispatch_command({"command": "set_body_state", "hunger": 0.99, "player_seq": 3})
    session.step()
    assert session.habitat.tick == 3

    ack = session.dispatch_command({"command": "restore_experiment_snapshot", "player_seq": 4})
    assert ack["status"] == "ok"
    assert session.habitat.tick == 2  # exact tick restored
    assert session.habitat.body_state.to_dict() == pytest.approx(captured_body)
    assert {eid: (e.position.x, e.position.y) for eid, e in session.habitat.entities.items()} == captured_entities
    # Restored timeline starts clean at baseline: steering cleared.
    assert session.brain.steering_config is None
    assert session.primary_cognition.control_lab["steering_enabled"] is False
    # Identity stays coherent: new world id, epoch advanced by exactly one,
    # and the snapshot summary still names the world it was captured in.
    assert session.world_id != captured_world_id
    assert session.timeline_epoch == epoch_before + 1
    assert session._experiment_snapshot["summary"]["captured_world_id"] == captured_world_id
    ws = session.get_world_state()
    assert ws.experiment_snapshot["has_snapshot"] is True
    assert ws.control_lab["steering"]["is_active"] is False

    # Restoring again is idempotent while the snapshot exists.
    ack = session.dispatch_command({"command": "restore_experiment_snapshot", "player_seq": 5})
    assert ack["status"] == "ok" and session.habitat.tick == 2

    # reset_world invalidates the snapshot cleanly.
    session.dispatch_command({"command": "reset_world", "seed": 7, "player_seq": 6})
    assert session._experiment_snapshot is None
    ack = session.dispatch_command({"command": "restore_experiment_snapshot", "player_seq": 7})
    assert ack["status"] == "error" and "no experiment snapshot" in ack["message"]


def test_population_snapshot_roundtrip(population):
    population.step()
    ack = population.dispatch_command({"command": "capture_experiment_snapshot", "player_seq": 1})
    assert ack["status"] == "ok"
    tick_at = population.habitat.tick
    bodies = {a.id: a.state.body_state.to_dict() for a in population.actors}
    mems = {a.id: len(a.cognition.memory_bank) for a in population.actors}

    population.dispatch_command(
        {"command": "set_steering", "mochling_id": "mochi-1", "enabled": True,
         "alpha": 8.0, "player_seq": 2})
    population.dispatch_command(
        {"command": "set_body_state", "mochling_id": "mochi-2", "hunger": 0.05, "player_seq": 3})
    population.step()
    assert population.habitat.tick == tick_at + 1

    epoch_before = population.timeline_epoch
    ack = population.dispatch_command({"command": "restore_experiment_snapshot", "player_seq": 4})
    assert ack["status"] == "ok"
    assert population.habitat.tick == tick_at
    for actor in population.actors:
        assert actor.state.body_state.to_dict() == pytest.approx(bodies[actor.id])
        assert len(actor.cognition.memory_bank) == mems[actor.id]
        assert actor.cognition.brain.steering_config is None
        assert actor.cognition.control_lab["steering_enabled"] is False
    assert population.timeline_epoch == epoch_before + 1

    population.dispatch_command({"command": "reset_world", "player_seq": 5})
    assert population._experiment_snapshot is None
    ack = population.dispatch_command({"command": "restore_experiment_snapshot", "player_seq": 6})
    assert ack["status"] == "error"


# --- 7. Server TCP integration while paused ------------------------------------


def _recv_frames(sock, buffer, want_ack_seq=None, max_frames=60):
    """Read newline frames until the wanted ACK and its post-command world_state.

    The server writer prioritizes ACK frames over the supersedable snapshot,
    so the fresh world_state can arrive after the ACK; wait for both.
    """
    ack = None
    latest_state = None
    state_after_ack = None
    for _ in range(max_frames):
        while "\n" not in buffer:
            chunk = sock.recv(4096).decode("utf-8")
            if not chunk:
                return ack, (state_after_ack or latest_state), buffer
            buffer += chunk
        line, buffer = buffer.split("\n", 1)
        if not line.strip():
            continue
        frame = json.loads(line)
        if frame.get("type") == "player_ack" and want_ack_seq is not None \
                and frame.get("player_seq") == want_ack_seq:
            ack = frame
        elif "protocol_version" in frame:
            latest_state = frame
            if ack is not None:
                state_after_ack = frame
        if ack is not None and state_after_ack is not None:
            break
        if want_ack_seq is None and latest_state is not None:
            break
    return ack, (state_after_ack or latest_state), buffer


def test_server_tcp_control_lab_while_paused():
    port = 19877
    sess = TerrariumSession(checkpoint_path=CKPT, ancestor_name=ANCESTOR, seed=42, device="cpu")
    sess.set_paused(True)
    server = TerrariumServer(session=sess, host="127.0.0.1", port=port, base_tick_rate=2.5)
    server.start()
    time.sleep(0.1)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", port))
        client.settimeout(5.0)
        buffer = ""
        # Initial world-state snapshot.
        _, state, buffer = _recv_frames(client, buffer)
        assert state is not None and state["is_paused"] is True
        assert "control_lab" in state  # structural field present on frames

        def send(payload):
            nonlocal buffer
            client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            ack, ws, buffer = _recv_frames(client, buffer, want_ack_seq=payload.get("player_seq"))
            assert ack is not None, f"no ACK for {payload['command']}"
            return ack, ws

        ack, ws = send({"command": "set_body_state", "hunger": 0.2, "energy": 0.9, "player_seq": 1})
        assert ack["status"] == "ok" and ack["body_state"]["hunger"] == 0.2
        assert ws["mochling"]["body"]["hunger"] == 0.2
        assert ws["control_lab"]["body"]["hunger"] == 0.2
        assert ws["control_lab"]["has_body_baseline"] is True

        ack, ws = send({"command": "set_steering", "enabled": True, "alpha": 8.0, "player_seq": 2})
        assert ack["status"] == "ok" and ack["steering"]["is_active"] is True
        assert ws["control_lab"]["steering"]["is_active"] is True
        assert ws["control_lab"]["steering"]["available"] is True
        assert ws["control_lab"]["steering"]["label"] == "Satiety-related neural direction (experimental)"

        ack, ws = send({"command": "preview_control_lab", "player_seq": 3})
        assert ack["status"] == "ok"
        preview = ack["preview"]
        assert preview["is_active"] is True
        assert any(abs(v) > 1e-6 for v in preview["prob_deltas"].values())
        assert ws["control_lab"]["last_preview"]["direction_id"] == DIRECTION

        ack, ws = send({"command": "step", "player_seq": 4})
        assert ack["status"] == "ok" and ws["tick"] == 1
        diff = ws["control_lab"]["last_execution_diff"]
        assert diff["steering_was_active"] is True and diff["prob_deltas"]

        ack, ws = send({"command": "capture_experiment_snapshot", "player_seq": 5})
        assert ack["status"] == "ok" and ack["snapshot"]["captured_tick"] == 1
        assert ws["experiment_snapshot"]["has_snapshot"] is True

        send({"command": "set_body_state", "hunger": 0.99, "player_seq": 6})
        ack, ws = send({"command": "step", "player_seq": 7})
        assert ws["tick"] == 2

        ack, ws = send({"command": "restore_experiment_snapshot", "player_seq": 8})
        assert ack["status"] == "ok"
        assert ws["tick"] == 1  # restored to the captured tick
        assert ws["mochling"]["body"]["hunger"] != 0.99
        assert ws["control_lab"]["steering"]["is_active"] is False  # clean baseline
    finally:
        client.close()
        server.stop()


# --- 8. Affect honesty ----------------------------------------------------------


def test_affect_status_is_honest_and_no_happiness_state(session):
    ws = session.get_world_state()
    affect = ws.control_lab["affect_status"]
    assert affect["supported"] is False
    assert affect["label"] == "Functional affect (research paused)"
    # No happiness KEY anywhere in the control_lab view (the honest disclaimer
    # prose mentions the word, but no state field is named happiness).
    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)
    assert "happiness" not in {k.lower() for k in keys(ws.control_lab)}
    assert "valence" not in {k.lower() for k in keys(ws.control_lab)}
    # BodyState itself has exactly the four homeostatic drives, no affect field.
    body = BodyState()
    assert set(body.to_dict()) == {"energy", "hunger", "fatigue", "curiosity"}
    assert not hasattr(body, "happiness")
    # Defaults are clean.
    assert default_control_lab_state()["steering_enabled"] is False
    assert default_control_lab_state()["history"] == []
    # Reset restores the clean Control Lab state.
    session.dispatch_command({"command": "set_body_state", "hunger": 0.1, "player_seq": 1})
    session.primary_cognition.reset(seed=42)
    assert session.primary_cognition.control_lab == default_control_lab_state()
    assert session.brain.steering_config is None

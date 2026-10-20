"""Unit tests for the deterministic day/night cycle and functional sleep rhythm."""

import json

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cli import parse_args
from mochi.terrarium.day_cycle import (
    DAY_LENGTH_SECONDS,
    NIGHT_ILLUMINATION_FLOOR,
    SLEEP_CONSOLIDATION_TICKS,
    SLEEP_RECOVERY_NIGHT_BONUS,
    day_cycle_dict,
    day_phase,
    illumination,
    is_night,
)
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import (
    SAVE_FORMAT_VERSION,
    SUPPORTED_SAVE_FORMAT_VERSIONS,
    TerrariumSaveManager,
)
from mochi.terrarium.protocol import DayCycleView, MochlingStateView, WorldState


# ---------------------------------------------------------------------------
# Pure day-cycle functions
# ---------------------------------------------------------------------------


def test_illumination_bounds_and_noon_peak():
    """Illumination stays within [floor, 1.0] and peaks at noon (phase 0)."""
    assert illumination(0.0) == pytest.approx(1.0)
    for i in range(0, 480):
        t = float(i) / 2.0
        value = illumination(t)
        assert NIGHT_ILLUMINATION_FLOOR <= value <= 1.0


def test_illumination_periodicity_and_determinism():
    """Illumination repeats exactly every day and is a pure function of sim time."""
    for i in range(24):
        t = float(i) * 11.3
        assert illumination(t) == pytest.approx(illumination(t + DAY_LENGTH_SECONDS))
        assert illumination(t) == pytest.approx(illumination(t))  # deterministic
    assert 0.0 <= day_phase(0.0) < 1.0
    assert day_phase(DAY_LENGTH_SECONDS) == pytest.approx(0.0)


def test_night_at_midnight_not_noon():
    """Midnight (phase 0.5) is night; noon is not."""
    assert is_night(DAY_LENGTH_SECONDS / 2.0) is True
    assert is_night(0.0) is False
    assert illumination(DAY_LENGTH_SECONDS / 2.0) == pytest.approx(NIGHT_ILLUMINATION_FLOOR)


def test_day_phase_rejects_invalid_arguments():
    """Non-positive or non-finite day lengths fail loudly."""
    with pytest.raises(ValueError):
        day_phase(0.0, day_length=0.0)
    with pytest.raises(ValueError):
        day_phase(0.0, day_length=-10.0)
    with pytest.raises(ValueError):
        illumination(float("inf"))


def test_day_cycle_dict_snapshot():
    """day_cycle_dict exposes a complete JSON-serializable snapshot."""
    snapshot = day_cycle_dict(sim_time=120.0, day_length=240.0, sleep_ticks=3,
                              is_sleeping=True, sleep_episodes=1, consolidations=1)
    assert snapshot["is_night"] is True
    assert snapshot["is_sleeping"] is True
    assert snapshot["sleep_ticks"] == 3
    assert snapshot["sleep_episodes"] == 1
    assert snapshot["consolidations"] == 1
    json.dumps(snapshot)  # must not raise


# ---------------------------------------------------------------------------
# Habitat circadian rest dynamics
# ---------------------------------------------------------------------------


def test_habitat_day_cycle_defaults_and_validation():
    """Fresh habitats start at noon defaults; invalid day lengths are rejected."""
    hab = TerrariumHabitat(seed=11)
    hab.reset()
    assert hab.day_length == DAY_LENGTH_SECONDS
    assert hab.sim_clock == 0.0
    assert hab.sleep_ticks == 0
    assert hab.sleep_episode_count == 0
    assert hab.sleep_consolidation_due is False
    assert hab.is_sleeping is False
    with pytest.raises(ValueError):
        TerrariumHabitat(seed=11, day_length=0.0)


def _nest_rest_habitat(sim_clock: float) -> TerrariumHabitat:
    """Fresh habitat with the creature resting in the nest at the given clock."""
    hab = TerrariumHabitat(seed=13)
    hab.reset()
    hab.creature_pos = Vec2D(hab.nest_pos.x, hab.nest_pos.y)
    hab.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.9, curiosity=0.5)
    hab.sim_clock = sim_clock
    return hab


def test_night_nest_wait_recovers_fatigue_faster_than_day():
    """Night sleep adds exactly fatigue_recovery * SLEEP_RECOVERY_NIGHT_BONUS extra recovery."""
    expected_base = 0.06 * 3.0  # daytime in-nest WAIT recovery (physiology engine)
    expected_bonus = 0.06 * SLEEP_RECOVERY_NIGHT_BONUS

    day_hab = _nest_rest_habitat(sim_clock=0.0)  # noon
    _, _, day_deltas = day_hab.step_simulation(Action(verb=ActionVerb.WAIT))

    night_hab = _nest_rest_habitat(sim_clock=DAY_LENGTH_SECONDS / 2.0)  # midnight
    _, _, night_deltas = night_hab.step_simulation(Action(verb=ActionVerb.WAIT))

    # Legacy daytime dynamics unchanged: exactly 3x fatigue recovery in nest.
    assert day_deltas["delta_fatigue"] == pytest.approx(-expected_base)
    assert day_hab.is_sleeping is False

    # Night sleep recovers faster by exactly the sleep bonus.
    assert night_deltas["delta_fatigue"] == pytest.approx(-expected_base - expected_bonus)
    assert night_hab.is_sleeping is True
    assert night_hab.sleep_ticks == 1


def test_sleep_consolidation_due_fires_exactly_once_per_episode():
    """Consolidation flag fires at exactly SLEEP_CONSOLIDATION_TICKS, never on continuation."""
    hab = _nest_rest_habitat(sim_clock=DAY_LENGTH_SECONDS / 2.0)
    for i in range(SLEEP_CONSOLIDATION_TICKS):
        hab.step_simulation(Action(verb=ActionVerb.WAIT))
        assert hab.sleep_consolidation_due is (i == SLEEP_CONSOLIDATION_TICKS - 1)
    assert hab.sleep_episode_count == 1

    # Continuing the same sleep episode must not re-fire the flag.
    hab.step_simulation(Action(verb=ActionVerb.WAIT))
    assert hab.sleep_consolidation_due is False
    assert hab.sleep_episode_count == 1
    assert hab.sleep_ticks == SLEEP_CONSOLIDATION_TICKS + 1


def test_sleep_streak_resets_outside_nest():
    """Leaving the nest (or acting during the day) resets the sleep streak."""
    hab = _nest_rest_habitat(sim_clock=DAY_LENGTH_SECONDS / 2.0)
    for _ in range(5):
        hab.step_simulation(Action(verb=ActionVerb.WAIT))
    assert hab.sleep_ticks == 5

    hab.creature_pos = Vec2D(10.0, 10.0)  # outside the nest zone, still night
    hab.step_simulation(Action(verb=ActionVerb.WAIT))
    assert hab.sleep_ticks == 0
    assert hab.is_sleeping is False


def test_daytime_wait_does_not_start_sleep():
    """Waiting in the nest at noon is ordinary rest, never sleep."""
    hab = _nest_rest_habitat(sim_clock=0.0)
    for _ in range(30):
        hab.step_simulation(Action(verb=ActionVerb.WAIT))
    assert hab.sleep_ticks == 0
    assert hab.is_sleeping is False
    assert hab.sleep_consolidation_due is False


# ---------------------------------------------------------------------------
# Protocol v1.3 views
# ---------------------------------------------------------------------------


def _sample_world_state() -> WorldState:
    return WorldState(
        tick=4,
        sim_time=1.6,
        is_paused=False,
        speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 2.5, "y": 2.5, "radius": 1.8},
        entities=[],
        mochling=MochlingStateView(
            position={"x": 2.5, "y": 2.5},
            heading=0.0,
            action={"verb": "wait", "target_id": None},
            action_status="success",
            body={"energy": 0.8, "hunger": 0.2, "fatigue": 0.3, "curiosity": 0.5},
            working_state={},
            appearance={},
            is_sleeping=True,
        ),
        player={},
        day_cycle=DayCycleView(
            sim_time=120.0,
            day_length=240.0,
            phase=0.5,
            illumination=0.05,
            is_night=True,
            sleep_ticks=7,
            is_sleeping=True,
            sleep_episodes=1,
            consolidations=1,
        ),
    )


def test_protocol_day_cycle_json_roundtrip():
    """WorldState with day_cycle and is_sleeping survives a JSON roundtrip."""
    state = _sample_world_state()
    restored = WorldState.from_dict(json.loads(state.to_json()))
    assert restored.day_cycle is not None
    assert restored.day_cycle.is_night is True
    assert restored.day_cycle.sleep_ticks == 7
    assert restored.day_cycle.consolidations == 1
    assert restored.mochling.is_sleeping is True


def test_protocol_legacy_payload_tolerance():
    """Payloads without day_cycle / is_sleeping (protocol 1.2) still decode."""
    data = json.loads(_sample_world_state().to_json())
    del data["day_cycle"]
    del data["mochling"]["is_sleeping"]
    restored = WorldState.from_dict(data)
    assert restored.day_cycle is None
    assert restored.mochling.is_sleeping is False


# ---------------------------------------------------------------------------
# Persistence format 1.4
# ---------------------------------------------------------------------------


def test_save_format_version_pins():
    """Format 1.4 is current; 1.2 and 1.3 remain loadable."""
    assert SAVE_FORMAT_VERSION == "1.4"
    assert {"1.2", "1.3"}.issubset(SUPPORTED_SAVE_FORMAT_VERSIONS)
    assert "1.4" in SUPPORTED_SAVE_FORMAT_VERSIONS


def test_persistence_day_cycle_roundtrip():
    """day_cycle fields and sleep_consolidation_count survive save/restore."""
    hab = TerrariumHabitat(seed=17, day_length=120.0)
    hab.reset()
    hab.sim_clock = 123.4
    hab.sleep_ticks = 7
    hab.sleep_episode_count = 2
    hab.sleep_consolidation_due = True
    bank = EngramMemoryBank(capacity=10)
    appearance = MochlingAppearance(pattern_seed=17)

    bundle = TerrariumSaveManager.save_to_dict(
        hab, bank, appearance, "mvp-0.11", sleep_consolidation_count=3
    )
    assert bundle["format_version"] == "1.4"
    assert bundle["sleep_consolidation_count"] == 3

    hab2 = TerrariumHabitat(seed=17, day_length=240.0)
    hab2.reset()
    bank2 = EngramMemoryBank(capacity=10)
    meta = TerrariumSaveManager.restore_from_dict(bundle, habitat=hab2, memory_bank=bank2)

    assert hab2.day_length == pytest.approx(120.0)
    assert hab2.sim_clock == pytest.approx(123.4)
    assert hab2.sleep_ticks == 7
    assert hab2.sleep_episode_count == 2
    assert hab2.sleep_consolidation_due is True
    assert meta["sleep_consolidation_count"] == 3


def test_persistence_rejects_invalid_day_cycle():
    """Corrupt day_cycle save data fails loudly instead of silently defaulting."""
    hab = TerrariumHabitat(seed=17, day_length=120.0)
    hab.reset()
    bank = EngramMemoryBank(capacity=10)
    appearance = MochlingAppearance(pattern_seed=17)
    bundle = TerrariumSaveManager.save_to_dict(hab, bank, appearance, "mvp-0.11")
    bundle["day_cycle"]["day_length"] = 0.0
    hab2 = TerrariumHabitat(seed=17)
    hab2.reset()
    bank2 = EngramMemoryBank(capacity=10)
    with pytest.raises(ValueError):
        TerrariumSaveManager.restore_from_dict(bundle, habitat=hab2, memory_bank=bank2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_day_length_flag():
    """--day-length overrides the default 240 s day."""
    assert parse_args([]).day_length == pytest.approx(240.0)
    parsed = parse_args(["--day-length", "120"])
    assert parsed.day_length == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# Session integration (requires a local bridge checkpoint)
# ---------------------------------------------------------------------------

CHECKPOINT = "checkpoints/grounding/childes_mvp07b_bridge.pt"


@pytest.mark.skipif(
    not __import__("pathlib").Path(CHECKPOINT).exists(),
    reason="bridge checkpoint not fetched locally",
)
def test_session_reports_day_cycle_and_consumes_consolidation(tmp_path):
    """Session world state exposes day_cycle and consumes the consolidation flag exactly once."""
    from mochi.terrarium.session import TerrariumSession

    session = TerrariumSession(
        checkpoint_path=CHECKPOINT,
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
        log_session=True,
        log_dir=tmp_path / "logs",
    )

    state = session.get_world_state()
    assert state.day_cycle is not None
    assert state.day_cycle.day_length == pytest.approx(DAY_LENGTH_SECONDS)
    assert 0.0 <= state.day_cycle.illumination <= 1.0
    assert isinstance(state.day_cycle.is_night, bool)
    assert state.mochling.is_sleeping is False

    # Simulate a sleep episode completing its consolidation window.
    session.habitat.sleep_consolidation_due = True
    session.step_cognition()
    assert session.habitat.sleep_consolidation_due is False
    assert session.sleep_consolidation_count == 1

    # The audit log records the day cycle for every telemetry entry.
    log_file = session.log_file
    assert log_file is not None and log_file.exists()
    last_entry = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert "day_cycle" in last_entry
    assert last_entry["day_cycle"]["day_length"] == pytest.approx(DAY_LENGTH_SECONDS)


def test_restore_preserves_active_sleep_snapshot():
    hab = _nest_rest_habitat(DAY_LENGTH_SECONDS / 2)
    hab.step_simulation(Action(verb=ActionVerb.WAIT))
    bundle = TerrariumSaveManager.save_to_dict(
        hab, EngramMemoryBank(), MochlingAppearance(), "mvp-0.11"
    )
    restored = TerrariumHabitat(seed=13)
    restored.reset()
    TerrariumSaveManager.restore_from_dict(bundle, habitat=restored)
    assert restored.is_sleeping is True
    assert restored.sleep_ticks == hab.sleep_ticks
    assert restored.sim_clock == hab.sim_clock


@pytest.mark.parametrize("version", ["1.2", "1.3"])
def test_legacy_load_clears_sleep_state_of_previous_world(version):
    source = TerrariumHabitat(seed=13)
    source.reset()
    bundle = TerrariumSaveManager.save_to_dict(
        source, EngramMemoryBank(), MochlingAppearance(), "mvp-0.11"
    )
    bundle["format_version"] = version
    del bundle["day_cycle"]
    restored = _nest_rest_habitat(DAY_LENGTH_SECONDS / 2)
    restored.step_simulation(Action(verb=ActionVerb.WAIT))
    restored.sleep_episode_count = 2
    restored.sleep_consolidation_due = True
    TerrariumSaveManager.restore_from_dict(bundle, habitat=restored)
    assert restored.sim_clock == 0.0
    assert restored.sleep_ticks == 0
    assert restored.sleep_episode_count == 0
    assert restored.sleep_consolidation_due is False
    assert restored.is_sleeping is False


def test_current_save_requires_day_cycle_state():
    hab = TerrariumHabitat(seed=13)
    hab.reset()
    bundle = TerrariumSaveManager.save_to_dict(
        hab, EngramMemoryBank(), MochlingAppearance(), "mvp-0.11"
    )
    del bundle["day_cycle"]
    with pytest.raises(ValueError, match="day_cycle"):
        TerrariumSaveManager.restore_from_dict(bundle, habitat=hab)

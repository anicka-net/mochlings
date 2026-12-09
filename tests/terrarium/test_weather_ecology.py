"""Gentle deterministic weather & ecological regrowth (Workstream A backend).

Covers the binding invariants for the weather feature:

* determinism under the integer seed, from a private RNG stream that never
  consumes `habitat.rng`, the ambient stream, the controller RNGs, or the
  global `random` module;
* the honest 1.5x ecological effect of `light_rain` on depleted-food
  replenishment timers and garden plant regrowth (exactly `dt` otherwise);
* `WorldState.weather` wire serialization and the save/load round trip,
  including backward-compatible loading of older saves that lack `weather`.
"""

from __future__ import annotations

import random

import pytest

from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import (
    TerrariumHabitat,
    WEATHER_KINDS,
    weather_rng_seed,
)
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.protocol import (
    CaretakerView,
    EntityView,
    MochlingStateView,
    WorldState,
)


def _pin_weather(habitat: TerrariumHabitat, kind: str) -> None:
    """Force a weather condition and freeze it for the duration of a test."""
    assert kind in WEATHER_KINDS
    habitat.weather_kind = kind
    habitat.weather_intensity = 0.0 if kind == "clear" else 0.70
    habitat.weather_remaining_s = 100000.0


def _force_transition(habitat: TerrariumHabitat) -> None:
    """Exhaust the current weather window so the next step must transition."""
    habitat.weather_remaining_s = 0.0
    habitat.step_physics(0.05)


def _collect_transitions(habitat: TerrariumHabitat, count: int) -> list[tuple]:
    records = []
    for _ in range(count):
        _force_transition(habitat)
        records.append((habitat.weather_kind,
                        round(habitat.weather_intensity, 9),
                        round(habitat.weather_remaining_s, 9)))
    return records


# --- determinism & RNG-stream isolation -------------------------------------


def test_initial_weather_state_is_calm():
    habitat = TerrariumHabitat(seed=11)
    assert WEATHER_KINDS == ("clear", "sunbeams", "light_rain", "warm_breeze")
    assert habitat.weather_kind == "clear"
    assert habitat.weather_intensity == 0.0
    assert habitat.weather_remaining_s == pytest.approx(45.0)
    view = habitat.weather_view()
    assert view == {"kind": "clear", "intensity": 0.0, "remaining_s": 45.0}


def test_weather_remaining_decrements_with_dt():
    habitat = TerrariumHabitat(seed=12)
    habitat.step_physics(0.5)
    assert habitat.weather_kind == "clear"
    assert habitat.weather_remaining_s == pytest.approx(44.5)


def test_weather_transitions_are_deterministic_under_same_seed():
    first = TerrariumHabitat(seed=1234)
    second = TerrariumHabitat(seed=1234)
    runs_first = _collect_transitions(first, 40)
    runs_second = _collect_transitions(second, 40)
    assert runs_first == runs_second

    kinds = {kind for kind, _, _ in runs_first}
    assert kinds <= set(WEATHER_KINDS)
    # 40 weighted draws from a fixed seed exercise several kinds.
    assert len(kinds) >= 2
    for kind, intensity, remaining in runs_first:
        if kind == "clear":
            assert intensity == 0.0
        else:
            assert 0.45 - 1e-9 <= intensity <= 0.90 + 1e-9
        assert 35.0 - 1e-9 <= remaining <= 75.0 + 1e-9


def test_weather_never_mutates_habitat_rng_or_global_random():
    habitat = TerrariumHabitat(seed=77)
    habitat_rng_before = habitat.rng.getstate()
    ambient_rng_before = habitat._ambient_rng.getstate()
    global_before = random.getstate()
    weather_rng_before = habitat._weather_rng.getstate()

    # 120 s of simulated time: the initial 45 s window expires and at least
    # one deterministic transition fires. The flat-debug world with an empty
    # replenishment queue performs no `habitat.rng` draws of its own.
    for _ in range(1200):
        habitat.step_physics(0.05)

    assert habitat.rng.getstate() == habitat_rng_before
    assert habitat._ambient_rng.getstate() == ambient_rng_before
    assert random.getstate() == global_before
    # The private weather stream did advance, and differently per seed.
    assert habitat._weather_rng.getstate() != weather_rng_before
    other = TerrariumHabitat(seed=78)
    for _ in range(1200):
        other.step_physics(0.05)
    assert other._weather_rng.getstate() != habitat._weather_rng.getstate()


def test_reset_restores_calm_weather_and_reseeds_private_stream():
    habitat = TerrariumHabitat(seed=5)
    _collect_transitions(habitat, 3)
    assert habitat.weather_kind != "clear" or habitat.weather_intensity != 0.0

    habitat.reset(seed=9)
    assert habitat.weather_kind == "clear"
    assert habitat.weather_intensity == 0.0
    assert habitat.weather_remaining_s == pytest.approx(45.0)
    assert habitat._weather_rng.getstate() == random.Random(weather_rng_seed(9)).getstate()


def test_weather_view_rounds_and_clamps():
    habitat = TerrariumHabitat(seed=13)
    habitat.weather_kind = "light_rain"
    habitat.weather_intensity = 0.6123456
    habitat.weather_remaining_s = -0.02
    assert habitat.weather_view() == {
        "kind": "light_rain", "intensity": 0.612, "remaining_s": 0.0}


# --- honest ecological effect: light rain -------------------------------------


def test_light_rain_accelerates_replenishment_timers_1_5x():
    clear_habitat = TerrariumHabitat(seed=42)
    rain_habitat = TerrariumHabitat(seed=42)
    for habitat in (clear_habitat, rain_habitat):
        habitat.queue_replenishment(habitat.entities["red_berry"], delay=10.0)
    _pin_weather(rain_habitat, "light_rain")

    for _ in range(10):
        clear_habitat.step_physics(0.5)
        rain_habitat.step_physics(0.5)

    # Clear: 10 * 0.5 s elapsed -> timer at 5.0.
    # Rain: 10 * 0.5 s * 1.5 -> timer at 2.5 (exactly 1.5x faster).
    assert clear_habitat.replenishment_queue[0]["time_left"] == pytest.approx(5.0)
    assert rain_habitat.replenishment_queue[0]["time_left"] == pytest.approx(2.5)


def test_light_rain_accelerates_garden_regrowth_1_5x():
    clear_habitat = TerrariumHabitat(seed=42)
    rain_habitat = TerrariumHabitat(seed=42)
    for habitat in (clear_habitat, rain_habitat):
        habitat.enable_garden()
    _pin_weather(rain_habitat, "light_rain")

    plant_id = sorted(clear_habitat.garden.plants)[0]
    for habitat in (clear_habitat, rain_habitat):
        assert habitat.garden.harvest(habitat, plant_id) is not None
        assert habitat.garden.plants[plant_id].regrow_remaining == pytest.approx(35.0)

    for _ in range(20):
        clear_habitat.step_physics(0.5)
        rain_habitat.step_physics(0.5)

    # Clear advanced 20 * 0.5 = 10.0 s; rain advanced 15.0 s (1.5x).
    assert clear_habitat.garden.plants[plant_id].regrow_remaining == pytest.approx(25.0)
    assert rain_habitat.garden.plants[plant_id].regrow_remaining == pytest.approx(20.0)


def test_non_rain_weather_leaves_ecology_at_1x():
    clear_habitat = TerrariumHabitat(seed=42)
    breeze_habitat = TerrariumHabitat(seed=42)
    for habitat in (clear_habitat, breeze_habitat):
        habitat.queue_replenishment(habitat.entities["red_berry"], delay=10.0)
    _pin_weather(breeze_habitat, "warm_breeze")

    for _ in range(10):
        clear_habitat.step_physics(0.5)
        breeze_habitat.step_physics(0.5)

    assert (clear_habitat.replenishment_queue[0]["time_left"]
            == pytest.approx(breeze_habitat.replenishment_queue[0]["time_left"])
            == pytest.approx(5.0))


# --- WorldState.weather wire serialization ------------------------------------


def _minimal_world_state(weather=None) -> WorldState:
    entity = EntityView(id="red_berry", position={"x": 5.0, "y": 4.0},
                        shape="circle", color="red")
    mochling = MochlingStateView(
        position={"x": 3.0, "y": 3.0}, heading=0.0,
        action={"verb": "wait", "target_id": None}, action_status="executed",
        body={"energy": 0.8, "hunger": 0.3, "fatigue": 0.1, "curiosity": 0.7},
        working_state={}, appearance={},
    )
    return WorldState(
        tick=7, sim_time=2.8, is_paused=False, speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 2.5, "y": 2.5, "radius": 1.8},
        entities=[entity], mochling=mochling, player=CaretakerView(),
        weather=weather,
    )


def test_world_state_weather_serialization_round_trip():
    weather = {"kind": "sunbeams", "intensity": 0.623, "remaining_s": 51.2}
    state = _minimal_world_state(weather=weather)
    data = state.to_dict()
    assert data["weather"] == weather
    restored = WorldState.from_dict(data)
    assert restored.weather == weather


def test_world_state_omits_weather_key_when_none():
    data = _minimal_world_state().to_dict()
    assert "weather" not in data
    restored = WorldState.from_dict(data)
    assert restored.weather is None


# --- persistence: save / load round trip & backward compatibility -------------


def _save_bundle(habitat: TerrariumHabitat) -> dict:
    return TerrariumSaveManager.save_to_dict(
        habitat=habitat,
        memory_bank=EngramMemoryBank(capacity=10),
        appearance=MochlingAppearance(),
        checkpoint_id="ckpt-weather-test",
        seed=habitat.seed,
    )


def _restore(data: dict, habitat: TerrariumHabitat) -> None:
    TerrariumSaveManager.restore_from_dict(
        data, habitat=habitat, memory_bank=EngramMemoryBank(capacity=10))


def test_save_load_round_trips_weather_state_and_private_rng():
    habitat = TerrariumHabitat(seed=321)
    _force_transition(habitat)  # advance into some non-initial weather
    kind = habitat.weather_kind
    intensity = habitat.weather_intensity
    remaining = habitat.weather_remaining_s
    weather_rng_state = habitat._weather_rng.getstate()

    data = _save_bundle(habitat)
    assert data["weather"]["kind"] == kind
    assert data["weather"]["intensity"] == pytest.approx(intensity)
    assert data["weather"]["remaining_s"] == pytest.approx(remaining)

    # Dirty the live weather, then restore the exact continuation.
    _pin_weather(habitat, "warm_breeze")
    habitat._weather_rng = random.Random(999)
    _restore(data, habitat)

    assert habitat.weather_kind == kind
    assert habitat.weather_intensity == pytest.approx(intensity)
    assert habitat.weather_remaining_s == pytest.approx(remaining)
    assert habitat._weather_rng.getstate() == weather_rng_state

    # The restored private stream continues the identical schedule.
    live = _collect_transitions(habitat, 10)
    reference = TerrariumHabitat(seed=321)
    _force_transition(reference)
    replay = _collect_transitions(reference, 10)
    assert live == replay


def test_load_older_save_without_weather_defaults_to_clear():
    habitat = TerrariumHabitat(seed=654)
    data = _save_bundle(habitat)
    del data["weather"]  # a save written before the weather feature

    _pin_weather(habitat, "light_rain")
    _restore(data, habitat)

    assert habitat.weather_kind == "clear"
    assert habitat.weather_intensity == 0.0
    assert habitat.weather_remaining_s == pytest.approx(
        TerrariumHabitat.WEATHER_INITIAL_REMAINING_S)
    assert habitat._weather_rng.getstate() == random.Random(
        weather_rng_seed(654)).getstate()


def test_malformed_weather_block_rejects_restore_atomically():
    habitat = TerrariumHabitat(seed=987)
    _pin_weather(habitat, "warm_breeze")
    for bad in ({"kind": "thunderstorm", "intensity": 0.5, "remaining_s": 10.0},
                {"kind": "sunbeams", "intensity": 1.7, "remaining_s": 10.0},
                {"kind": "clear", "intensity": 0.4, "remaining_s": 10.0},
                {"kind": "light_rain", "intensity": 0.5, "remaining_s": -1.0}):
        data = _save_bundle(habitat)
        data["weather"] = bad
        with pytest.raises(ValueError):
            _restore(data, habitat)
        # The live world was untouched by the refused restore.
        assert habitat.weather_kind == "warm_breeze"
        assert habitat.weather_intensity == pytest.approx(0.70)

"""Tests verifying biological state machines and autonomous metabolic dynamics."""

from mochi.core.physiology import BodyState, PhysiologyEngine


def test_body_state_normalization_bounds():
    """BodyState variables must clamp strictly within [0.0, 1.0]."""
    state_overflow = BodyState(energy=1.5, hunger=2.0, fatigue=-0.5, curiosity=99.0)
    assert state_overflow.energy == 1.0
    assert state_overflow.hunger == 1.0
    assert state_overflow.fatigue == 0.0
    assert state_overflow.curiosity == 1.0


def test_metabolic_decay_and_hunger_rise():
    """Resting without food burns baseline energy and increases hunger."""
    engine = PhysiologyEngine(base_metabolism=0.01)
    initial = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.5)

    next_state, deltas = engine.step(initial, action_verb="wait")

    assert next_state.energy < initial.energy
    assert next_state.hunger > initial.hunger
    assert deltas["delta_energy"] < 0
    assert deltas["delta_hunger"] > 0


def test_movement_expends_more_energy_and_accumulates_fatigue():
    """Approaching expends movement energy and accumulates fatigue."""
    engine = PhysiologyEngine()
    initial = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.5)

    moving_state, _ = engine.step(initial, action_verb="approach")

    assert moving_state.energy < initial.energy
    assert moving_state.fatigue > initial.fatigue


def test_waiting_recovers_fatigue():
    """Resting reduces fatigue."""
    engine = PhysiologyEngine()
    fatigued = BodyState(energy=0.6, hunger=0.3, fatigue=0.8, curiosity=0.3)

    rested_state, deltas = engine.step(fatigued, action_verb="wait")

    assert rested_state.fatigue < fatigued.fatigue
    assert deltas["delta_fatigue"] < 0


def test_food_consumption_restores_energy_and_relieves_hunger():
    """Eating food yields energy gain and decreases hunger."""
    engine = PhysiologyEngine()
    hungry = BodyState(energy=0.4, hunger=0.6, fatigue=0.2, curiosity=0.4)

    fed_state, deltas = engine.step(hungry, action_verb="eat", nutrition_gained=0.4)

    assert fed_state.energy > hungry.energy
    assert fed_state.hunger < hungry.hunger
    assert deltas["delta_energy"] > 0
    assert deltas["delta_hunger"] < 0


def test_novel_stimuli_boosts_curiosity():
    """Perceiving uninspected novel items increases curiosity."""
    engine = PhysiologyEngine()
    bored = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.2)

    stimulated_state, deltas = engine.step(bored, action_verb="wait", novel_stimuli_count=2)

    assert stimulated_state.curiosity > bored.curiosity
    assert deltas["delta_curiosity"] > 0

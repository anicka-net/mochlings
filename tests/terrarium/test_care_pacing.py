"""Per-profile authored pacing (cozy-v3) and the untouched older profiles.

The 29 October 2026 activity audit measured that under cozy-v2 a creature which
cannot yet feed itself spends most decisions immobilized: the passive recovery
episode (200+ decisions) is several times longer than the active window it
follows, and a misdirected stride is billed a full movement cost. cozy-v3 keeps
cozy-v2's nonlethal exhaustion gate and only reprices two authored numbers: the
movement part of an expense, and the gross passive recovery.

These tests pin that (a) cozy-v2 and the older profiles are numerically unchanged,
(b) the new knobs do exactly what they say and nothing else, and (c) the profile
reaches the physiology engine and the care view through a real session.
"""

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.terrarium.care import care_view
from mochi.terrarium.cli import parse_args
from mochi.terrarium.day_cycle import (
    CARE_EXPENSE_SCALES,
    CARE_PROFILE_COZY_V1,
    CARE_PROFILE_COZY_V2,
    CARE_PROFILE_COZY_V3,
    CARE_PROFILE_LEGACY,
    CARE_PROFILES,
    COZY_V3_EXHAUSTION_RECOVERY_ENERGY,
    COZY_V3_MOVEMENT_EXPENSE_SCALE,
    EXHAUSTION_EXIT_ENERGY,
    EXHAUSTION_RECOVERY_ENERGY,
    EXHAUSTION_WARNING_ENERGY,
    care_pacing,
    profile_has_energy_exhaustion,
    profile_has_fatigue_rest,
)
from tests.terrarium.test_population import scripted_population


def _runtime(profile, action=Action(ActionVerb.APPROACH, "red_berry")):
    runtime = scripted_population(action)
    runtime.family.care_profile = profile
    return runtime


def _outside_nest_actor(runtime, energy=0.005):
    actor = runtime.actors[0]
    actor.state.position = Vec2D(15.0, 10.0)
    actor.state.body_state = BodyState(energy=energy, hunger=0.6, fatigue=0.0, curiosity=0.5)
    return actor


# --------------------------------------------------------------------------
# 1. The older profiles are byte-identical to the documented constants
# --------------------------------------------------------------------------

def test_historical_profiles_have_zero_pacing_delta():
    for profile in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2):
        pacing = care_pacing(profile)
        assert pacing["movement_expense_scale"] == 1.0
        assert pacing["exhaustion_recovery_energy"] == EXHAUSTION_RECOVERY_ENERGY
        assert pacing["exhaustion_exit_energy"] == EXHAUSTION_EXIT_ENERGY
        # cozy-v2 remains the default family-demo profile and the only historical
        # profile with the exhaustion gate; cozy-v1 must never start gating.
        assert profile_has_energy_exhaustion(profile) == (profile == CARE_PROFILE_COZY_V2)
        assert profile_has_fatigue_rest(profile) == (
            profile in (CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2))
    assert CARE_PROFILE_COZY_V3 in CARE_PROFILES
    assert CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V3] == CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2]
    with pytest.raises(ValueError, match="Unknown care profile"):
        care_pacing("cozy-v9")


def test_cozy_v3_keeps_the_gate_and_both_body_reflexes():
    assert profile_has_energy_exhaustion(CARE_PROFILE_COZY_V3)
    assert profile_has_fatigue_rest(CARE_PROFILE_COZY_V3)
    pacing = care_pacing(CARE_PROFILE_COZY_V3)
    assert pacing["movement_expense_scale"] == COZY_V3_MOVEMENT_EXPENSE_SCALE == 0.6
    assert pacing["exhaustion_recovery_energy"] == COZY_V3_EXHAUSTION_RECOVERY_ENERGY == 0.0045
    # The release threshold is deliberately NOT changed: the audit showed a lower
    # exit shortens the episode but buys no extra meals over a cheaper stride.
    assert pacing["exhaustion_exit_energy"] == EXHAUSTION_EXIT_ENERGY


# --------------------------------------------------------------------------
# 2. The movement knob reprices a stride and nothing else
# --------------------------------------------------------------------------

def test_movement_scale_only_reprices_movement():
    engine = PhysiologyEngine()
    scale = CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2]
    baseline_approach, base_deltas = engine.step(
        BodyState(energy=0.5), "approach", expense_scale=scale)
    cheap_approach, cheap_deltas = engine.step(
        BodyState(energy=0.5), "approach", expense_scale=scale,
        movement_expense_scale=COZY_V3_MOVEMENT_EXPENSE_SCALE)
    # cozy-v2: 0.00125 basal + 0.02 * 0.25 movement
    assert base_deltas["delta_energy_expense"] == pytest.approx(-0.00625)
    # cozy-v3: 0.00125 basal + 0.02 * 0.6 * 0.25 movement
    assert cheap_deltas["delta_energy_expense"] == pytest.approx(-0.00425)
    assert baseline_approach.energy == pytest.approx(0.5 - 0.00625)
    assert cheap_approach.energy == pytest.approx(0.5 - 0.00425)

    # Being alive or idle costs exactly the same under both profiles.
    for verb in ("wait", "look", "eat"):
        _, base = engine.step(BodyState(energy=0.5), verb, expense_scale=scale)
        _, cheap = engine.step(BodyState(energy=0.5), verb, expense_scale=scale,
                               movement_expense_scale=COZY_V3_MOVEMENT_EXPENSE_SCALE)
        assert cheap["delta_energy_expense"] == pytest.approx(base["delta_energy_expense"])

    # Push is a movement-ish action and is repriced with the same multiplier.
    _, base_push = engine.step(BodyState(energy=0.5), "push", expense_scale=scale)
    _, cheap_push = engine.step(BodyState(energy=0.5), "push", expense_scale=scale,
                                movement_expense_scale=COZY_V3_MOVEMENT_EXPENSE_SCALE)
    assert base_push["delta_energy_expense"] == pytest.approx(-(0.00125 + 0.02 * 1.25 * 0.25))
    assert cheap_push["delta_energy_expense"] == pytest.approx(
        -(0.00125 + 0.02 * 1.25 * 0.6 * 0.25))


def test_invalid_movement_scale_is_rejected():
    engine = PhysiologyEngine()
    for bad in (0.0, -1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="movement_expense_scale"):
            engine.step(BodyState(energy=0.5), "approach", movement_expense_scale=bad)


# --------------------------------------------------------------------------
# 3. Faster recovery is a real net gain, not a relabelled cost
# --------------------------------------------------------------------------

def test_cozy_v3_net_exhausted_recovery_and_episode_length():
    engine = PhysiologyEngine()
    scale = CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V3]
    recovery = care_pacing(CARE_PROFILE_COZY_V3)["exhaustion_recovery_energy"]

    # An exhausted decision is an executed WAIT outside the nest.
    cozy2_state, cozy2 = engine.step(
        BodyState(energy=0.1), "wait", expense_scale=scale,
        recovery_energy=EXHAUSTION_RECOVERY_ENERGY)
    cozy3_state, cozy3 = engine.step(
        BodyState(energy=0.1), "wait", expense_scale=scale, recovery_energy=recovery)
    assert cozy2["delta_energy_recovery"] == pytest.approx(EXHAUSTION_RECOVERY_ENERGY)
    assert cozy3["delta_energy_recovery"] == pytest.approx(recovery)
    assert cozy2["delta_energy"] == pytest.approx(EXHAUSTION_RECOVERY_ENERGY - 0.00175)
    assert cozy3["delta_energy"] == pytest.approx(recovery - 0.00175)
    # Documented cozy-v2 timing: 0.25 energy at +0.00125/tick is 200 decisions.
    assert round(EXHAUSTION_EXIT_ENERGY / cozy2["delta_energy"]) == 200
    # cozy-v3: 0.25 energy at +0.00275/tick is 91 decisions, i.e. less than half
    # the gated window. This is the whole point of the profile.
    assert round(EXHAUSTION_EXIT_ENERGY / cozy3["delta_energy"]) == 91


# --------------------------------------------------------------------------
# 4. The runtime honours the profile end to end
# --------------------------------------------------------------------------

def test_runtime_applies_cozy_v3_gate_and_recovery():
    runtime = _runtime(CARE_PROFILE_COZY_V3)
    actor = _outside_nest_actor(runtime, energy=0.004)
    spending = runtime.step()[actor.id]
    assert spending["executed_action"]["source"] == "controller"
    assert spending["outcome"]["deltas"]["delta_energy_expense"] == pytest.approx(-0.00425)
    assert actor.state.body_state.energy == 0.0
    gated = runtime.step()[actor.id]
    assert gated["body_gates"]["exhaustion"]["active"]
    assert gated["executed_action"]["status"] == "physiological_exhaustion"
    assert gated["outcome"]["deltas"]["delta_energy_recovery"] == pytest.approx(
        COZY_V3_EXHAUSTION_RECOVERY_ENERGY)
    assert gated["outcome"]["deltas"]["delta_energy"] == pytest.approx(
        COZY_V3_EXHAUSTION_RECOVERY_ENERGY - 0.00175)


def test_runtime_still_bills_the_cozy_v2_stride_unchanged():
    runtime = _runtime(CARE_PROFILE_COZY_V2)
    actor = _outside_nest_actor(runtime, energy=0.5)
    audit = runtime.step()[actor.id]
    assert audit["executed_action"]["verb"] == "approach"
    assert audit["outcome"]["deltas"]["delta_energy_expense"] == pytest.approx(-0.00625)


def test_legacy_profile_never_enters_the_gate_even_at_zero_energy():
    runtime = _runtime(CARE_PROFILE_LEGACY)
    actor = _outside_nest_actor(runtime)
    runtime.step()
    audit = runtime.step()[actor.id]
    assert not audit["body_gates"]["exhaustion"]["active"]
    assert not actor.state.is_exhausted


# --------------------------------------------------------------------------
# 5. The care view reports the pacing it actually uses
# --------------------------------------------------------------------------

def test_care_view_reports_the_profile_pacing_through_its_existing_rows():
    """The care view keeps its long-standing shape: no new protocol keys.

    The per-actor exhaustion row already reports the gross recovery and the release
    threshold, so it is the honest place to show what cozy-v3 actually uses. Adding
    keys to `profile` instead would grow every world_state frame for no consumer.
    """
    runtime = _runtime(CARE_PROFILE_COZY_V3)
    view = care_view(runtime.habitat,
                     [(a.id, a.state) for a in runtime.actors],
                     care_profile=CARE_PROFILE_COZY_V3)
    assert view["profile"]["name"] == CARE_PROFILE_COZY_V3
    row = view["actors"][0]["exhaustion"]
    assert row["enabled"] is True
    assert row["gross_recovery_energy_per_decision"] == COZY_V3_EXHAUSTION_RECOVERY_ENERGY
    assert row["exit_energy"] == EXHAUSTION_EXIT_ENERGY
    assert row["warning_energy"] == EXHAUSTION_WARNING_ENERGY

    cozy2 = care_view(runtime.habitat, [(a.id, a.state) for a in runtime.actors],
                      care_profile=CARE_PROFILE_COZY_V2)
    assert (cozy2["actors"][0]["exhaustion"]["gross_recovery_energy_per_decision"]
            == EXHAUSTION_RECOVERY_ENERGY)


# --------------------------------------------------------------------------
# 6. CLI selection
# --------------------------------------------------------------------------

def test_cli_accepts_and_defaults_care_profile():
    assert parse_args([]).care_profile is None
    assert parse_args(["--care-profile", "cozy-v3"]).care_profile == CARE_PROFILE_COZY_V3
    assert parse_args(["--care-profile", "cozy-v2", "--family-demo"]).care_profile == CARE_PROFILE_COZY_V2
    with pytest.raises(SystemExit):
        parse_args(["--care-profile", "cozy-v9"])


def test_session_forwards_the_requested_profile_to_the_runtime():
    from mochi.terrarium.population_session import PopulationSession
    session = PopulationSession(seed=42, count=1, habitat_profile="layered_habitat",
                                care_profile=CARE_PROFILE_COZY_V3)
    assert session.runtime.family.care_profile == CARE_PROFILE_COZY_V3
    actor = session.actors[0]
    # The engine path is priced by the profile: one approach costs 0.00425, not
    # the 0.00625 a cozy-v2 session would bill.
    actor.state.body_state = BodyState(energy=0.5, hunger=0.4, fatigue=0.0, curiosity=0.5)
    actor.state.position = Vec2D(15.0, 10.0)
    session.step(force_step=True)
    audit = session.runtime.last_step_audits["mochi-1"]
    if audit["executed_action"]["verb"] in ("approach", "retreat"):
        assert audit["outcome"]["deltas"]["delta_energy_expense"] == pytest.approx(-0.00425)
    else:
        assert audit["outcome"]["deltas"]["delta_energy_expense"] > -0.00425

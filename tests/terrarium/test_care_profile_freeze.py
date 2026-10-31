"""Pins the care-profile freeze declared on 2026-10-30.

`cozy-v3` is an opt-in research profile, not a default. During the binding study it must keep its
authored constants exactly as they are, so that any behaviour measured in that study is not a side
effect of pacing drift. `cozy-v2` stays the default for the prepared family demo, and the historical
profiles keep their original constants.

These tests are deliberately about numbers, not behaviour: they fail if someone edits a pacing
constant during the study, which is the whole point of a freeze.
"""

from __future__ import annotations

import pytest

from mochi.terrarium.day_cycle import (
    CARE_EXPENSE_SCALES,
    CARE_PACING,
    CARE_PROFILE_COZY_V1,
    CARE_PROFILE_COZY_V2,
    CARE_PROFILE_COZY_V3,
    CARE_PROFILE_LEGACY,
    CARE_PROFILES,
    COZY_V3_EXHAUSTION_RECOVERY_ENERGY,
    COZY_V3_MOVEMENT_EXPENSE_SCALE,
    EXHAUSTION_EXIT_ENERGY,
    EXHAUSTION_RECOVERY_ENERGY,
    care_pacing,
    profile_has_energy_exhaustion,
    profile_has_fatigue_rest,
)


def test_cozy_v3_is_opt_in_and_cozy_v2_is_the_default_profile_name():
    # cozy-v2 must remain the default for the prepared demo; cozy-v3 is reachable only by naming it.
    assert CARE_PROFILE_COZY_V2 == "cozy-v2"
    assert CARE_PROFILE_COZY_V3 == "cozy-v3"
    assert CARE_PROFILES.index(CARE_PROFILE_COZY_V2) < CARE_PROFILES.index(CARE_PROFILE_COZY_V3)


def test_cozy_v3_constants_are_frozen():
    # The two authored constants of the 29 October 2026 activity-audit profile.
    assert COZY_V3_MOVEMENT_EXPENSE_SCALE == 0.6
    assert COZY_V3_EXHAUSTION_RECOVERY_ENERGY == 0.0045
    pacing = care_pacing(CARE_PROFILE_COZY_V3)
    assert pacing["movement_expense_scale"] == 0.6
    assert pacing["exhaustion_recovery_energy"] == 0.0045
    assert pacing["exhaustion_exit_energy"] == EXHAUSTION_EXIT_ENERGY


def test_historical_profiles_keep_their_own_constants():
    for profile in (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2):
        pacing = care_pacing(profile)
        assert pacing["movement_expense_scale"] == 1.0, profile
        assert pacing["exhaustion_recovery_energy"] == EXHAUSTION_RECOVERY_ENERGY, profile
        assert pacing["exhaustion_exit_energy"] == EXHAUSTION_EXIT_ENERGY, profile


def test_cozy_v3_does_not_change_care_economics():
    # Same expense scale as cozy-v2: cozy-v3 differs only in pacing, never in economics.
    assert CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V3] == CARE_EXPENSE_SCALES[CARE_PROFILE_COZY_V2] == 0.25


@pytest.mark.parametrize("profile", [CARE_PROFILE_COZY_V2, CARE_PROFILE_COZY_V3])
def test_cozy_profiles_keep_the_nonlethal_gate_and_rest_reflex(profile):
    assert profile_has_energy_exhaustion(profile)
    assert profile_has_fatigue_rest(profile)
    assert CARE_PACING[profile]["exhaustion_exit_energy"] == EXHAUSTION_EXIT_ENERGY

"""Deterministic circadian day/night cycle for the terrarium habitat.

This module contains pure world-level functions only. The day cycle
describes an external environmental phenomenon (ambient illumination
over simulation time) plus a functional rest label for the organism.

Epistemic invariant (AGENTS.md, organism-first): illumination is NOT a
neural input. The frozen causal brain's input format is unchanged; the
Mochling does not observe the clock. ``is_sleeping`` is a functional
rest-state label (night + in nest + waiting), not a sentience claim.
"""

from __future__ import annotations

import math
from typing import Any, Dict

# One full day (noon-to-noon) lasts 240 simulated seconds by default.
DAY_LENGTH_SECONDS: float = 240.0

# Ambient illumination never drops below this floor (deep dusk, not void).
NIGHT_ILLUMINATION_FLOOR: float = 0.05

# Illumination below this threshold defines "night".
NIGHT_ILLUMINATION_THRESHOLD: float = 0.35

# Consecutive sleeping ticks after which one sleep consolidation fires
# (exactly once per sleep episode, via equality check).
SLEEP_CONSOLIDATION_TICKS: int = 25

# Extra fatigue recovery multiplier applied while sleeping at night,
# on top of the ordinary in-nest WAIT recovery.
SLEEP_RECOVERY_NIGHT_BONUS: float = 3.0

# --- Care pacing profiles (world-owned pacing rules, not genes) -----------
# A care profile names an authored bundle of world/physiology pacing rules for
# the explicit family demo. It is scene bookkeeping: it never enters neural
# inputs, and expressed genotype physiology parameters stay untouched.
CARE_PROFILE_LEGACY: str = "legacy"
CARE_PROFILE_COZY_V1: str = "cozy-v1"
CARE_PROFILE_COZY_V2: str = "cozy-v2"
# cozy-v3 keeps cozy-v2's nonlethal exhaustion gate and its care economics, and
# adds two authored pacing changes measured in the 29 October 2026 activity
# audit (artifacts/activity-audit-20261029): a cheaper stride so a creature that
# cannot yet feed itself is not billed a full movement cost for every misdirected
# approach, and a faster passive recovery so the gated episode is shorter than
# the active window it follows. It is OPT-IN; cozy-v2 stays the default.
CARE_PROFILE_COZY_V3: str = "cozy-v3"
CARE_PROFILES: tuple = (CARE_PROFILE_LEGACY, CARE_PROFILE_COZY_V1,
                        CARE_PROFILE_COZY_V2, CARE_PROFILE_COZY_V3)

# Per-profile multiplier on energy EXPENSES and basal hunger increase only
# (PhysiologyEngine.step expense_scale). Nutrition benefits, fatigue and
# curiosity dynamics stay unscaled. cozy-v2 deliberately keeps cozy-v1's
# economics unchanged so the profile difference is ONLY the exhaustion gate.
CARE_EXPENSE_SCALES: dict = {
    CARE_PROFILE_LEGACY: 1.0,
    CARE_PROFILE_COZY_V1: 0.25,
    CARE_PROFILE_COZY_V2: 0.25,
    CARE_PROFILE_COZY_V3: 0.25,
}

# --- Deterministic fatigue rest reflex (cozy-v1, cozy-v2) ------------------
# A body-gated rest episode: enters at fatigue >= REST_ENTER_FATIGUE, holds at
# least REST_MINIMUM_TICKS cognitive ticks AND until fatigue <=
# REST_EXIT_FATIGUE, then normal validation resumes. The reflex is explicit
# world/physiology code; it is not a learned behaviour or a sentience claim.
REST_ENTER_FATIGUE: float = 0.90
REST_EXIT_FATIGUE: float = 0.25
REST_MINIMUM_TICKS: int = 25

# --- Nonlethal energy exhaustion + passive recovery (cozy-v2 only) ---------
# Authored world physiology, never a neural input or a learned policy. Mochlings
# do not die: at zero energy the body stops acting and recovers slowly on its
# own, keeping identity, memories, context and lineage. This gate is a body
# CAPACITY limit, not a preference, reward, sleep or penalty.
#
# Timing rule (deterministic, one boundary): the gate is evaluated per actor on
# the PRE-ACTION body at the start of cognition, exactly like the fatigue
# reflex. A body whose physiology brought energy to 0.0 during tick N therefore
# executes its tick N+1 decision as a physiological WAIT. The decision that
# actually spent the last energy still executed normally.
EXHAUSTION_ENTER_ENERGY: float = 0.0
# Release needs both the energy exit threshold and the minimum episode length,
# so the creature cannot chatter between exhausted and active every decision.
EXHAUSTION_EXIT_ENERGY: float = 0.25
EXHAUSTION_MINIMUM_TICKS: int = 25
# Gross authored recovery per exhausted decision, BEFORE the ordinary basal
# metabolism and WAIT costs. Under cozy-v2 a WAIT tick costs 0.00175 energy
# outside the nest (base 0.005 + wait 0.002, scaled by 0.25) and 0.0015 inside it
# (wait cost halves in the nest). The net gain is therefore +0.00125/tick outside
# the nest (0.25 energy needs 200 decisions = 80 simulated seconds) and
# +0.0015/tick inside it (167 decisions = 67 s). Slow enough that hand-feeding
# stays clearly better, finite so nobody is trapped.
EXHAUSTION_RECOVERY_ENERGY: float = 0.0030
# Player-visible early warning threshold, shown before the body shuts down.
EXHAUSTION_WARNING_ENERGY: float = 0.15
# A hand-feed restores energy in one visible jump, far above the passive
# recovery curve. Reaching this level releases the body immediately, without
# waiting out the minimum episode length: the player's rescue must actually feel
# like a rescue. Below it (a small morsel, or natural recovery) the ordinary
# hysteresis floor still applies.
EXHAUSTION_RESCUE_ENERGY: float = 0.40


# --- Per-profile authored pacing bundle (cozy-v3, 29 October 2026) ---------
# A care profile already names an authored bundle of pacing rules, but until now
# the bundle was one number (expense_scale) plus module-wide constants. cozy-v3
# needs two more knobs per profile, so they are named here instead of being
# silently global:
#   movement_expense_scale   multiplier on the movement part of an energy expense
#                            only (basal and wait costs keep expense_scale)
#   exhaustion_recovery_energy  gross passive recovery per exhausted decision
#   exhaustion_exit_energy   energy at which the body gate releases
# Every older profile reproduces the historical constants exactly.
COZY_V3_MOVEMENT_EXPENSE_SCALE: float = 0.6
COZY_V3_EXHAUSTION_RECOVERY_ENERGY: float = 0.0045

CARE_PACING: dict = {
    CARE_PROFILE_LEGACY: {
        "movement_expense_scale": 1.0,
        "exhaustion_recovery_energy": EXHAUSTION_RECOVERY_ENERGY,
        "exhaustion_exit_energy": EXHAUSTION_EXIT_ENERGY,
    },
    CARE_PROFILE_COZY_V1: {
        "movement_expense_scale": 1.0,
        "exhaustion_recovery_energy": EXHAUSTION_RECOVERY_ENERGY,
        "exhaustion_exit_energy": EXHAUSTION_EXIT_ENERGY,
    },
    CARE_PROFILE_COZY_V2: {
        "movement_expense_scale": 1.0,
        "exhaustion_recovery_energy": EXHAUSTION_RECOVERY_ENERGY,
        "exhaustion_exit_energy": EXHAUSTION_EXIT_ENERGY,
    },
    CARE_PROFILE_COZY_V3: {
        "movement_expense_scale": COZY_V3_MOVEMENT_EXPENSE_SCALE,
        "exhaustion_recovery_energy": COZY_V3_EXHAUSTION_RECOVERY_ENERGY,
        "exhaustion_exit_energy": EXHAUSTION_EXIT_ENERGY,
    },
}


def care_pacing(care_profile: str) -> Dict[str, float]:
    """Authored pacing bundle for one care profile (see CARE_PACING)."""
    if care_profile not in CARE_PACING:
        raise ValueError(
            f"Unknown care profile {care_profile!r}; known profiles: {CARE_PROFILES}")
    return CARE_PACING[care_profile]


def profile_has_fatigue_rest(care_profile: str) -> bool:
    """True when the named profile enables the body fatigue-rest reflex."""
    return care_profile in (CARE_PROFILE_COZY_V1, CARE_PROFILE_COZY_V2, CARE_PROFILE_COZY_V3)


def profile_has_energy_exhaustion(care_profile: str) -> bool:
    """True when the named profile enables nonlethal energy exhaustion."""
    return care_profile in (CARE_PROFILE_COZY_V2, CARE_PROFILE_COZY_V3)


def day_phase(sim_time: float, day_length: float = DAY_LENGTH_SECONDS) -> float:
    """Return normalized day phase in [0.0, 1.0). Phase 0.0 corresponds to noon.

    Deterministic and seed-independent: depends only on simulated time.
    """
    if not math.isfinite(sim_time):
        raise ValueError(f"sim_time must be finite, got {sim_time!r}")
    if not math.isfinite(day_length) or day_length <= 0.0:
        raise ValueError(f"day_length must be a positive finite number, got {day_length!r}")
    phase = math.fmod(sim_time / day_length, 1.0)
    if phase < 0.0:
        phase += 1.0
    return phase


def illumination(sim_time: float, day_length: float = DAY_LENGTH_SECONDS) -> float:
    """Return ambient illumination in [NIGHT_ILLUMINATION_FLOOR, 1.0].

    Cosine curve: 1.0 at noon (phase 0), minimum at midnight (phase 0.5),
    clamped to the night floor. Purely a world/visual phenomenon.
    """
    phase = day_phase(sim_time, day_length)
    value = 0.5 * (1.0 + math.cos(2.0 * math.pi * phase))
    return max(NIGHT_ILLUMINATION_FLOOR, value)


def is_night(sim_time: float, day_length: float = DAY_LENGTH_SECONDS) -> bool:
    """Return True when ambient illumination is below the night threshold."""
    return illumination(sim_time, day_length) < NIGHT_ILLUMINATION_THRESHOLD


def day_cycle_dict(
    sim_time: float,
    day_length: float = DAY_LENGTH_SECONDS,
    sleep_ticks: int = 0,
    is_sleeping: bool = False,
    sleep_episodes: int = 0,
    consolidations: int = 0,
) -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of observable day-cycle state."""
    return {
        "sim_time": round(sim_time, 2),
        "day_length": day_length,
        "phase": round(day_phase(sim_time, day_length), 4),
        "illumination": round(illumination(sim_time, day_length), 4),
        "is_night": is_night(sim_time, day_length),
        "sleep_ticks": int(sleep_ticks),
        "is_sleeping": bool(is_sleeping),
        "sleep_episodes": int(sleep_episodes),
        "consolidations": int(consolidations),
    }

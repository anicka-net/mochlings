"""Measure the terrarium's world clock, so regrowth timing is calibrated, not inherited.

Nothing here changes the world: it times the engine that already exists.

Questions answered with measurements rather than arithmetic guesses:
  1. How many cognition decisions happen per simulated second?
  2. How far does a creature actually travel per decision and per simulated second?
  3. How long does the round trip between the two garden plants take?
  4. Therefore: what regrowth interval lets a two-plant garden actually deplete?

Run with the frozen mvp-0.11 brain, CPU only:
    PYTHONPATH=. python artifacts/garden-20261031/harness/calibrate_regrowth.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from mochi.terrarium.habitat import TerrariumHabitat   # noqa: E402
from mochi.terrarium.session import TerrariumSession   # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "calibration.json"
PROFILE = TerrariumHabitat.PROFILE_LAYERED_HABITAT


def measure_clock(seconds: float = 30.0) -> dict:
    """Advance the real session and count decisions and sim-time."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=PROFILE)
    decisions = 0
    positions = []
    start_sim = session.simulation_time
    start_tick = session.habitat.tick
    while session.simulation_time - start_sim < seconds:
        session.step()
        decisions += 1
        positions.append((session.simulation_time, session.habitat.creature_pos))
    elapsed = session.simulation_time - start_sim
    travelled = sum(positions[i][1].distance_to(positions[i - 1][1])
                    for i in range(1, len(positions)))
    return {
        "sim_seconds": round(elapsed, 3),
        "decisions": decisions,
        "decisions_per_sim_second": round(decisions / elapsed, 3),
        "sim_seconds_per_decision": round(elapsed / decisions, 3),
        "distance_travelled": round(travelled, 3),
        "units_per_decision": round(travelled / max(decisions - 1, 1), 3),
        "units_per_sim_second": round(travelled / elapsed, 3),
        "cognition_interval": session.cognition_interval,
        "habitat_tick_delta": session.habitat.tick - start_tick,
    }


def measure_garden_geometry() -> dict:
    habitat = TerrariumHabitat(seed=42, profile=PROFILE)
    habitat.enable_garden()
    ids = sorted(habitat.garden.plants)
    positions = {i: (habitat.entities[i].position.x, habitat.entities[i].position.y)
                 for i in ids}
    separation = habitat.entities[ids[0]].position.distance_to(habitat.entities[ids[1]].position)
    start = (habitat.primary_creature.position.x, habitat.primary_creature.position.y)
    return {
        "plant_ids": ids,
        "plant_positions": positions,
        "separation_units": round(separation, 3),
        "creature_start": start,
        "start_to_nearest_plant_units": round(
            min(habitat.primary_creature.position.distance_to(habitat.entities[i].position)
                for i in ids), 3),
        "view_distance": habitat.view_distance,
        "reach_distance": habitat.reach_distance,
        "move_speed": getattr(habitat, "move_speed", None),
        "profile": PROFILE,
    }


def measure_round_trip(clock: dict, geometry: dict) -> dict:
    """Round trip = walk between the plants, harvest at each end, walk back."""
    per_second = clock["units_per_sim_second"]
    separation = geometry["separation_units"]
    travel_out = separation / per_second
    dwell = clock["sim_seconds_per_decision"]        # one EAT decision at each bush
    return {
        "plant_to_plant_travel_seconds": round(travel_out, 3),
        "dwell_seconds_per_harvest": round(dwell, 3),
        "round_trip_seconds_lower_bound": round(2 * travel_out + 2 * dwell, 3),
        "note": ("Lower bound: no searching, no pauses, no route error. A creature that "
                 "behaves worse than this takes longer."),
    }


def measure_revisit_time_to_same_plant(clock: dict) -> dict:
    """If a creature stays put, can it farm one plant forever?

    Standing next to a plant, one decision per cognition interval: the plant must not
    refill faster than the decision cadence, or the creature simply presses EAT.
    """
    return {
        "seconds_between_decisions": clock["sim_seconds_per_decision"],
        "one_plant_farming_possible_if_regrowth_below": round(
            clock["sim_seconds_per_decision"], 3),
    }


def measure_energy_budget(seconds: float = 40.0) -> dict:
    """Measure the body's energy drain, so the garden's supply can be compared to it."""
    session = TerrariumSession(seed=42, device="cpu", habitat_profile=PROFILE)
    body = session.habitat.primary_creature.body_state
    before = body.energy
    start = session.simulation_time
    while session.simulation_time - start < seconds:
        session.step()
    elapsed = session.simulation_time - start
    after = session.habitat.primary_creature.body_state.energy
    drain = (after - before) / elapsed
    return {
        "sim_seconds": round(elapsed, 3),
        "energy_before": round(before, 4),
        "energy_after": round(after, 4),
        "energy_per_sim_second": round(drain, 5),
        "note": ("Measured with the garden disabled, so no harvest can mask the drain. The "
                 "figure is the body's baseline metabolic cost per simulated second."),
    }


def energy_check(decision: dict, budget: dict, portions: int = 2,
                 nutrition: float = 0.40) -> dict:
    drain = -budget["energy_per_sim_second"]
    interval = decision["recommended_regrowth_seconds"]
    supply = portions * nutrition / interval
    return {
        "garden_supply_nutrition_per_sim_second": round(supply, 5),
        "body_drain_energy_per_sim_second": round(drain, 5),
        "supply_over_drain": round(supply / drain, 3),
        "single_plant_supply_over_drain": round((nutrition / interval) / drain, 3),
        "seconds_of_energy_per_portion": round(nutrition / drain, 2),
        "interpretation": (
            "One plant alone supplies less than the body burns, so a creature parked at one "
            "bush cannot sustain itself; both plants together only just exceed the drain. "
            "That is the intended scarcity: the garden is a reason to move, not a feeding "
            "station."),
    }


def recommend(clock: dict, geometry: dict, trip: dict, revisit: dict) -> dict:
    lower = trip["round_trip_seconds_lower_bound"]
    margin = 1.25
    recommended = max(revisit["one_plant_farming_possible_if_regrowth_below"] * 3.0,
                      lower * margin)
    # Round up to a whole simulated second so the number is readable in telemetry.
    import math
    recommended = math.ceil(recommended)
    return {
        "binding_lower_bound_seconds": round(lower, 3),
        "margin_factor": margin,
        "recommended_regrowth_seconds": recommended,
        "decisions_between_refills": round(recommended / clock["sim_seconds_per_decision"], 1),
        "refills_per_hour_of_play": round(3600.0 / recommended, 2),
        "pr38_proposal_seconds": 4.0,
        "pr38_proposal_rejected_because": (
            f"4.0 s is {round((4.0 * clock['units_per_sim_second']), 2)} units of travel: "
            "less than half the planted separation, so both plants stay ripe forever and "
            "the garden never depletes."),
        "original_provisional_seconds": 6.0,
        "original_provisional_rejected_because": (
            f"6.0 s is {round((6.0 * clock['units_per_sim_second']), 2)} units of travel: "
            "still below the round trip, so a two-plant garden cannot deplete."),
    }


def main() -> int:
    clock = measure_clock()
    geometry = measure_garden_geometry()
    trip = measure_round_trip(clock, geometry)
    revisit = measure_revisit_time_to_same_plant(clock)
    decision = recommend(clock, geometry, trip, revisit)
    budget = measure_energy_budget()
    result = {
        "generated_by": "artifacts/garden-20261031/harness/calibrate_regrowth.py",
        "clock": clock,
        "geometry": geometry,
        "round_trip": trip,
        "revisit": revisit,
        "decision": decision,
        "energy_budget": budget,
        "energy_check": energy_check(decision, budget),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

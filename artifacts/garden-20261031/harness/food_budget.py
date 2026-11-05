"""Food budget for a family, not a single creature: what the garden can supply, and what
is actually eaten.

The regrowth calibration answers "how long is one round trip?" and compares the garden's
theoretical supply with **one** creature's drain. A family has two or three independent
organisms in the same world, competing for the same two plants. This harness measures
both sides of that:

  * **Theoretical supply** — arithmetic straight from the constants in code (plant
    capacity, regrowth interval, nutrition per portion, the ordinary herb's replenishment
    delay). A ceiling, not a prediction.
  * **Observed behaviour** — deterministic runs of the real population runtime with the
    frozen `mvp-0.11` brain, on CPU, recording per-actor energy, nutrition actually
    delivered, harvest targets, rejected EATs, travel and time spent within reach of a
    plant.

Nothing here changes a constant. If the observed intake is far below the ceiling, the
reason is behaviour (search, routing, masks), not food availability; if the family
exceeds the ceiling, that is competition for a finite resource.

Usage (CPU only, frozen checkpoint):
    PYTHONPATH=. python artifacts/garden-20261031/harness/food_budget.py --seconds 240
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from mochi.core.geometry import Vec2D                          # noqa: E402
from mochi.terrarium.garden import BERRY_BUSH                     # noqa: E402
from mochi.terrarium.habitat import TerrariumHabitat             # noqa: E402
from mochi.terrarium.population_session import PopulationSession  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "food-budget.json"
PROFILE = TerrariumHabitat.PROFILE_LAYERED_HABITAT

# The ordinary herb is the only food left when the garden replaces the two berries.
HERB_NUTRITION = 0.35
# EAT queues replenishment with delay 4.0 s at the origin or 10.0 s elsewhere; the EAT
# path passes `regrow_at_origin=False` for ordinary food, so the respawn is elsewhere.
HERB_REPLENISH_SECONDS = 10.0


def supply_constants() -> dict:
    """The ceiling, computed from constants rather than from any run."""
    habitat = TerrariumHabitat(seed=42, profile=PROFILE)
    legacy_food = {
        eid: {"nutrition": habitat.entities[eid].affordances.nutrition,
              "regrows": bool(habitat.entities[eid].regrows)}
        for eid in ("red_berry", "red_berry_2", "green_herb")
    }
    garden = habitat.enable_garden(observation_mode="g1_visible")
    plant_ids = sorted(garden.plants)
    per_plant_supply = BERRY_BUSH.nutrition_per_portion / BERRY_BUSH.regrowth_seconds
    garden_supply = len(plant_ids) * per_plant_supply
    herb_supply = HERB_NUTRITION / HERB_REPLENISH_SECONDS
    legacy_supply = sum(v["nutrition"] / HERB_REPLENISH_SECONDS for v in legacy_food.values())
    return {
        "plant_ids": plant_ids,
        "plant_capacity": BERRY_BUSH.capacity,
        "nutrition_per_portion": BERRY_BUSH.nutrition_per_portion,
        "regrowth_seconds": BERRY_BUSH.regrowth_seconds,
        "supply_per_plant_nutrition_per_sim_second": round(per_plant_supply, 6),
        "garden_supply_nutrition_per_sim_second": round(garden_supply, 6),
        "ordinary_herb": {"nutrition": HERB_NUTRITION,
                          "replenish_seconds": HERB_REPLENISH_SECONDS,
                          "supply_nutrition_per_sim_second": round(herb_supply, 6)},
        "legacy_food": legacy_food,
        "legacy_supply_if_every_spawn_reached": round(legacy_supply, 6),
        "garden_world_supply_if_every_spawn_reached": round(garden_supply + herb_supply, 6),
        "note": ("Ceilings assume every portion is harvested the instant it becomes "
                 "available and every respawn found. They are upper bounds, not rates a "
                 "creature can achieve."),
    }


def _contact_threshold(habitat) -> float:
    return float(getattr(habitat, "reach_distance", 1.0))


def run_case(creatures: int, seconds: float, garden_mode: str, seed: int = 42,
             park: bool = False) -> dict:
    """Drive the real population runtime and aggregate per-actor behaviour.

    `park` is an authored opportunity, not a natural encounter: each actor is placed beside
    a different plant at the start, so the measurement answers "given the plant is already
    within reach, what happens next?" rather than "can the creature find it?". Every actor's
    neural choice is still its own; nothing is scripted.
    """
    session = PopulationSession(seed=seed, count=creatures, habitat_profile=PROFILE,
                               garden_mode=garden_mode)
    runtime = session.runtime
    habitat = session.habitat
    plant_ids = sorted(habitat.garden.plants) if habitat.garden else []
    reach = _contact_threshold(habitat)
    if park and plant_ids:
        for index, actor in enumerate(runtime.actors):
            target = habitat.entities[plant_ids[index % len(plant_ids)]]
            actor.state.position = Vec2D(target.position.x, target.position.y)
            actor.state.motor_target_id = None
            actor.state.current_waypoints = []

    per_actor = {actor.id: {
        "energy_start": actor.state.body_state.energy,
        "position_start": (actor.state.position.x, actor.state.position.y),
        "distance_travelled": 0.0,
        "min_distance_to_a_plant": float("inf"),
        "min_distance_to_any_food": float("inf"),
        "first_plant_contact_sim_second": None,
        "first_plant_visible_sim_second": None,
        "energy_active_window_start": actor.state.body_state.energy,
        "energy_active_window_end": actor.state.body_state.energy,
        "active_window_seconds": 0.0,
        "energy_end": actor.state.body_state.energy,
        "hunger_start": actor.state.body_state.hunger,
        "nutrition_garden": 0.0,
        "nutrition_other": 0.0,
        "harvests_garden": 0,
        "harvests_other": 0,
        "eat_rejected": 0,
        "steps": 0,
        "steps_within_reach_of_a_plant": 0,
        "steps_within_reach_of_any_food": 0,
        "steps_wait": 0,
        "harvests_by_target": {},
        "verbs": {},
    } for actor in runtime.actors}
    start = session.simulation_time
    steps = 0
    while session.simulation_time - start < seconds:
        session.step(force_step=True)
        steps += 1
        audits = getattr(runtime, "last_step_audits", {}) or {}
        for actor in runtime.actors:
            row = per_actor[actor.id]
            row["steps"] += 1
            audit = audits.get(actor.id)
            if audit is not None:
                executed = audit["executed_action"]
                verb = executed.get("verb")
                target = executed.get("target_id")
                row["verbs"][verb] = row["verbs"].get(verb, 0) + 1
                nutrition = float(audit["outcome"].get("nutrition_gained", 0.0))
                if verb == "eat" and nutrition > 0.0 and executed.get("status") == "success":
                    if target in plant_ids:
                        row["nutrition_garden"] += nutrition
                        row["harvests_garden"] += 1
                    else:
                        row["nutrition_other"] += nutrition
                        row["harvests_other"] += 1
                    row["harvests_by_target"][target] = \
                        row["harvests_by_target"].get(target, 0) + 1
                elif verb == "eat" and executed.get("status") != "success":
                    row["eat_rejected"] += 1
            position = actor.state.position
            previous = row.get("_last_position")
            if previous is not None:
                row["distance_travelled"] += position.distance_to(previous)
            row["_last_position"] = position
            if audit is not None and audit["executed_action"].get("verb") == "wait":
                row["steps_wait"] += 1
            if plant_ids:
                nearest_plant = min(position.distance_to(habitat.entities[p].position)
                                    for p in plant_ids)
                row["min_distance_to_a_plant"] = min(row["min_distance_to_a_plant"],
                                                     nearest_plant)
                if nearest_plant <= reach:
                    row["steps_within_reach_of_a_plant"] += 1
                    if row["first_plant_contact_sim_second"] is None:
                        row["first_plant_contact_sim_second"] = round(
                            session.simulation_time - start, 2)
                if nearest_plant <= float(getattr(habitat, "view_distance", 15.0)) \
                        and row["first_plant_visible_sim_second"] is None:
                    row["first_plant_visible_sim_second"] = round(
                        session.simulation_time - start, 2)
            energy_now = actor.state.body_state.energy
            if energy_now > 0.1:
                row["active_window_seconds"] += 1
                row["energy_active_window_end"] = energy_now
            if plant_ids and min(position.distance_to(habitat.entities[p].position)
                                 for p in plant_ids) <= reach:
                row["steps_within_reach_of_a_plant"] += 0
            food_ids = [eid for eid, ent in habitat.entities.items()
                        if ent.affordances.is_edible]
            if food_ids and min(position.distance_to(habitat.entities[e].position)
                                for e in food_ids) <= reach:
                row["steps_within_reach_of_any_food"] += 1
            row["energy_end"] = actor.state.body_state.energy
            row["hunger_end"] = actor.state.body_state.hunger
    elapsed = session.simulation_time - start

    actors = []
    for actor_id, row in per_actor.items():
        drain = (row["energy_end"] - row["energy_start"]) / elapsed
        intake = (row["nutrition_garden"] + row["nutrition_other"]) / elapsed
        actors.append({
            "actor_id": actor_id,
            "elapsed_sim_seconds": round(elapsed, 2),
            "energy_start": round(row["energy_start"], 4),
            "energy_end": round(row["energy_end"], 4),
            "energy_change_per_sim_second": round(drain, 6),
            "hunger_start": round(row["hunger_start"], 4),
            "hunger_end": round(row.get("hunger_end", float("nan")), 4),
            "nutrition_garden_total": round(row["nutrition_garden"], 3),
            "nutrition_other_total": round(row["nutrition_other"], 3),
            "intake_per_sim_second": round(intake, 6),
            "harvests_garden": row["harvests_garden"],
            "harvests_other": row["harvests_other"],
            "eat_rejected": row["eat_rejected"],
            "share_of_steps_within_reach_of_a_plant": round(
                row["steps_within_reach_of_a_plant"] / max(row["steps"], 1), 3),
            "share_of_steps_within_reach_of_any_food": round(
                row["steps_within_reach_of_any_food"] / max(row["steps"], 1), 3),
            "harvests_by_target": row["harvests_by_target"],
            "distance_travelled": round(row["distance_travelled"], 3),
            "share_of_steps_waiting": round(row["steps_wait"] / max(row["steps"], 1), 3),
            "min_distance_to_a_plant": (
                round(row["min_distance_to_a_plant"], 3)
                if row["min_distance_to_a_plant"] != float("inf") else None),
            "first_plant_contact_sim_second": row["first_plant_contact_sim_second"],
            "first_plant_visible_sim_second": row["first_plant_visible_sim_second"],
            "energy_change_in_active_window_per_sim_second": (
                round((row["energy_active_window_end"] - row["energy_active_window_start"])
                      / row["active_window_seconds"], 6)
                if row["active_window_seconds"] else None),
            "verbs": row["verbs"],
        })

    total_garden = sum(a["nutrition_garden_total"] for a in actors)
    total_other = sum(a["nutrition_other_total"] for a in actors)
    harvests_by_plant = {}
    for actor in actors:
        for target, count in actor["harvests_by_target"].items():
            harvests_by_plant.setdefault(target, []).append((actor["actor_id"], count))
    monopoly = {
        "harvests_by_plant": harvests_by_plant,
        "max_share_of_one_plant": round(max(
            (count / sum(c for _, c in pairs))
            for pairs in harvests_by_plant.values() if sum(c for _, c in pairs) > 0
        ), 3) if harvests_by_plant else None,
    }
    return {
        "creatures": creatures,
        "garden_mode": garden_mode,
        "seed": seed,
        "parked_at_plants": park,
        "care_profile": runtime.family.care_profile,
        "sim_seconds_per_step": round(session.runtime.interval, 4),
        "steps": steps,
        "elapsed_sim_seconds": round(elapsed, 2),
        "actors": actors,
        "totals": {
            "nutrition_garden": round(total_garden, 3),
            "nutrition_other": round(total_other, 3),
            "garden_harvests": sum(a["harvests_garden"] for a in actors),
            "other_harvests": sum(a["harvests_other"] for a in actors),
            "total_intake_nutrition": round(total_garden + total_other, 3),
            "total_intake_per_sim_second": round(
                (total_garden + total_other) / elapsed, 6),
        },
        "monopoly": monopoly,
    }


def compare(supply: dict, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        ceiling = (supply["garden_supply_nutrition_per_sim_second"]
                   if case["garden_mode"] != "off"
                   else supply["legacy_supply_if_every_spawn_reached"])
        rows.append({
            "creatures": case["creatures"],
            "garden_mode": case["garden_mode"],
            "ceiling_nutrition_per_sim_second": round(ceiling, 6),
            "observed_total_intake_per_sim_second": case["totals"]["total_intake_per_sim_second"],
            "observed_over_ceiling": round(
                case["totals"]["total_intake_per_sim_second"] / ceiling, 4) if ceiling else None,
            "max_single_actor_intake_per_sim_second": round(
                max(a["intake_per_sim_second"] for a in case["actors"]), 6),
            "drain_per_actor_per_sim_second": [
                a["energy_change_per_sim_second"] for a in case["actors"]],
        })
    return {
        "rows": rows,
        "interpretation": (
            "`observed_over_ceiling` is how much of the theoretical supply the family "
            "actually captured. A value well below 1 means behaviour, not scarcity, is "
            "the binding constraint; values near 1 mean the plants are being emptied as "
            "fast as they refill."),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=240.0)
    parser.add_argument("--reach-seconds", type=float, default=600.0,
                        help="longer run used only to test whether a creature ever reaches a plant")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    supply = supply_constants()
    cases = []
    for creatures in (1, 2, 3):
        cases.append(run_case(creatures, args.seconds, "g1", seed=args.seed))
    for creatures in (1, 2):
        cases.append(run_case(creatures, args.seconds, "off", seed=args.seed))
    # Authored opportunity: the plant is already in reach, so the question is what the
    # creature does next rather than whether it can navigate there.
    for creatures in (1, 2):
        cases.append(run_case(creatures, args.seconds, "g1", seed=args.seed, park=True))
    # Reachability: a longer window, to distinguish "never found it" from "found it late".
    for creatures in (1, 2):
        cases.append(run_case(creatures, args.reach_seconds, "g1", seed=args.seed))

    result = {
        "generated_by": "artifacts/garden-20261031/harness/food_budget.py",
        "supply": supply,
        "cases": cases,
        "comparison": compare(supply, cases),
        "caveats": [
            "One seed per cell. These are descriptive measurements of the frozen model's "
            "behaviour, not a viability claim and not a learning claim.",
            "The ceiling assumes perfect harvest timing and that every respawn is found; "
            "no creature can approach it.",
            "Physiological sustainability is not learned foraging: a family can be fed and "
            "still fail to learn anything about the plants.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"supply": supply,
                      "comparison": result["comparison"]["rows"]}, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

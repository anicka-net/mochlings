"""Feeding-funnel analysis for the hungry-Mochling study (pure functions).

Every function here is a pure transformation of recorded decision rows. Nothing
in this module imports the simulator, touches a session, or decides what the
organism does. Privileged simulator truth (edibility, radii, nutrition) enters
only through the pre-recorded world snapshot in each row, and only inside the
functions named `*_truth*` / `food_truth` so the separation stays auditable.

Definitions are frozen in `docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md` §2.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

WARMUP_DECISIONS = 3
REVERSAL_THRESHOLD = 0.05
CONTACT_DISTANCE = 0.25
MASK_REACH = 1.0
PHYSICAL_REACH = 1.4


# --------------------------------------------------------------------------
# world truth (analysis only)
# --------------------------------------------------------------------------

def food_truth(world_entities: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Return the edible subset of a recorded world snapshot.

    This is the single place privileged edibility truth is read. It never feeds
    a metric that claims to describe what the controller could perceive.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for eid, entity in world_entities.items():
        affordances = entity.get("affordances") or {}
        if affordances.get("is_edible"):
            out[eid] = {
                "id": eid,
                "position": entity.get("position") or {},
                "radius": float(entity.get("radius") or 0.0),
                "nutrition": float(affordances.get("nutrition") or 0.0),
            }
    return out


def _distance(a: Dict[str, float], b: Dict[str, float]) -> Optional[float]:
    if not a or not b:
        return None
    try:
        dx = float(a["x"]) - float(b["x"])
        dy = float(a["y"]) - float(b["y"])
    except (KeyError, TypeError, ValueError):
        return None
    return (dx * dx + dy * dy) ** 0.5


def edible_distances(row: Dict[str, Any]) -> List[float]:
    """Distances from the acting creature to every edible entity, sorted."""
    return sorted(d for d in (x.get("distance") for x in row.get("edible", []))
                  if d is not None)


# --------------------------------------------------------------------------
# per-decision classification
# --------------------------------------------------------------------------

def _argmax(probs: Dict[str, float], allowed: Iterable[str]) -> Optional[str]:
    best, best_p = None, None
    for verb in allowed:
        p = probs.get(verb)
        if p is None:
            continue
        if best_p is None or p > best_p:
            best, best_p = verb, p
    return best


def policy_flags(row: Dict[str, Any]) -> Dict[str, Any]:
    """Read the neural preference independently of the action-validity mask.

    `greedy_verb` is what the selector would have chosen among mask-valid verbs
    (the actual selection rule when exploration does not fire).
    `prefers_eat_unmasked` answers a different question: would `eat` have won if
    the mask had allowed it? That distinguishes "the mask blocked a wanted meal"
    from "the policy did not want to eat there anyway".
    """
    raw = row.get("raw_verb_probs") or {}
    mask = row.get("mask") or {}
    valid = [verb for verb, ok in mask.items() if ok]
    greedy = _argmax(raw, valid)
    valid_without_eat = [verb for verb in valid if verb != "eat"]
    competitor = _argmax(raw, valid_without_eat)
    eat_p = raw.get("eat")
    comp_p = raw.get(competitor) if competitor else None
    prefers_eat = bool(
        eat_p is not None and not mask.get("eat", False)
        and (comp_p is None or eat_p > comp_p))
    return {
        "greedy_verb": greedy,
        "prefers_eat_unmasked": prefers_eat,
        "eat_prob": eat_p,
        "eat_mask_valid": bool(mask.get("eat", False)),
    }


def classify_decision(row: Dict[str, Any], *, warmed_up: bool = True) -> Dict[str, Any]:
    """Stage flags and (if applicable) the missed-meal bucket for one decision."""
    d_food = row.get("d_food")
    has_food = d_food is not None
    in_mask = has_food and d_food <= MASK_REACH
    in_physical = has_food and d_food <= PHYSICAL_REACH
    mask_gap = has_food and MASK_REACH < d_food <= PHYSICAL_REACH
    gate = row.get("gate")
    meal = (row.get("ev") == "eat" and row.get("st") == "success"
            and float(row.get("nutrition") or 0.0) > 0.0)
    selected_food = bool(row.get("pt_edible"))

    flags = policy_flags(row) if warmed_up else {}

    bucket = None
    if in_physical and not meal:
        if gate:
            bucket = "body_gate"
        elif mask_gap and not flags.get("eat_mask_valid", False):
            bucket = "mask_gap"
        elif not selected_food:
            bucket = "not_selected_food"
        elif row.get("pv") != "eat":
            bucket = "selected_food_other_verb"
        elif row.get("st") != "success":
            bucket = "eat_proposed_rejected"
        else:
            bucket = "unattributed"

    return {
        "d_food": d_food,
        "warmed_up": bool(warmed_up),
        "food_in_world": has_food,
        "food_perceived": bool(row.get("perceived_edible")),
        "food_selected": selected_food and warmed_up,
        "in_mask_reach": in_mask,
        "in_physical_reach": in_physical,
        "mask_gap": mask_gap,
        "meal": meal,
        "gate": gate,
        "missed_bucket": bucket,
        **({} if not warmed_up else flags),
    }


# --------------------------------------------------------------------------
# approach trips
# --------------------------------------------------------------------------

def extract_trips(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split one actor's decisions into maximal approach runs on one edible entity.

    A trip is a maximal run of consecutive decisions in which the same actor
    proposes `approach` on the same edible target. Its outcome taxonomy is
    pre-registered (§2): `meal`, `entity_gone`, `body_gate`,
    `abandoned_after_contact`, `abandoned_before_contact`, `run_end`.
    """
    trips: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for index, row in enumerate(records):
        same = (current is not None
                and row.get("pv") == "approach"
                and row.get("pt_edible")
                and row.get("pt") == current["target"])
        if same:
            current["rows"].append(row)
            continue
        if current is not None:
            trips.append(_close_trip(current, records, index))
            current = None
        if row.get("pv") == "approach" and row.get("pt_edible"):
            current = {"target": row.get("pt"), "start_index": index, "rows": [row]}
    if current is not None:
        trips.append(_close_trip(current, records, None))
    return trips


FORAGING_VERBS = ("approach", "retreat")


def extract_foraging_episodes(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Amendment A1: a foraging episode keeps tracking through retreat decisions.

    The pre-registered `extract_trips` splits on any verb change, and because the
    frozen selector alternates `approach` and `retreat` on the same target, that
    definition yields a median trip length of 1 and cannot see the sawtooth it was
    meant to measure. This episode definition holds one edible target across both
    locomotion verbs, so distance-to-target progress and reversals become visible.
    It is analysis-only: no new simulation, no seed change.
    """
    episodes: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for index, row in enumerate(records):
        same = (current is not None
                and row.get("pv") in FORAGING_VERBS
                and row.get("pt_edible")
                and row.get("pt") == current["target"])
        if same:
            current["rows"].append(row)
            current["end_index"] = index
            continue
        if current is not None:
            episodes.append(_close_episode(current, records, index))
            current = None
        if row.get("pv") in FORAGING_VERBS and row.get("pt_edible"):
            current = {"target": row.get("pt"), "rows": [row], "start_index": index,
                       "end_index": index}
    if current is not None:
        episodes.append(_close_episode(current, records, None))
    return episodes


def _close_episode(episode: Dict[str, Any], records: Sequence[Dict[str, Any]],
                   next_index: Optional[int]) -> Dict[str, Any]:
    closing = records[next_index] if next_index is not None else None
    distances = _progress_distances(episode["rows"], episode.get("target"), closing)
    start = distances[0] if distances else None
    minimum = min(distances) if distances else None
    reversals = 0
    running_min = start
    for distance in distances:
        if running_min is not None and distance > running_min + REVERSAL_THRESHOLD:
            reversals += 1
        if running_min is None or distance < running_min:
            running_min = distance
    reached_eat_range = minimum is not None and minimum <= MASK_REACH
    last_row = episode["rows"][-1]

    # Episodes are an exploratory grouping (amendment A1); they still report the
    # registered §2 outcome next to their own bucket, so the two can be compared.
    mealed = gated = gone = ended = switched = False
    if closing is None:
        ended = True
        gone = not any(e.get("id") == episode["target"]
                       for e in (last_row.get("world_edible") or []))
    else:
        gated = bool(closing.get("gate"))
        mealed = (closing.get("ev") == "eat" and closing.get("et") == episode["target"]
                  and closing.get("st") == "success")
        gone = not any(e.get("id") == episode["target"]
                       for e in (closing.get("world_edible") or []))
        switched = (closing.get("pv") != "approach"
                    or closing.get("pt") != episode["target"])
    progress = (start - minimum) if (start is not None and minimum is not None) else None
    reason = _registered_end_reason(progress, reached_eat_range, switched, gone, gated,
                                    ended, mealed)

    if closing is None:
        exploratory = "run_end"
    elif gated:
        exploratory = "body_gate"
    elif mealed:
        exploratory = "meal"
    elif gone:
        exploratory = "entity_gone"
    elif reached_eat_range:
        exploratory = "abandoned_inside_eat_range"
    else:
        exploratory = "abandoned_outside_eat_range"

    return {
        "target": episode["target"],
        "start_index": episode["start_index"],
        "length": len(episode["rows"]),
        "start_distance": start,
        "min_distance": minimum,
        "progress": (start - minimum) if (start is not None and minimum is not None) else None,
        "reversals": reversals,
        "reached_eat_range": reached_eat_range,
        "end_reason": reason,
        "end_reason_exploratory": exploratory,
        "end_distance": distances[-1] if distances else None,
        "end_tick": last_row.get("t"),
    }


def path_efficiency(records: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Net displacement divided by total walked path length (audit Finding 2's metric)."""
    points = [(float(row.get("x") or 0.0), float(row.get("y") or 0.0)) for row in records]
    if len(points) < 2:
        return None
    walked = sum(((points[i][0] - points[i - 1][0]) ** 2
                  + (points[i][1] - points[i - 1][1]) ** 2) ** 0.5
                 for i in range(1, len(points)))
    if walked <= 1e-9:
        return None
    net = ((points[-1][0] - points[0][0]) ** 2
           + (points[-1][1] - points[0][1]) ** 2) ** 0.5
    return net / walked


def target_distance(row: Dict[str, Any], target: Optional[str]) -> Optional[float]:
    """Distance to `target` as this row recorded it, or None if it is not there.

    `pt_dist` only exists for the entity the proposal named, so the closing boundary of
    a trip (whose proposal has already moved on) has to be read from the world's edible
    list. Returning None means the entity was not present in that boundary; callers
    decide what that means rather than silently treating it as zero progress.
    """
    if not target:
        return None
    if row.get("pt") == target and row.get("pt_dist") is not None:
        return float(row["pt_dist"])
    for entity in (row.get("world_edible") or []):
        if entity.get("id") == target and entity.get("distance") is not None:
            return float(entity["distance"])
    if row.get("contact_id") == target and row.get("contact_dist") is not None:
        return float(row["contact_dist"])
    return None


def _progress_distances(rows: Sequence[Dict[str, Any]], target: Optional[str],
                        closing: Optional[Dict[str, Any]]) -> List[float]:
    """Distances that define a trip's progress, INCLUDING the closing boundary.

    The last `approach` of a trip moves the actor, and that movement only appears in
    the next decision's observation. Measuring progress from the trip's own rows alone
    therefore understates progress by exactly the final step: an approach that arrives
    at 0.30 m and then retreats is scored as an abandonment before contact.
    """
    distances = []
    for row in rows:
        distance = target_distance(row, target)
        if distance is not None:
            distances.append(distance)
    if closing is not None:
        distance = target_distance(closing, target)
        if distance is not None:
            distances.append(distance)
    return distances


def _registered_end_reason(trip_progress: Optional[float], reached_contact: bool,
                           switched: bool, gone: bool, gated: bool, ended: bool,
                           mealed: bool) -> str:
    """Protocol §2's `end_reason` taxonomy, in its own precedence order.

    The exploratory abandonment buckets are reported alongside this, never instead of
    it: the pre-registered outcome stays the frozen definition.
    """
    if mealed:
        return "meal"
    if gated:
        return "body_gate"
    if gone:
        return "entity_gone"
    if ended:
        return "run_end"
    if switched:
        return "target_switch"
    # The trip definition is a maximal run of `approach` on the same target, so a trip
    # that is still approaching can only end by the run ending; anything else is a
    # switch. `stalled` is therefore the residual label: no switch, no meal, no gate,
    # no disappearance and no progress.
    progressed = trip_progress is not None and trip_progress > REVERSAL_THRESHOLD
    return "stalled" if not progressed else "stalled"


def _close_trip(trip: Dict[str, Any], records: Sequence[Dict[str, Any]],
                next_index: Optional[int]) -> Dict[str, Any]:
    closing = records[next_index] if next_index is not None else None
    distances = _progress_distances(trip["rows"], trip["target"], closing)
    start = distances[0] if distances else None
    minimum = min(distances) if distances else None
    end_distance = distances[-1] if distances else None
    reversals = 0
    running_min = start
    for distance in distances:
        if running_min is not None and distance > running_min + REVERSAL_THRESHOLD:
            reversals += 1
        if running_min is None or distance < running_min:
            running_min = distance
    reached_contact = minimum is not None and minimum <= CONTACT_DISTANCE
    last_row = trip["rows"][-1]
    progress = (start - minimum) if (start is not None and minimum is not None) else None

    # Protocol §2 outcomes, decided on the closing boundary (which may be the run end).
    mealed = gated = gone = ended = switched = False
    if closing is None:
        ended = True
        gone = not any(e.get("id") == trip["target"] for e in (last_row.get("world_edible") or []))
    else:
        gated = bool(closing.get("gate"))
        mealed = (closing.get("ev") == "eat" and closing.get("et") == trip["target"]
                  and closing.get("st") == "success")
        gone = not any(e.get("id") == trip["target"]
                       for e in (closing.get("world_edible") or []))
        # Any change of the proposed (verb, target) is a switch away from the pursuit;
        # staying on the same approach is what keeps the trip alive.
        switched = (closing.get("pv") != "approach"
                    or closing.get("pt") != trip["target"])
    reason = _registered_end_reason(progress, reached_contact, switched, gone, gated,
                                    ended, mealed)

    # Exploratory buckets (amendment disclosure, reported alongside the registered one).
    if closing is None:
        exploratory = "run_end"
    elif gated:
        exploratory = "body_gate"
    elif mealed:
        exploratory = "meal"
    elif gone:
        exploratory = "entity_gone"
    elif reached_contact:
        exploratory = "abandoned_after_contact"
    else:
        exploratory = "abandoned_before_contact"

    return {
        "target": trip["target"],
        "start_index": trip["start_index"],
        "length": len(trip["rows"]),
        "start_distance": start,
        "min_distance": minimum,
        "progress": (start - minimum) if (start is not None and minimum is not None) else None,
        "reversals": reversals,
        "reached_contact": reached_contact,
        "end_reason": reason,
        "end_reason_exploratory": exploratory,
        "end_distance": end_distance,
        "end_tick": last_row.get("t"),
    }


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator <= 0 else numerator / denominator


def summarize_seed(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Per-seed funnel, per-actor breakdown, trips, meals, exhaustion episodes."""
    actors_out: Dict[str, Dict[str, Any]] = {}
    for actor_id, records in payload["streams"].items():
        # Protocol X1 excludes the first three decisions of each actor AFTER BIRTH OR
        # RESET. Preparation decisions recorded from the child's birth are part of the
        # actor's stream, so dropping the first three *collected* rows would have removed
        # warm-up that belongs to the founders (who were already past it) and, for the
        # child, three decisions that are not warm-up either. The full stream is used to
        # apply X1 and to answer "first decision" questions.
        preparation = (payload.get("preparation_streams") or {}).get(actor_id) or []
        full_stream = list(preparation) + list(records)
        full_classified = [classify_decision(row, warmed_up=(i >= WARMUP_DECISIONS))
                           for i, row in enumerate(full_stream)]
        # X1 removes a decision from the selection-based rates, but the row stays in the
        # stream: "first decision" and memory questions need it.
        classified = full_classified[len(preparation):]
        analysed = [c for c in classified if c["warmed_up"]]
        gate_free = [c for c in analysed if not c["gate"]]

        meals = [row for row in records
                 if row.get("ev") == "eat" and row.get("st") == "success"
                 and float(row.get("nutrition") or 0.0) > 0.0]
        buckets: Dict[str, int] = {}
        for c in analysed:
            if c["missed_bucket"]:
                buckets[c["missed_bucket"]] = buckets.get(c["missed_bucket"], 0) + 1

        trips = extract_trips(records)
        episodes = extract_foraging_episodes(records)
        reasons: Dict[str, int] = {}
        exploratory_reasons: Dict[str, int] = {}
        for trip in trips:
            reasons[trip["end_reason"]] = reasons.get(trip["end_reason"], 0) + 1
            bucket = trip["end_reason_exploratory"]
            exploratory_reasons[bucket] = exploratory_reasons.get(bucket, 0) + 1

        analysed_rows = [row for i, row in enumerate(records)
                         if (i + len(preparation)) >= WARMUP_DECISIONS]
        opportunities = []
        opportunities_scope = []
        scope_flags = []
        for row in analysed_rows:
            if row.get("gate"):
                continue
            opportunities_scope.append(row)
            scope_flags.append(policy_flags(row))
            d_food = row.get("d_food")
            if d_food is not None and float(d_food) <= MASK_REACH \
                    and (row.get("mask") or {}).get("eat"):
                opportunities.append(row)
        eat_probs = [float((row.get("raw_verb_probs") or {}).get("eat") or 0.0)
                     for row in analysed_rows]
        pos_rows = [row for row in analysed_rows if row.get("mem_eat_pos", 0) > 0]
        no_pos_rows = [row for row in analysed_rows if row.get("mem_eat_pos", 0) == 0]
        positive_eat_probs = [float((row.get("raw_verb_probs") or {}).get("eat") or 0.0)
                              for row in pos_rows]
        no_positive_eat_probs = [float((row.get("raw_verb_probs") or {}).get("eat") or 0.0)
                                 for row in no_pos_rows]
        meals_rows = [row for row in records
                      if row.get("ev") == "eat" and row.get("st") == "success"
                      and float(row.get("nutrition") or 0.0) > 0.0]
        # Finding 1 of the second review round: the collected window starts AFTER the
        # child's birth, so the first recorded `eat` proposal is not necessarily the
        # child's first. Preparation rows are now retained and searched first.
        first_eat_proposal = next(
            (row for row in full_stream if row.get("pv") == "eat"), None)
        first_decision = full_stream[0] if full_stream else None

        nutrition = sum(float(row.get("nutrition") or 0.0) for row in records)
        expense = sum(abs(float((row.get("deltas") or {}).get("delta_energy_expense") or 0.0))
                      for row in records)
        energies = [float(row.get("energy") or 0.0) for row in records]

        actors_out[actor_id] = {
            "decisions": len(records),
            "analysed_decisions": len(analysed),
            "gate_decisions": sum(1 for c in analysed if c["gate"]),
            "food_in_world": sum(1 for c in analysed if c["food_in_world"]),
            "food_perceived": sum(1 for c in analysed if c["food_perceived"]),
            "food_selected": sum(1 for c in gate_free if c["food_selected"]),
            "in_mask_reach": sum(1 for c in analysed if c["in_mask_reach"]),
            "in_physical_reach": sum(1 for c in analysed if c["in_physical_reach"]),
            "mask_gap": sum(1 for c in analysed if c["mask_gap"]),
            "mask_gap_preferred_eat": sum(
                1 for c in gate_free if c["mask_gap"] and c.get("prefers_eat_unmasked")),
            "meals": len(meals),
            "nutrition_total": round(nutrition, 6),
            "expense_total": round(expense, 6),
            "net_balance": round(nutrition - expense, 6),
            "energy_min": round(min(energies), 6) if energies else None,
            "energy_final": round(energies[-1], 6) if energies else None,
            "hunger_final": round(float(records[-1].get("hunger") or 0.0), 6) if records else None,
            "missed_buckets": buckets,
            "trips": len(trips),
            "trip_end_reasons": reasons,
            "trip_end_reasons_exploratory": exploratory_reasons,
            "trips_reached_contact": sum(1 for t in trips if t["reached_contact"]),
            "trip_progress_median": _median([t["progress"] for t in trips
                                             if t["progress"] is not None]),
            "trip_reversals_total": sum(t["reversals"] for t in trips),
            "foraging_episodes": len(episodes),
            "foraging_episode_reasons": _count(episodes, "end_reason"),
            "foraging_episodes_reaching_eat_range": sum(
                1 for e in episodes if e["reached_eat_range"]),
            "foraging_episode_reversals_total": sum(e["reversals"] for e in episodes),
            "foraging_episode_length_median": _median([e["length"] for e in episodes]),
            "foraging_progress_median": _median([e["progress"] for e in episodes
                                                 if e["progress"] is not None]),
            "path_efficiency": path_efficiency(records),
            "eat_opportunities": len(opportunities),
            "meals_in_opportunity": sum(
                1 for row in opportunities
                if row.get("ev") == "eat" and row.get("st") == "success"
                and float(row.get("nutrition") or 0.0) > 0.0),
            "conversion_rate": _rate(
                sum(1 for row in opportunities
                    if row.get("ev") == "eat" and row.get("st") == "success"
                    and float(row.get("nutrition") or 0.0) > 0.0),
                len(opportunities)),
            "opportunities_at_contact": sum(
                1 for row in opportunities if row.get("contact_is_food")),
            "eat_prob_mean_in_opportunity": (
                sum(float((row.get("raw_verb_probs") or {}).get("eat") or 0.0)
                    for row in opportunities) / len(opportunities)
                if opportunities else None),
            "opportunities_with_positive_memory": sum(
                1 for row in opportunities if row.get("mem_eat_pos", 0) > 0),
            "mask_gap_decisions": sum(
                1 for row in opportunities_scope if row.get("d_food") is not None
                and 1.0 < float(row["d_food"]) <= 1.4),
            "mask_gap_would_prefer_eat": sum(
                1 for row, flag in zip(opportunities_scope, scope_flags)
                if row.get("d_food") is not None and 1.0 < float(row["d_food"]) <= 1.4
                and flag.get("prefers_eat_unmasked")),
            "eat_prob_median": _median(eat_probs),
            "eat_prob_max": max(eat_probs) if eat_probs else None,
            "eat_prob_median_with_positive_memory": _median(positive_eat_probs),
            "eat_prob_median_without_positive_memory": _median(no_positive_eat_probs),
            "eat_prob_max_without_positive_memory": (max(no_positive_eat_probs)
                                                     if no_positive_eat_probs else None),
            "mem_pos_decisions": len(pos_rows),
            "mem_no_pos_decisions": len(no_pos_rows),
            "meals_after_positive_memory": sum(1 for row in pos_rows
                                               if row.get("ev") == "eat"
                                               and row.get("st") == "success"
                                               and float(row.get("nutrition") or 0.0) > 0.0),
            "first_meal_tick": meals_rows[0].get("t") if meals_rows else None,
            "first_eat_proposal": ({
                "tick": first_eat_proposal.get("t"),
                "target": first_eat_proposal.get("pt"),
                "status": first_eat_proposal.get("st"),
                "target_is_food": bool(first_eat_proposal.get("pt_edible")),
                "exploration": bool(first_eat_proposal.get("explore")),
                "mem_eat_pos": first_eat_proposal.get("mem_eat_pos", 0),
                "mem_eat_fail": first_eat_proposal.get("mem_eat_fail", 0),
            } if first_eat_proposal else None),
            "first_positive_memory_tick": (pos_rows[0].get("t") if pos_rows else None),
            "first_decision": ({
                "tick": first_decision.get("t"),
                "verb": first_decision.get("pv"),
                "target": first_decision.get("pt"),
                "status": first_decision.get("st"),
                "target_is_food": bool(first_decision.get("pt_edible")),
                "mem_count": first_decision.get("mem_count"),
            } if first_decision else None),
            "preparation_decisions": len(preparation),
            "exhaustion_ticks": sum(1 for c in analysed if c["gate"] == "exhaustion"),
            "fatigue_rest_ticks": sum(1 for c in analysed if c["gate"] == "fatigue_rest"),
        }

    return {
        "seed": payload["seed"],
        "checkpoint": payload.get("checkpoint"),
        "care_profile": payload.get("care_profile"),
        "birth_tick": payload.get("birth_tick"),
        "actors": actors_out,
        "exhaustion_episodes": payload.get("exhaustion_episodes") or [],
        "commands": payload.get("commands") or [],
    }


def aggregate(seed_summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Seed-level aggregate. Seeds are the unit; actors are never replicates."""
    def per_seed(field: str) -> List[float]:
        return [sum(actor[field] for actor in summary["actors"].values())
                for summary in seed_summaries]

    meals = per_seed("meals")
    nutrition = per_seed("nutrition_total")
    expense = per_seed("expense_total")
    net = [n - e for n, e in zip(nutrition, expense)]

    buckets: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    exploratory_reasons: Dict[str, int] = {}
    for summary in seed_summaries:
        for actor in summary["actors"].values():
            for key, value in actor["missed_buckets"].items():
                buckets[key] = buckets.get(key, 0) + value
            for key, value in actor["trip_end_reasons"].items():
                reasons[key] = reasons.get(key, 0) + value
            for key, value in (actor.get("trip_end_reasons_exploratory") or {}).items():
                exploratory_reasons[key] = exploratory_reasons.get(key, 0) + value

    return {
        "seeds": [summary["seed"] for summary in seed_summaries],
        "meals_per_seed": meals,
        "meals_median": _median(meals),
        "nutrition_per_seed": nutrition,
        "expense_per_seed": expense,
        "net_balance_per_seed": net,
        "net_balance_median": _median(net),
        "net_balance_positive_seeds": sum(1 for value in net if value > 0),
        "missed_buckets_total": buckets,
        "trip_end_reasons_total": reasons,
        "trip_end_reasons_exploratory_total": exploratory_reasons,
        "per_seed_missed_buckets": {
            summary["seed"]: _seed_buckets(summary) for summary in seed_summaries},
    }


def _count(items: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        value = item.get(key)
        if value:
            out[value] = out.get(value, 0) + 1
    return out


def _seed_buckets(summary: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for actor in summary["actors"].values():
        for key, value in actor["missed_buckets"].items():
            out[key] = out.get(key, 0) + value
    return out


def exhaustion_episodes(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Contiguous runs of gate-active decisions, tagged by gate kind."""
    episodes: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for row in records:
        gate = row.get("gate")
        if current is not None and gate == current["gate"]:
            current["ticks"] += 1
            current["end_tick"] = row.get("t")
            current["energy_end"] = row.get("energy")
            continue
        if current is not None:
            episodes.append(current)
            current = None
        if gate:
            current = {"gate": gate, "start_tick": row.get("t"), "end_tick": row.get("t"),
                       "ticks": 1, "energy_start": row.get("energy"),
                       "energy_end": row.get("energy")}
    if current is not None:
        episodes.append(current)
    return episodes

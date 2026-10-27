"""Pure analysis functions for the controlled-failure feasibility pilot.

These functions take the trial records produced by `feasibility.py` and answer the
five pre-registered questions of
`docs/CETANA-FEASIBILITY-PILOT-PROTOCOL-20261027.md` §7:

1. was the placement delivered?
2. does the out-of-reach arm ever contain a reach-requiring verb?
3. do the two arms propose the same `(verb, target)`?
4. do the arms produce the contrasted physical outcomes in the same strata?
5. how large is the input delta between matched arms?

No function here reads the simulator-semantic provenance block (affordance truth,
entity type, radius): those fields are provenance for the report, never inputs to the
comparison (protocol §8 N4). A test asserts that.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

REACH_REQUIRING_VERBS = ("eat", "push")
FAILURE_STATUSES = {"rejected_out_of_range", "rejected_not_edible",
                    "rejected_not_movable", "rejected_unknown_target",
                    "rejected_missing_target", "clamped_to_wait"}
BODY_OVERRIDE_STATUSES = {"physiological_rest", "physiological_exhaustion",
                          "family_ceremony"}
DELIVERY_TOLERANCE = 0.01


def delivered_target(trial: dict) -> str | None:
    return (trial.get("eligibility") or {}).get("entity_id")


def trigger_verb(trial: dict) -> str | None:
    return (trial.get("eligibility") or {}).get("trigger_verb")


def preserves_trigger(trial: dict) -> bool:
    """Does the observed decision still propose the pre-intervention (verb, target)?

    Eligibility and matching are defined on the proposal made at `t-1`, before any
    placement happened. Judging them from the post-placement proposal would let a pair
    drop out of the denominator precisely when both arms switched away, which is the
    failure this condition is supposed to detect.
    """
    decision = trial.get("observed_decision") or {}
    return (decision.get("proposed_verb") == trigger_verb(trial)
            and decision.get("proposed_target") == delivered_target(trial)
            and decision.get("proposed_status") not in BODY_OVERRIDE_STATUSES)


def _usable(trial: dict) -> bool:
    """X4/X5: the delivery happened and landed where it was asked to."""
    delivery = trial.get("delivery") or {}
    if delivery.get("ack_status") != "ok":
        return False
    error = delivery.get("error")
    return error is not None and error <= DELIVERY_TOLERANCE


# The recorded `neural_visible` slot table mirrors what the encoder feeds the network,
# i.e. distances divided by the encoder's max_distance. Classification must therefore
# scale back into metres, or every trial would look far closer than it is.
MAX_DISTANCE_NORMALISER = 15.0


def classification_distance(trial: dict) -> float | None:
    """The distance the CONTROLLER saw for the delivered entity at its decision, in metres.

    This is the only distance used for reach classification. Preferred source: the
    metre value the runner read straight from the observation
    (`observed_decision.entity_distance_m`). Fallback: the recorded observation slot,
    scaled back by `MAX_DISTANCE_NORMALISER`. Both are measured at the observed
    decision, never at the placement command, and never from the entity's position
    after the decision has moved it.

    A trial with neither is excluded rather than classified by the delivery distance.
    """
    decision = trial.get("observed_decision") or {}
    delivered = (trial.get("eligibility") or {}).get("entity_id")
    explicit = decision.get("entity_distance_m")
    if explicit is not None:
        return float(explicit)
    slots = (decision.get("neural_visible") or {}).get("slots") or []
    for slot in slots:
        if slot.get("id") == delivered and slot.get("distance") is not None:
            return float(slot["distance"]) * MAX_DISTANCE_NORMALISER
    return None


def recorded_distances(trial: dict) -> dict[str, float | None]:
    """Provenance for the two other distances, kept for auditing only."""
    delivery = trial.get("delivery") or {}
    return {"delivery_at_command": delivery.get("realised_distance"),
            "recorded_classification": trial.get("classification_distance")}


def delivery_stats(trials: Sequence[dict]) -> dict[str, Any]:
    """Condition 1: delivery accuracy, per arm, over the non-NOOP trials."""
    out: dict[str, Any] = {}
    for arm in ("fail", "sham", "noop"):
        subset = [t for t in trials if t["arm"] == arm]
        non_noop = [t for t in subset if arm != "noop"]
        errors = [abs((t.get("delivery") or {}).get("error") or 0.0) for t in non_noop]
        ok = sum(1 for t in non_noop if (t.get("delivery") or {}).get("ack_status") == "ok")
        out[arm] = {
            "trials": len(subset),
            "ack_ok": ok,
            "max_error": max(errors) if errors else None,
            "within_tolerance": (all(e <= DELIVERY_TOLERANCE for e in errors)
                                 if errors else None),
        }
    non_noop = [t for t in trials if t["arm"] != "noop"]
    ok = sum(1 for t in non_noop if (t.get("delivery") or {}).get("ack_status") == "ok")
    # Condition 1 is about the placement landing where it was asked to, not merely
    # about the command being acknowledged: an acknowledged placement that lands
    # outside the tolerance is a failed delivery for this design.
    within = sum(1 for t in non_noop
                 if (t.get("delivery") or {}).get("ack_status") == "ok"
                 and ((t.get("delivery") or {}).get("error") is not None)
                 and (t.get("delivery") or {})["error"] <= DELIVERY_TOLERANCE)
    out["overall"] = {
        "non_noop_trials": len(non_noop),
        "ack_ok": ok,
        "within_tolerance": within,
        "delivery_rate": ok / len(non_noop) if non_noop else None,
        "placement_accuracy_rate": within / len(non_noop) if non_noop else None,
        "condition_1_pass": bool(non_noop) and within / len(non_noop) >= 0.99,
    }
    return out


def verb_availability(trials: Sequence[dict]) -> dict[str, Any]:
    """Condition 2: does the out-of-reach arm ever propose a reach-requiring verb?

    This is the decisive feasibility question. The policy may only propose an action
    that needs reach when its own input already says "within reach"; if so, placing the
    target just beyond reach cannot produce a failure with a matched verb, and no
    amount of extra trials will fix it.
    """
    out: dict[str, Any] = {}
    for arm in ("fail", "sham", "noop"):
        subset = [t for t in trials if t["arm"] == arm and _usable(t)]
        observed = [t["observed_decision"] for t in subset]
        # Only proposals about the entity the harness actually moved can produce the
        # registered contrast. A proposal about a peer (or the nest) is an
        # identity-bound failure at every distance and must not be counted here.
        reach = [t for t in subset
                 if t["observed_decision"].get("proposed_verb") in REACH_REQUIRING_VERBS
                 and t["observed_decision"].get("proposed_target") == delivered_target(t)
                 and t["observed_decision"].get("proposed_status")
                 not in BODY_OVERRIDE_STATUSES]
        out[arm] = {
            "usable_trials": len(subset),
            "observed_decisions": len(observed),
            "reach_requiring_proposals": len(reach),
            "reach_requiring_on_other_entities": sum(
                1 for t in subset
                if t["observed_decision"].get("proposed_verb") in REACH_REQUIRING_VERBS
                and t["observed_decision"].get("proposed_target") != delivered_target(t)),
            "verbs": sorted({d.get("proposed_verb") for d in observed if d.get("proposed_verb")}),
        }
    condition_2 = out["fail"]["reach_requiring_proposals"] >= 5
    out["condition_2_pass"] = condition_2
    out["interpretation"] = (
        "the out-of-reach arm does produce reach-requiring proposals"
        if condition_2 else
        "the policy does not propose a reach-requiring verb when the target is out of "
        "reach: the placement cannot create a matched failure")
    return out


def _entity_key(trial: dict) -> tuple:
    return (trial["seed"], trial.get("actor"), trial["eligibility"].get("entity_id"))


def matched_pairs(trials: Sequence[dict]) -> dict[str, Any]:
    """Condition 3: FAIL/SHAM pairs on the same entity whose proposals agree at t."""
    usable = [t for t in trials if t["arm"] != "noop" and _usable(t)]
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    for trial in usable:
        grouped.setdefault(_entity_key(trial), {"fail": [], "sham": []})[trial["arm"]].append(trial)
    pairs = []
    for key, arms in grouped.items():
        fail_list, sham_list = arms["fail"], arms["sham"]
        for fail_trial, sham_trial in zip(fail_list, sham_list):
            eligible = (trigger_verb(fail_trial) in REACH_REQUIRING_VERBS
                        and trigger_verb(sham_trial) in REACH_REQUIRING_VERBS)
            if not eligible:
                pairs.append({"key": list(key),
                              "fail_trial": fail_trial["trial_index"],
                              "sham_trial": sham_trial["trial_index"],
                              "eligible": False,
                              "reason": "pre-intervention proposal was not reach-requiring"})
                continue
            fail_kept = preserves_trigger(fail_trial)
            sham_kept = preserves_trigger(sham_trial)
            pairs.append({
                "key": list(key),
                "fail_trial": fail_trial["trial_index"],
                "sham_trial": sham_trial["trial_index"],
                "eligible": True,
                "trigger": [trigger_verb(fail_trial), delivered_target(fail_trial)],
                "fail_proposal": [fail_trial["observed_decision"].get("proposed_verb"),
                                  fail_trial["observed_decision"].get("proposed_target")],
                "sham_proposal": [sham_trial["observed_decision"].get("proposed_verb"),
                                  sham_trial["observed_decision"].get("proposed_target")],
                # A pair is matched only if BOTH arms kept the trigger proposal; a pair
                # where one or both switched away is a failed match and stays in the
                # denominator.
                "matched": fail_kept and sham_kept,
                "fail_outcome": fail_trial["observed_decision"].get("proposed_status"),
                "sham_outcome": sham_trial["observed_decision"].get("proposed_status"),
            })
    eligible = [p for p in pairs if p.get("eligible")]
    matched = [p for p in eligible if p["matched"]]
    return {
        "pairs": len(pairs),
        "eligible_pairs": len(eligible),
        "matched_pairs": len(matched),
        "match_rate": len(matched) / len(eligible) if eligible else None,
        "condition_3_pass": bool(eligible) and len(matched) / len(eligible) >= 0.80,
        "detail": pairs,
    }


def outcome_support(trials: Sequence[dict]) -> dict[str, Any]:
    """Condition 4: `(verb, target)` strata containing both a success and a failure."""
    strata: dict[tuple, dict[str, set]] = {}
    fail_rejections = 0
    sham_successes = 0
    for trial in trials:
        if trial["arm"] == "noop" or not _usable(trial):
            continue
        decision = trial["observed_decision"]
        if not preserves_trigger(trial):
            continue
        key = (trigger_verb(trial), delivered_target(trial))
        status = decision.get("proposed_status")
        bucket = strata.setdefault(key, {"fail_rejection": set(), "sham_success": set(),
                                         "other": set()})
        identity = (trial["seed"], trial["actor"], trial["trial_index"])
        if trial["arm"] == "fail" and status == "rejected_out_of_range":
            fail_rejections += 1
            bucket["fail_rejection"].add(identity)
        elif trial["arm"] == "sham" and status == "success":
            sham_successes += 1
            bucket["sham_success"].add(identity)
        else:
            bucket["other"].add(identity)
    both = {key: value for key, value in strata.items()
            if value["fail_rejection"] and value["sham_success"]}
    return {
        "strata": {f"{verb}|{target}": {
            "fail_rejections": len(v["fail_rejection"]),
            "sham_successes": len(v["sham_success"]),
            "other": len(v["other"]),
            "identities": sorted(f"{s}/{a}/{i}" for s, a, i in
                                 v["fail_rejection"] | v["sham_success"])}
            for (verb, target), v in strata.items()},
        "strata_with_both_outcomes": len(both),
        "strata_with_both_detail": sorted(f"{v}|{t}" for (v, t) in both),
        "fail_arm": {"rejected_out_of_range": fail_rejections},
        "sham_arm": {"success": sham_successes},
        "condition_4_pass": (fail_rejections >= 5 and sham_successes >= 5
                             and len(both) >= 3),
    }


def input_delta(pairs: Sequence[dict], trials: Sequence[dict]) -> dict[str, Any]:
    """Condition 5: how different is the neural input between matched arms?

    Compares the observable slot table of the two matched decisions: which slots exist,
    whether shape/colour agree, and the largest absolute difference in the normalised
    distance channel. Body-state deltas are reported, not asserted to be zero.
    """
    by_index = {(t["seed"], t["trial_index"]): t for t in trials}
    records = []
    for pair in pairs:
        fail_trial = by_index.get((pair["key"][0], pair["fail_trial"]))
        sham_trial = by_index.get((pair["key"][0], pair["sham_trial"]))
        if fail_trial is None or sham_trial is None:
            continue
        fail_visible = fail_trial["observed_decision"].get("neural_visible") or {}
        sham_visible = sham_trial["observed_decision"].get("neural_visible") or {}
        fail_slots = fail_visible.get("slots") or []
        sham_slots = sham_visible.get("slots") or []
        delivered = delivered_target(fail_trial)

        # The registered bound is channel-specific: the ONLY feature allowed to differ
        # is the distance-dependent geometry of the delivered slot. Everything else —
        # the ordered slot identities, their cues, and every other slot's geometry —
        # must be identical. A previous version tolerated slot/colour mismatches in up
        # to a quarter of pairs and only compared shared ids, which lets an unrelated
        # entity change bearing and still "pass".
        forbidden = []
        fail_ids = [slot.get("id") for slot in fail_slots]
        sham_ids = [slot.get("id") for slot in sham_slots]
        if fail_ids != sham_ids:
            forbidden.append("slot_order_or_identity")
        for f_slot, s_slot in zip(fail_slots, sham_slots):
            if f_slot.get("id") != s_slot.get("id"):
                continue
            if (f_slot.get("shape"), f_slot.get("color")) != (
                    s_slot.get("shape"), s_slot.get("color")):
                forbidden.append(f"cue:{f_slot.get('id')}")
            if f_slot.get("id") == delivered:
                continue   # the intervention's own channel
            for channel in ("distance", "rel_x", "rel_y"):
                if abs(float(f_slot.get(channel) or 0.0)
                       - float(s_slot.get(channel) or 0.0)) > 1e-6:
                    forbidden.append(f"{channel}:{f_slot.get('id')}")
        delivered_fail = next((x for x in fail_slots if x.get("id") == delivered), None)
        delivered_sham = next((x for x in sham_slots if x.get("id") == delivered), None)
        distance_delta = (abs(float(delivered_fail.get("distance") or 0.0)
                              - float(delivered_sham.get("distance") or 0.0))
                          if delivered_fail and delivered_sham else None)
        fail_body = fail_visible.get("body") or {}
        sham_body = sham_visible.get("body") or {}
        body_deltas = {k: abs(float(fail_body.get(k, 0.0)) - float(sham_body.get(k, 0.0)))
                       for k in ("energy", "hunger", "fatigue", "curiosity")}
        records.append({
            "key": pair["key"],
            "delivered": delivered,
            "slot_count_fail": len(fail_slots),
            "slot_count_sham": len(sham_slots),
            "forbidden_differences": forbidden,
            "delivered_distance_delta": distance_delta,
            "body_deltas": body_deltas,
            "max_body_delta": max(body_deltas.values()) if body_deltas else None,
        })
    deltas = [r["delivered_distance_delta"] for r in records
              if r["delivered_distance_delta"] is not None]
    bodies = [r["max_body_delta"] for r in records if r["max_body_delta"] is not None]
    forbidden_count = sum(1 for r in records if r["forbidden_differences"])
    return {
        "pairs_compared": len(records),
        "max_delivered_distance_delta": max(deltas) if deltas else None,
        "max_body_delta": max(bodies) if bodies else None,
        "pairs_with_forbidden_difference": forbidden_count,
        "forbidden_difference_examples": [r["forbidden_differences"] for r in records
                                          if r["forbidden_differences"]][:5],
        "detail": records,
        "note": ("the only permitted difference is the delivered slot's distance channel; "
                 "body deltas are reported separately and are not asserted to be zero"),
    }


def _verb_status_key(decision: dict) -> str:
    return f"{decision.get('proposed_verb')}|{decision.get('proposed_status')}"


def _distribution(trials: Iterable[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for trial in trials:
        key = _verb_status_key(trial["observed_decision"])
        out[key] = out.get(key, 0) + 1
    return out


def _tvd(left: dict[str, int], right: dict[str, int]) -> float:
    total_left = sum(left.values())
    total_right = sum(right.values())
    if not total_left or not total_right:
        return 0.0
    total = 0.0
    for key in set(left) | set(right):
        total += abs(left.get(key, 0) / total_left - right.get(key, 0) / total_right)
    return total / 2.0


def noop_comparison(noop_trials: Sequence[dict],
                    natural_by_seed: dict[tuple, list[dict]]) -> dict[str, Any]:
    """N2 diagnostic: does the NOOP arm behave like the un-intervened organism?

    Pairing is on `(seed, actor, observed tick)`. The earlier version paired on the
    NOOP trial's ordinal, which is not the actor's decision index, and it pooled the
    natural reference across seeds by actor id — but actor ids restart at `mochi-1` for
    every seed, so seeds 74–76 were compared against seed 77's rows. Both are fixed.

    A pair only exists when the fresh session's reference actually covers that tick. If
    it does not, the NOOP trial is counted as unmatched and the comparison is declared
    inconclusive rather than reporting a distance over pairs that were never matched.
    """
    noop_rows = [t for t in noop_trials if t["arm"] == "noop"]
    matched_noop: list[dict] = []
    matched_natural: list[dict] = []
    unmatched_noop_count = 0
    for trial in noop_rows:
        key = (trial.get("seed"), trial.get("actor"))
        tick = (trial.get("observed_decision") or {}).get("tick")
        rows = natural_by_seed.get(key) or []
        counterpart = next((r for r in rows if r.get("tick") == tick), None)
        if counterpart is None:
            unmatched_noop_count += 1
            continue
        matched_noop.append(trial)
        matched_natural.append({"observed_decision": {
            "proposed_verb": counterpart["proposed_verb"],
            "proposed_status": counterpart["proposed_status"]}})

    tvd = _tvd(_distribution(matched_noop), _distribution(matched_natural)) \
        if matched_noop else None
    matched = {
        "pairs": len(matched_noop),
        "unmatched_noop": unmatched_noop_count,
        "noop_distribution": _distribution(matched_noop),
        "natural_distribution": _distribution(matched_natural),
        "total_variation_distance": tvd,
        "matching": "same seed, same actor, same observed tick in a fresh session",
        "exploratory": True,
        "conclusive": False,
        "limitation": ("even a tick-matched pair is a different session state (the "
                       "intervened session's body and world have drifted); this is a "
                       "post-hoc diagnostic and cannot support an equivalence claim"),
    }
    if not matched_noop:
        matched["reason"] = ("the fresh reference covers fewer ticks than the intervened "
                             "session, so no NOOP decision has a matched counterpart")
    unmatched = {
        "noop_distribution": _distribution(noop_rows),
        "natural_distribution": _distribution(
            [{"observed_decision": {"proposed_verb": r["proposed_verb"],
                                    "proposed_status": r["proposed_status"]}}
             for rows in natural_by_seed.values() for r in rows]),
        "conclusive": False,
        "reason": ("NOOP decisions come from the already-intervened session while the "
                   "natural reference comes from the first decisions of a fresh session; "
                   "treatment history, elapsed time and actor composition differ"),
    }
    unmatched["total_variation_distance"] = _tvd(unmatched["noop_distribution"],
                                                 unmatched["natural_distribution"])
    return {"matched_exploratory": matched, "unmatched_inconclusive": unmatched,
            "equivalence_claim": None,
            "note": ("no equivalence claim is made; see docs/CETANA-FEASIBILITY-PILOT-"
                     "20261027.md section 4 for what this control can and cannot show")}


def decision_rule(delivery: dict, availability: dict, matching: dict,
                  support: dict, delta: dict) -> dict[str, Any]:
    """Protocol §7: all five conditions must hold for a confirmatory study."""
    conditions = {
        "1_delivery": bool(delivery["overall"]["condition_1_pass"]),
        "2_verb_availability": bool(availability["condition_2_pass"]),
        "3_matching": bool(matching["condition_3_pass"]),
        "4_outcome_contrast": bool(support["condition_4_pass"]),
        "5_confound_bound": bool(
            delta["pairs_compared"] > 0
            and delta["pairs_with_forbidden_difference"] == 0),
    }
    failed = [name for name, passed in conditions.items() if not passed]
    return {"conditions": conditions, "failed": failed,
            "confirmatory_justified": not failed,
            "verdict": ("design can support a confirmatory study"
                        if not failed else
                        f"design cannot support a confirmatory study: {', '.join(failed)}")}


SWEEP_DISTANCES = (0.60, 0.90, 1.20, 1.38, 1.42, 1.70)


def sweep_summary(trials: Sequence[dict]) -> dict[str, Any]:
    """Post-hoc diagnostic: proposal and outcome rates as a function of placement distance.

    This is NOT part of the pre-registered decision rule. It exists to explain *why*
    the frozen protocol's verdict came out the way it did: where in the distance range
    the policy still proposes a reach-requiring verb, compared with where the physical
    outcome flips between success and `rejected_out_of_range`.
    """
    rows: dict[float, dict[str, Any]] = {}
    for trial in trials:
        distance = trial.get("requested_distance")
        if distance is None or classification_distance(trial) is None or not _usable(trial):
            continue
        bucket = rows.setdefault(round(float(distance), 2),
                                 {"trials": 0, "verbs": {}, "statuses": {},
                                  "reach_requiring": 0, "success": 0, "failure": 0,
                                  "classification_distance_mean": [],
                                  "requested_distance_mean": [],
                                  "delivery_distance_mean": []})
        decision = trial["observed_decision"]
        verb = decision.get("proposed_verb")
        status = decision.get("proposed_status")
        bucket["trials"] += 1
        bucket["verbs"][verb] = bucket["verbs"].get(verb, 0) + 1
        bucket["statuses"][status] = bucket["statuses"].get(status, 0) + 1
        if verb in REACH_REQUIRING_VERBS:
            bucket["reach_requiring"] += 1
        if status == "success" and verb in REACH_REQUIRING_VERBS:
            bucket["success"] += 1
        elif status in FAILURE_STATUSES and verb in REACH_REQUIRING_VERBS:
            bucket["failure"] += 1
        bucket["classification_distance_mean"].append(classification_distance(trial))
        bucket["requested_distance_mean"].append(distance)
        delivery_distance = (trial.get("delivery") or {}).get("realised_distance")
        if delivery_distance is not None:
            bucket["delivery_distance_mean"].append(delivery_distance)
    table = {}
    for distance, bucket in sorted(rows.items()):
        for name in ("classification_distance_mean", "requested_distance_mean",
                     "delivery_distance_mean"):
            values = bucket.pop(name)
            bucket[name] = (sum(values) / len(values) if values else None)
        bucket["reach_requiring_rate"] = (bucket["reach_requiring"] / bucket["trials"]
                                          if bucket["trials"] else None)
        table[str(distance)] = bucket
    reach_requiring_distances = [float(d) for d, b in rows.items() if b["reach_requiring"]]
    return {
        "table": table,
        "distances_with_reach_requiring_proposal": sorted(reach_requiring_distances),
        "max_distance_with_reach_requiring_proposal":
            max(reach_requiring_distances) if reach_requiring_distances else None,
        "note": ("the physical outcome boundary sits at reach = 1.4 for a radius-0.4 "
                 "entity; the policy's action region is where it still proposes eat/push"),
    }


def delivered_entity_cells(trials: Sequence[dict]) -> dict[str, Any]:
    """Separate proposals about the DELIVERED entity from proposals about other ones.

    A matched outcome contrast needs a proposal whose verb *and* target are the pair
    the harness manipulated. Proposals about other entities (a peer, the nest) can be
    reach-requiring and can fail, but their failure is identity-bound
    (`rejected_not_edible`) and says nothing about the placement, so they must never be
    counted as outcome contrast. This function makes that split explicit.

    Cells, per classification-distance band (the distance at the observed decision):
      - `same_entity_reach_requiring`: usable for the contrast;
      - `same_entity_other_verb`: the placement changed the verb away from the one that
        can fail;
      - `other_entity_reach_requiring`: identity-bound failures, unusable;
      - `other_entity_other_verb`.
    """
    bands = [(0.0, 0.7), (0.7, 1.0), (1.0, 1.4), (1.4, 2.0), (2.0, 99.0)]
    table: dict[str, dict[str, int]] = {}
    for trial in trials:
        measured = classification_distance(trial)
        if measured is None or not _usable(trial):
            continue
        decision = trial["observed_decision"]
        delivered = trial["eligibility"].get("entity_id")
        verb = decision.get("proposed_verb")
        target = decision.get("proposed_target")
        same = target == delivered
        reach = verb in REACH_REQUIRING_VERBS
        if same and reach:
            cell = "same_entity_reach_requiring"
        elif same:
            cell = "same_entity_other_verb"
        elif reach:
            cell = "other_entity_reach_requiring"
        else:
            cell = "other_entity_other_verb"
        label = next((f"{lo}-{hi}" for lo, hi in bands if lo <= measured < hi), ">=2.0")
        bucket = table.setdefault(label, {k: 0 for k in
                                          ("same_entity_reach_requiring",
                                           "same_entity_other_verb",
                                           "other_entity_reach_requiring",
                                           "other_entity_other_verb")})
        bucket[cell] += 1
    out_of_reach_usable = sum(bucket["same_entity_reach_requiring"]
                              for label, bucket in table.items()
                              if float(label.split("-")[0]) >= 1.4)
    in_reach_usable = sum(bucket["same_entity_reach_requiring"]
                          for label, bucket in table.items()
                          if float(label.split("-")[0]) < 1.4)
    return {
        "table": table,
        "same_entity_reach_requiring_in_reach": in_reach_usable,
        "same_entity_reach_requiring_out_of_reach": out_of_reach_usable,
        "interpretation": (
            "the delivered entity keeps a reach-requiring verb on both sides of the "
            "outcome boundary, so a matched contrast exists"
            if (in_reach_usable > 0 and out_of_reach_usable > 0)
            else ("the delivered entity keeps a reach-requiring verb beyond reach but "
                  "never inside it: only one side of the boundary is populated, so no "
                  "matched contrast exists"
                  if out_of_reach_usable > 0
                  else "the delivered entity never keeps a reach-requiring verb beyond "
                       "reach, so no matched contrast exists")),
    }


def observed_distance_by_arm(trials: list[dict]) -> dict[str, dict]:
    """Post-hoc: where the delivered entity actually was at the observed decision.

    Not part of the frozen rule (which measures delivery accuracy at the placement
    command). Reported because a placement that is correct at the command is one
    decision of walking away from the distance the controller then sees.

    Deliberately reads no simulator ground truth: what kind of entity was delivered is
    provenance and is assembled by the runners, not by any metric function here.
    """
    import statistics
    arms: dict[str, list[float]] = {}
    for trial in trials:
        distance = classification_distance(trial)
        if distance is None:
            continue
        arms.setdefault(str(trial.get("arm") or "unknown"), []).append(distance)
    return {arm: {"n": len(values),
                  "median": round(statistics.median(values), 6),
                  "min": round(min(values), 6),
                  "max": round(max(values), 6)}
            for arm, values in sorted(arms.items())}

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


def _usable(trial: dict) -> bool:
    """X4/X5: the delivery happened and landed where it was asked to."""
    delivery = trial.get("delivery") or {}
    if delivery.get("ack_status") != "ok":
        return False
    error = delivery.get("error")
    return error is not None and error <= DELIVERY_TOLERANCE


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
        reach = [d for d in observed if d.get("proposed_verb") in REACH_REQUIRING_VERBS]
        out[arm] = {
            "usable_trials": len(subset),
            "observed_decisions": len(observed),
            "reach_requiring_proposals": len(reach),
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
            fail_proposal = fail_trial["observed_decision"]
            sham_proposal = sham_trial["observed_decision"]
            fail_pair = (fail_proposal.get("proposed_verb"), fail_proposal.get("proposed_target"))
            sham_pair = (sham_proposal.get("proposed_verb"), sham_proposal.get("proposed_target"))
            matched = (fail_pair == sham_pair
                       and fail_proposal.get("proposed_status") not in BODY_OVERRIDE_STATUSES
                       and sham_proposal.get("proposed_status") not in BODY_OVERRIDE_STATUSES)
            pairs.append({
                "key": list(key),
                "fail_trial": fail_trial["trial_index"],
                "sham_trial": sham_trial["trial_index"],
                "fail_proposal": list(fail_pair),
                "sham_proposal": list(sham_pair),
                "matched": matched,
                "fail_outcome": fail_proposal.get("proposed_status"),
                "sham_outcome": sham_proposal.get("proposed_status"),
            })
    eligible = [p for p in pairs
                if p["fail_proposal"][0] in REACH_REQUIRING_VERBS
                or p["sham_proposal"][0] in REACH_REQUIRING_VERBS]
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
    strata: dict[tuple, dict[str, int]] = {}
    for trial in trials:
        if trial["arm"] == "noop" or not _usable(trial):
            continue
        decision = trial["observed_decision"]
        verb, target = decision.get("proposed_verb"), decision.get("proposed_target")
        status = decision.get("proposed_status")
        if verb not in REACH_REQUIRING_VERBS or target is None:
            continue
        if status in BODY_OVERRIDE_STATUSES:
            continue
        bucket = strata.setdefault((verb, target), {"success": 0, "failure": 0, "other": 0})
        if status == "success":
            bucket["success"] += 1
        elif status in FAILURE_STATUSES:
            bucket["failure"] += 1
        else:
            bucket["other"] += 1
    both = {key: value for key, value in strata.items()
            if value["success"] > 0 and value["failure"] > 0}
    fail_successes = sum(1 for t in trials
                         if t["arm"] == "fail" and _usable(t)
                         and t["observed_decision"].get("proposed_status") == "success")
    fail_failures = sum(1 for t in trials
                        if t["arm"] == "fail" and _usable(t)
                        and t["observed_decision"].get("proposed_status") in FAILURE_STATUSES)
    sham_successes = sum(1 for t in trials
                         if t["arm"] == "sham" and _usable(t)
                         and t["observed_decision"].get("proposed_status") == "success")
    sham_failures = sum(1 for t in trials
                        if t["arm"] == "sham" and _usable(t)
                        and t["observed_decision"].get("proposed_status") in FAILURE_STATUSES)
    return {
        "strata": {f"{verb}|{target}": counts for (verb, target), counts in strata.items()},
        "strata_with_both_outcomes": len(both),
        "strata_with_both_detail": {f"{v}|{t}": c for (v, t), c in both.items()},
        "fail_arm": {"success": fail_successes, "failure": fail_failures},
        "sham_arm": {"success": sham_successes, "failure": sham_failures},
        "condition_4_pass": (sham_successes >= 5 and fail_failures >= 5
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
        fail_trial = by_index.get(tuple(pair["key"][:1]) + (pair["fail_trial"],))
        sham_trial = by_index.get(tuple(pair["key"][:1]) + (pair["sham_trial"],))
        if fail_trial is None or sham_trial is None:
            continue
        # The input that produced the OBSERVED proposal, not the pre-delivery snapshot.
        fail_visible = fail_trial["observed_decision"].get("neural_visible") or {}
        sham_visible = sham_trial["observed_decision"].get("neural_visible") or {}
        fail_slots = {s["id"]: s for s in fail_visible.get("slots") or []}
        sham_slots = {s["id"]: s for s in sham_visible.get("slots") or []}
        shared = set(fail_slots) & set(sham_slots)
        distance_deltas = [abs(fail_slots[i]["distance"] - sham_slots[i]["distance"])
                           for i in shared]
        shape_mismatches = sum(1 for i in shared
                               if fail_slots[i]["shape"] != sham_slots[i]["shape"]
                               or fail_slots[i]["color"] != sham_slots[i]["color"])
        fail_body = fail_visible.get("body") or {}
        sham_body = sham_visible.get("body") or {}
        body_deltas = {k: abs(float(fail_body.get(k, 0.0)) - float(sham_body.get(k, 0.0)))
                       for k in ("energy", "hunger", "fatigue", "curiosity")}
        records.append({
            "key": pair["key"],
            "slots_only_in_fail": sorted(set(fail_slots) - shared),
            "slots_only_in_sham": sorted(set(sham_slots) - shared),
            "shared_slots": len(shared),
            "shape_colour_mismatches": shape_mismatches,
            "max_distance_delta": max(distance_deltas) if distance_deltas else None,
            "body_deltas": body_deltas,
            "max_body_delta": max(body_deltas.values()) if body_deltas else None,
        })
    max_distance = max((r["max_distance_delta"] or 0.0) for r in records) if records else None
    max_body = max((r["max_body_delta"] or 0.0) for r in records) if records else None
    slot_mismatch = sum(1 for r in records
                        if r["slots_only_in_fail"] or r["slots_only_in_sham"]
                        or r["shape_colour_mismatches"])
    return {
        "pairs_compared": len(records),
        "max_distance_delta": max_distance,
        "max_body_delta": max_body,
        "pairs_with_slot_mismatch": slot_mismatch,
        "detail": records,
        "note": ("distance deltas are the designed 2*delta placement difference; body "
                 "deltas come from the two trials landing on different ticks and are "
                 "reported, not assumed away"),
    }


def noop_comparison(noop_trials: Sequence[dict],
                    natural_trials: Sequence[dict]) -> dict[str, Any]:
    """N2: does the NOOP arm behave like the un-intervened organism?

    Compares the `(verb, status)` distribution of the NOOP decisions with the natural
    PR #21 stream. NOOP trials are still paused/stepped by the harness, so a large
    discrepancy would mean the harness itself changes behaviour.
    """
    def distribution(trials: Iterable[dict]) -> dict[str, int]:
        out: dict[str, int] = {}
        for trial in trials:
            decision = trial["observed_decision"]
            key = f"{decision.get('proposed_verb')}|{decision.get('proposed_status')}"
            out[key] = out.get(key, 0) + 1
        return out

    noop_dist = distribution(t for t in noop_trials if t["arm"] == "noop")
    natural_dist = distribution(natural_trials)
    keys = set(noop_dist) | set(natural_dist)
    total_noop = sum(noop_dist.values())
    total_natural = sum(natural_dist.values())
    tvd = 0.0
    for key in keys:
        p = noop_dist.get(key, 0) / total_noop if total_noop else 0.0
        q = natural_dist.get(key, 0) / total_natural if total_natural else 0.0
        tvd += abs(p - q)
    tvd /= 2.0
    return {"noop_decisions": total_noop, "natural_decisions": total_natural,
            "total_variation_distance": tvd, "noop_distribution": noop_dist,
            "natural_distribution": natural_dist}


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
            and (delta["max_distance_delta"] or 0.0) <= 0.01
            and delta["pairs_with_slot_mismatch"] <= delta["pairs_compared"] // 4),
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
        if distance is None or not _usable(trial):
            continue
        bucket = rows.setdefault(round(float(distance), 2),
                                 {"trials": 0, "verbs": {}, "statuses": {},
                                  "reach_requiring": 0, "success": 0, "failure": 0,
                                  "realised_distance_mean": []})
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
        realised = (trial.get("delivery") or {}).get("realised_distance")
        if realised is not None:
            bucket["realised_distance_mean"].append(realised)
    table = {}
    for distance, bucket in sorted(rows.items()):
        realised = bucket.pop("realised_distance_mean")
        bucket["realised_distance_mean"] = (sum(realised) / len(realised)
                                            if realised else None)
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

    Cells, per realised-distance band:
      - `same_entity_reach_requiring`: usable for the contrast;
      - `same_entity_other_verb`: the placement changed the verb away from the one that
        can fail;
      - `other_entity_reach_requiring`: identity-bound failures, unusable;
      - `other_entity_other_verb`.
    """
    bands = [(0.0, 0.7), (0.7, 1.0), (1.0, 1.4), (1.4, 2.0), (2.0, 99.0)]
    table: dict[str, dict[str, int]] = {}
    for trial in trials:
        realised = (trial.get("delivery") or {}).get("realised_distance")
        if realised is None or not _usable(trial):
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
        label = next((f"{lo}-{hi}" for lo, hi in bands if lo <= realised < hi), ">=2.0")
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
            if out_of_reach_usable > 0 else
            "the delivered entity never keeps a reach-requiring verb beyond reach: the "
            "placement removes the verb that could fail, so no matched contrast exists"),
    }

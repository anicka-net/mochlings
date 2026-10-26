"""Analysis for the cetanā study (pre-registered in docs/CETANA-PROTOCOL-20261026.md).

Reads `trajectories/seed-*.json`, computes M1-M5 per actor and per seed, assigns
the pre-registered result categories, and writes `results.json` plus a printed
table. Nothing here is allowed to depend on results after the protocol froze.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import metrics  # noqa: E402

TRAJECTORY_DIR = common.ARTIFACT_DIR / "trajectories"
WARMUP = 3
# Pre-registered seed sets (docs/CETANA-PROTOCOL-20261026.md §3 and amendment A3).
PILOT_SEEDS = (42, 43)
CONFIRMATORY_SEEDS = (50, 52, 53, 54, 55, 56, 57, 58, 59, 60)
SKIPPED_SCENARIOS = (51,)
DRIVES = ("energy", "hunger", "fatigue", "curiosity")


def to_records(stream: list[dict]) -> list[dict]:
    """Adapt the compact stream to the metric functions' record shape."""
    out = []
    for row in stream:
        out.append({
            "tick": row["t"],
            "proposed_verb": row["pv"],
            "proposed_target": row["pt"],
            "executed_verb": row["ev"],
            "executed_target": row["et"],
            "status": row["st"],
            "source": row["src"],
            "energy": row["e"], "hunger": row["h"],
            "fatigue": row["f"], "curiosity": row["c"],
            "entity_count": row["n_entities"],
            "body_gate": row["gate"],
            "explore": row["explore"],
            "exploration_fired": row["explore"],
            "position": {"x": row["x"], "y": row["y"]},
            "pt_cue": row["pt_cue"],
            "entities": ([{"id": row["pt"], "distance": row["pt_dist"]}]
                         if row["pt"] and row["pt_dist"] is not None else []),
        })
    return out


MIN_SUPPORTED_STRATA = 5


def strata_with_both_outcomes(records: list[dict], *, key) -> list[tuple]:
    """Strata that contain at least one failure and at least one neutral outcome."""
    buckets: dict[tuple, set[str]] = {}
    for record in records:
        status = record.get("status")
        if status in metrics.FAILURE_STATUSES:
            kind = "failure"
        elif status in metrics.NEUTRAL_STATUSES:
            kind = "neutral"
        else:
            continue
        if not metrics.is_commitment(record):
            continue
        buckets.setdefault(key(record), set()).add(kind)
    return [k for k, kinds in buckets.items() if kinds == {"failure", "neutral"}]


def cue_outcome_breakdown(records: list[dict]) -> dict[str, dict[str, int]]:
    """Failure and neutral counts per observable cue class, to expose confounds."""
    out: dict[str, dict[str, int]] = {}
    for record in records:
        if not metrics.is_commitment(record):
            continue
        cue = record.get("pt_cue")
        if cue is None:
            continue
        status = record.get("status")
        bucket = out.setdefault(cue, {"failure": 0, "neutral": 0})
        if status in metrics.FAILURE_STATUSES:
            bucket["failure"] += 1
        elif status in metrics.NEUTRAL_STATUSES:
            bucket["neutral"] += 1
    return out


def block_stratified_permutation(bins: list[str], cues: list[str],
                                 blocks: list[int], rng, *, n: int = 2000) -> dict:
    """Cramér's V permutation that shuffles cues only inside their tick block."""
    observed = metrics.cramers_v(list(zip(bins, cues)))["cramers_v"]
    positions_by_block: dict[int, list[int]] = {}
    for index, block in enumerate(blocks):
        positions_by_block.setdefault(block, []).append(index)
    exceed = 0
    for _ in range(n):
        shuffled = cues[:]
        for positions in positions_by_block.values():
            values = [shuffled[i] for i in positions]
            rng.shuffle(values)
            for position, value in zip(positions, values):
                shuffled[position] = value
        if metrics.cramers_v(list(zip(bins, shuffled)))["cramers_v"] >= observed:
            exceed += 1
    return {"p_value": (exceed + 1) / (n + 1), "blocks": len(positions_by_block),
            "observed_cramers_v": observed}


def quartile_bins(values: list[float], labels: list[str]) -> list[str]:
    """Bin a drive into within-actor quartiles."""
    if not values:
        return []
    ordered = sorted(values)
    cuts = [ordered[int(q * len(ordered))] for q in (0.25, 0.5, 0.75)]
    bins = []
    for value in values:
        if value <= cuts[0]:
            bins.append("q1")
        elif value <= cuts[1]:
            bins.append("q2")
        elif value <= cuts[2]:
            bins.append("q3")
        else:
            bins.append("q4")
    return bins


def analyze_actor(rows: list[dict], rng) -> dict:
    all_records = to_records(rows)
    # M5 is about the whole policy/embodiment relationship, so it must count the
    # body-gate overrides too: it uses warm-up-excluded decisions only, and never
    # the override-excluded set (which would make the override count trivially 0).
    raw_records = metrics.exclude_warmup_only(all_records, WARMUP)
    records = metrics.exclude_warmup_and_overrides(all_records, WARMUP)
    execution_records = [r for r in records
                         if r["status"] not in metrics.WORLD_OVERRIDE_STATUSES
                         and r.get("source") in (None, "controller")]
    result: dict = {"n_records": len(records), "n_execution_records": len(execution_records)}

    # M1 persistence
    counts = metrics.target_marginal(records)
    observed = metrics.mean_run_length(records)
    null = metrics.null_mean_run_length(counts)
    result["M1"] = {
        "commitments": sum(counts.values()),
        "distinct_targets": len(counts),
        "observed_mean_run": observed,
        "strict_mean_run": metrics.mean_run_length(records, strict=True),
        "independent_mean_run": null,
        "permutation_null": metrics.permutation_mean_run_length(counts, rng=rng, n=2000),
        "ratio": (observed / null) if null else None,
    }
    # One-sided permutation p: how often a marginals-preserving shuffle reaches
    # the observed mean run length.
    exceed = 0
    trials = 2000
    pool = []
    for target, count in counts.items():
        pool.extend([target] * count)
    for _ in range(trials):
        shuffled = pool[:]
        rng.shuffle(shuffled)
        runs = 0
        index = 0
        while index < len(shuffled):
            end = index + 1
            while end < len(shuffled) and shuffled[end] == shuffled[index]:
                end += 1
            runs += 1
            index = end
        mean_run = len(shuffled) / runs if runs else 0.0
        if mean_run >= observed:
            exceed += 1
    result["M1"]["permutation_p"] = (exceed + 1) / (trials + 1)
    # Within-trajectory selector ablation: if persistence were an artefact of the
    # selector's rare exploration draws, removing those decisions would collapse it.
    no_explore = [r for r in records if not r.get("explore")]
    result["M1"]["excluding_exploration_fired"] = {
        "decisions_removed": len(records) - len(no_explore),
        "mean_run": metrics.mean_run_length(no_explore),
        "permutation_p": None,
    }
    no_explore_counts = metrics.target_marginal(no_explore)
    if no_explore_counts:
        observed_no_explore = metrics.mean_run_length(no_explore)
        exceed_no_explore = 0
        pool_no_explore = []
        for target, count in no_explore_counts.items():
            pool_no_explore.extend([target] * count)
        for _ in range(1000):
            shuffled = pool_no_explore[:]
            rng.shuffle(shuffled)
            runs = 0
            index = 0
            while index < len(shuffled):
                end = index + 1
                while end < len(shuffled) and shuffled[end] == shuffled[index]:
                    end += 1
                runs += 1
                index = end
            if (len(shuffled) / runs if runs else 0.0) >= observed_no_explore:
                exceed_no_explore += 1
        result["M1"]["excluding_exploration_fired"]["permutation_p"] = (
            (exceed_no_explore + 1) / 1001)
        result["M1"]["excluding_exploration_fired"]["independent_mean_run"] = (
            metrics.null_mean_run_length(no_explore_counts))

    # M2 adaptive flexibility
    after_failure = metrics.switch_rate_after(execution_records, metrics.FAILURE_STATUSES)
    after_neutral = metrics.switch_rate_after(execution_records, metrics.NEUTRAL_STATUSES)
    result["M2"] = {
        "after_failure": after_failure,
        "after_neutral": after_neutral,
        "difference": metrics.two_proportion_difference(after_failure, after_neutral),
        "distance_delta_after_failure": metrics.distance_delta_after(
            execution_records, metrics.FAILURE_STATUSES),
        "distance_delta_after_neutral": metrics.distance_delta_after(
            execution_records, metrics.NEUTRAL_STATUSES),
        "cue_breakdown": cue_outcome_breakdown(execution_records),
    }

    # M3 stratified outcome sensitivity
    identity_support = strata_with_both_outcomes(
        execution_records, key=lambda r: (r["proposed_verb"], r["proposed_target"]))
    cue_support = strata_with_both_outcomes(
        execution_records, key=lambda r: (r["proposed_verb"], r["pt_cue"]))
    strata = metrics.odds_ratio_stratified(execution_records)
    supported = strata["strata_used"] >= MIN_SUPPORTED_STRATA
    result["M3"] = {
        "mantel_haenszel_or": strata["mantel_haenszel_or"],
        "strata_used": strata["strata_used"],
        "identity_strata_with_both_outcomes": len(identity_support),
        "support_precondition_met": supported,
        "determined": supported and strata["mantel_haenszel_or"] is not None,
        "p_value": None,
    }
    result["M3b"] = {
        "mantel_haenszel_or": metrics.odds_ratio_stratified(
            execution_records, key=lambda r: (r["proposed_verb"], r["pt_cue"]))["mantel_haenszel_or"],
        "cue_strata_with_both_outcomes": len(cue_support),
        "label": "secondary, partially confounded by identity",
    }
    # Stratified permutation: shuffle failure/neutral labels inside strata.
    strata_map: dict[tuple[str, str], list[dict]] = {}
    for record in execution_records:
        if record.get("status") not in metrics.FAILURE_STATUSES | metrics.NEUTRAL_STATUSES:
            continue
        if not metrics.is_commitment(record):
            continue
        strata_map.setdefault((record["proposed_verb"], record["proposed_target"]), []).append(record)
    observed_or = strata["mantel_haenszel_or"]
    exceed = 0
    trials = 2000
    for _ in range(trials):
        shuffled_records = []
        for bucket in strata_map.values():
            copy_bucket = list(bucket)
            labels = [r["status"] for r in copy_bucket]
            rng.shuffle(labels)
            for record, label in zip(copy_bucket, labels):
                shuffled_records.append({**record, "status": label})
        shuffled_records.sort(key=lambda r: r["tick"])
        candidate = metrics.odds_ratio_stratified(shuffled_records)["mantel_haenszel_or"]
        if candidate is None or observed_or is None:
            continue
        if abs(candidate - 1.0) >= abs(observed_or - 1.0):
            exceed += 1
    if supported:
        result["M3"]["p_value"] = ((exceed + 1) / (trials + 1)
                                   if observed_or is not None else None)
    else:
        result["M3"]["p_value"] = None
        result["M3"]["note"] = (
            "undetermined: too few identity strata contain both a failure and a "
            "neutral outcome for a stratified comparison")

    # M4 internal-state dependence (amendment A2: tick-block stratified primary)
    commitments = metrics.commitments(records)
    pairs_by_drive = {}
    if len(commitments) >= 20:
        cues = [r["pt_cue"] for r in commitments]
        blocks = [min(9, int(10 * index / len(commitments)))
                  for index in range(len(commitments))]
        for drive in DRIVES:
            values = [float(r[drive]) for r in commitments]
            bins = quartile_bins(values, cues)
            naive = metrics.cramers_v_permutation(list(zip(bins, cues)), rng=rng, n=2000)
            stratified = block_stratified_permutation(bins, cues, blocks, rng, n=2000)
            pairs_by_drive[drive] = {
                "naive": naive,
                "tick_block_stratified_p": stratified["p_value"],
                "tick_blocks": stratified["blocks"],
                "cramers_v": naive["cramers_v"],
            }
    result["M4"] = pairs_by_drive

    # M5 policy vs embodiment (all decisions after warm-up, gates included)
    total = len(raw_records)
    matched = sum(1 for r in raw_records
                  if r["executed_verb"] == r["proposed_verb"]
                  and r["executed_target"] == r["proposed_target"])
    rejected = sum(1 for r in raw_records if r["status"] in metrics.FAILURE_STATUSES)
    gated = sum(1 for r in raw_records if r["status"] in metrics.WORLD_OVERRIDE_STATUSES)
    result["M5"] = {
        "decisions": total,
        "executed_equals_proposal": matched,
        "executed_equals_proposal_rate": matched / total if total else None,
        "physics_rejected": rejected,
        "body_gate_overrode": gated,
        "exploration_fired": sum(1 for r in raw_records if r["explore"]),
        "decisions_after_warmup_including_overrides": len(raw_records),
        "analysed_after_override_exclusion": len(records),
    }

    result["movement"] = {"path": metrics.path_efficiency(records),
                          "reversals": metrics.reversal_rate(records),
                          "two_cycles": metrics.two_cycles(records)}
    return result


def categorize(actor: dict) -> dict:
    """Pre-registered category assignment (protocol §7)."""
    m1 = actor["M1"]
    ratio = m1["ratio"]
    above_chance = (ratio is not None and ratio > 1.0
                    and m1["permutation_p"] <= 0.05)
    difference = actor["M2"]["difference"]
    flexible = (difference["low"] is not None and difference["low"] > 0.0
                and actor["M3"].get("determined") is True
                and actor["M3"]["p_value"] is not None and actor["M3"]["p_value"] <= 0.05)
    state_dependent = any(v.get("tick_block_stratified_p") is not None
                          and v["tick_block_stratified_p"] <= 0.05
                          for v in actor["M4"].values())
    if not above_chance and (actor["M3"]["p_value"] is None or actor["M3"]["p_value"] > 0.05):
        base = "A"
    elif above_chance and not flexible:
        base = "B"
    elif above_chance and flexible:
        base = "C"
    else:
        base = "A"
    return {"base": base, "above_chance": above_chance,
            "flexible": flexible, "state_dependent": state_dependent}


def analyse_seed_set(seeds, rng) -> dict:
    """Analyse one pre-registered seed set; never mixes pilot with confirmation."""
    per_seed = {}
    category_counts: dict[str, int] = {}
    state_counts = {"state_dependent": 0, "not_state_dependent": 0}
    for seed in seeds:
        path = TRAJECTORY_DIR / f"seed-{seed}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        per_actor = {}
        seed_categories = []
        ratios = []
        for actor, stream in payload["streams"].items():
            analyzed = analyze_actor(stream, rng)
            category = categorize(analyzed)
            analyzed["category"] = category
            per_actor[actor] = analyzed
            seed_categories.append(category["base"])
            category_counts[category["base"]] = category_counts.get(category["base"], 0) + 1
            state_counts["state_dependent" if category["state_dependent"]
                         else "not_state_dependent"] += 1
            if analyzed["M1"]["ratio"] is not None:
                ratios.append(analyzed["M1"]["ratio"])
        per_seed[str(seed)] = {
            "birth_tick": payload["birth"]["birth_tick"],
            "actors": per_actor,
            "seed_category": (max(set(seed_categories), key=seed_categories.count)
                              if seed_categories else None),
            "persistence_ratio_bootstrap_over_actors": bootstrap_seed_ratio(ratios, rng),
        }
    return {"seeds": per_seed, "category_counts": category_counts,
            "state_dependence_counts": state_counts,
            "seed_categories": {seed: data["seed_category"]
                                for seed, data in per_seed.items()}}


def bootstrap_seed_ratio(ratios: list[float], rng, *, n: int = 2000) -> dict:
    """Per-seed persistence ratio with a bootstrap interval over the seed's actors.

    With three actors this interval has only three resampling units, so it is a
    coarse interval and is reported as such rather than as a precise estimate.
    """
    if not ratios:
        return {"ratio": None, "low": None, "high": None, "units": 0}
    point = sorted(ratios)[len(ratios) // 2]
    samples = []
    for _ in range(n):
        draw = [rng.choice(ratios) for _ in range(len(ratios))]
        samples.append(sorted(draw)[len(draw) // 2])
    samples.sort()
    return {"ratio": point, "low": samples[int(0.025 * len(samples))],
            "high": samples[int(0.975 * len(samples)) - 1], "units": len(ratios)}


def main() -> None:
    rng = common.seeded_rng(20261026)
    output = {"protocol": "docs/CETANA-PROTOCOL-20261026.md",
              "warmup_excluded": WARMUP,
              "pilot_seeds": list(PILOT_SEEDS),
              "confirmatory_seeds": list(CONFIRMATORY_SEEDS),
              "skipped_scenarios": list(SKIPPED_SCENARIOS)}
    confirmatory = analyse_seed_set(CONFIRMATORY_SEEDS, rng)
    output["seeds"] = confirmatory["seeds"]
    output["category_counts"] = confirmatory["category_counts"]
    output["state_dependence_counts"] = confirmatory["state_dependence_counts"]
    output["seed_categories"] = confirmatory["seed_categories"]
    # Pilot numbers are reported as exploratory provenance only, in a separate
    # block, never merged into the confirmatory counts.
    output["pilot_exploratory"] = analyse_seed_set(
        [seed for seed in PILOT_SEEDS
         if (TRAJECTORY_DIR / f"seed-{seed}.json").exists()], rng)
    output["aggregate"] = aggregate_effect_sizes(output["seeds"])
    stable = [cat for cat, count in output["category_counts"].items() if count >= 7]
    output["headline"] = {
        "stable_category": stable[0] if len(stable) == 1 else None,
        "note": ("stable requires the same category in >=7 of the analysed actor "
                 "streams across the confirmatory seeds"),
    }
    common.write_json(common.ARTIFACT_DIR / "results.json", output)
    print(json.dumps({k: output[k] for k in ("category_counts", "seed_categories",
                                             "state_dependence_counts", "headline",
                                             "aggregate")}, indent=1))


def aggregate_effect_sizes(seeds: dict) -> dict:
    """Distribution-level effect sizes across all confirmatory actor streams."""
    ratios, m2_diffs, m2_trials, m3_support, m4_hits = [], [], [], [], 0
    streams = 0
    failures_total = 0
    for data in seeds.values():
        for actor in data["actors"].values():
            streams += 1
            if actor["M1"]["ratio"] is not None:
                ratios.append(actor["M1"]["ratio"])
            m2_diffs.append(actor["M2"]["difference"]["difference"])
            m2_trials.append(actor["M2"]["after_failure"]["trials"])
            failures_total += actor["M2"]["after_failure"]["trials"]
            m3_support.append(actor["M3"]["identity_strata_with_both_outcomes"])
            m4_hits += 1 if actor["category"]["state_dependent"] else 0
    def stats(values):
        ordered = sorted(values)
        return {"min": ordered[0], "median": ordered[len(ordered) // 2],
                "max": ordered[-1], "n": len(ordered)}
    return {
        "actor_streams": streams,
        "persistence_ratio": stats(ratios),
        "failure_decision_total": failures_total,
        "m2_difference": stats(m2_diffs),
        "m3_identity_strata_with_both_outcomes": stats(m3_support),
        "m3_determined_streams": sum(1 for v in m3_support if v >= 5),
        "state_dependent_streams": m4_hits,
    }


if __name__ == "__main__":
    main()

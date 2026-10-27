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
    # Three pre-registered samples (protocol §5):
    #   proposals  -> M1/M4: warm-up excluded and empty scenes dropped, but body-gate
    #                 decisions KEPT, because the neural proposal exists on those
    #                 decisions even when the body refuses to execute it;
    #   execution  -> M2/M3: additionally excludes body-gate / non-controller
    #                 executions, because the outcome-conditional comparison needs an
    #                 outcome that the proposal actually caused;
    #   raw        -> M5: warm-up excluded only, gates included, because this metric
    #                 quantifies how often the body overrides the proposal.
    raw_records = metrics.exclude_warmup_only(all_records, WARMUP)
    proposals = [r for r in raw_records if r["entity_count"] > 0]
    records = metrics.exclude_warmup_and_overrides(all_records, WARMUP)
    execution_records = [r for r in records
                         if r["status"] not in metrics.WORLD_OVERRIDE_STATUSES
                         and r.get("source") in (None, "controller")]
    result: dict = {
        "n_records": len(records),
        "n_execution_records": len(execution_records),
        "n_proposal_records": len(proposals),
        "n_raw_records": len(raw_records),
        "body_gate_proposals_retained_in_M1_M4": sum(
            1 for r in proposals if r["status"] in metrics.WORLD_OVERRIDE_STATUSES),
    }

    # M1 persistence (proposals sample: gate decisions retained)
    counts = metrics.target_marginal(proposals)
    observed = metrics.mean_run_length(proposals)
    null = metrics.null_mean_run_length(counts)
    result["M1"] = {
        "commitments": sum(counts.values()),
        "distinct_targets": len(counts),
        "observed_mean_run": observed,
        "strict_mean_run": metrics.mean_run_length(proposals, strict=True),
        "sample": "proposals",
        "records": len(proposals),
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
    no_explore = [r for r in proposals if not r.get("explore")]
    result["M1"]["excluding_exploration_fired"] = {
        "decisions_removed": len(proposals) - len(no_explore),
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

    # M3 stratified outcome sensitivity (actor level; the registered verdict is
    # assessed at seed level, see seed_level_metrics)
    actor_table = metrics.stratum_counts(execution_records)
    cue_table = metrics.stratum_counts(
        execution_records, key=lambda r: (r["proposed_verb"], r["pt_cue"]))
    strata = metrics.odds_ratio_from_strata(actor_table)
    supported = strata["strata_with_both_exposures"] >= MIN_SUPPORTED_STRATA
    result["M3"] = {
        "mantel_haenszel_or": strata["mantel_haenszel_or"],
        "estimable": strata["estimable"],
        "strata_with_both_exposures": strata["strata_with_both_exposures"],
        "contributing_strata": strata["contributing_strata"],
        "support_precondition_met": supported,
        "determined": bool(supported and strata["estimable"]),
        "p_value": None,
    }
    result["M3b"] = {
        "mantel_haenszel_or": metrics.odds_ratio_from_strata(cue_table)["mantel_haenszel_or"],
        "cue_strata_with_both_exposures":
            metrics.strata_with_both_exposures(cue_table),
        "label": "secondary, partially confounded by identity",
    }
    observed_or = strata["mantel_haenszel_or"]
    exceed = 0
    trials = 2000
    if observed_or is not None:
        for _ in range(trials):
            candidate = metrics.odds_ratio_from_strata(
                metrics.stratum_counts(_shuffle_labels(execution_records, rng)))
            if candidate["mantel_haenszel_or"] is None:
                continue
            if abs(candidate["mantel_haenszel_or"] - 1.0) >= abs(observed_or - 1.0):
                exceed += 1
    if supported and observed_or is not None:
        result["M3"]["p_value"] = (exceed + 1) / (trials + 1)
    else:
        result["M3"]["p_value"] = None
        result["M3"]["note"] = (
            "undetermined: too few identity strata contain both a failure and a "
            "neutral outcome for a stratified comparison")

    # M4 internal-state dependence (amendment A2: tick-block stratified primary)
    commitments = metrics.commitments(proposals)
    pairs_by_drive = {}
    if len(commitments) >= 20:
        cues = [r["pt_cue"] for r in commitments]
        # Time control on TICKS, as the amendment registered: deciles of the
        # analysed episode's tick range, so commitments separated by long WAIT/rest
        # stretches cannot be lumped into the same block just because they are
        # adjacent in the commitment index.
        ticks = [r["tick"] for r in commitments]
        first, last = min(ticks), max(ticks)
        span = max(1, last - first + 1)
        blocks = [min(9, int(10 * (tick - first) / span)) for tick in ticks]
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
    # Pooling inputs for the seed-level analysis; stripped before serialisation.
    result["_strata"] = metrics.stratum_counts(execution_records)
    result["_records"] = execution_records
    return result


def seed_level_metrics(payload: dict, rng) -> dict:
    """Pool a seed's actors into the seed-level metric set that §7 classifies on.

    Pooling rules, so nothing is silently mixed:
      - M1: ratio = median of the actors' ratios, with a bootstrap interval over
        actors (protocol §4 M1's "per-seed ratio with a bootstrap interval over
        actors");
      - M2: binomial trials are pooled (switches and trials summed across actors),
        which is legitimate for a proportion;
      - M3: the per-(verb,target) switch/stay TABLES are merged and the
        Mantel-Haenszel odds ratio recomputed from the merged table. The actor
        record sequences are never concatenated, which would fabricate cross-actor
        pairs;
      - M4: D is flagged when a majority of the seed's actors show at least one
        drive surviving the tick-block time control.
    """
    per_actor = {}
    ratios = []
    failure_switches = failure_trials = 0
    neutral_switches = neutral_trials = 0
    tables = []
    state_dependent_actors = 0
    for actor, stream in payload["streams"].items():
        analyzed = analyze_actor(stream, rng)
        per_actor[actor] = analyzed
        if analyzed["M1"]["ratio"] is not None:
            ratios.append(analyzed["M1"]["ratio"])
        failure_switches += analyzed["M2"]["after_failure"]["switches"]
        failure_trials += analyzed["M2"]["after_failure"]["trials"]
        neutral_switches += analyzed["M2"]["after_neutral"]["switches"]
        neutral_trials += analyzed["M2"]["after_neutral"]["trials"]
        tables.append(analyzed["_strata"])
        if any(value.get("tick_block_stratified_p") is not None
               and value["tick_block_stratified_p"] <= 0.05
               for value in analyzed["M4"].values()):
            state_dependent_actors += 1

    merged = metrics.merge_strata(*tables)
    m3 = metrics.odds_ratio_from_strata(merged)
    support = m3["strata_with_both_exposures"]
    m3["support_precondition_met"] = support >= MIN_SUPPORTED_STRATA

    # Stratified permutation at seed level: shuffle the failure/neutral label inside
    # each stratum of each actor, merge the tables, recompute OR_MH.
    observed_or = m3["mantel_haenszel_or"]
    exceed = 0
    trials = 2000
    if observed_or is not None:
        for _ in range(trials):
            shuffled_tables = []
            for analyzed in per_actor.values():
                shuffled_tables.append(
                    metrics.stratum_counts(_shuffle_labels(analyzed["_records"], rng)))
            candidate = metrics.odds_ratio_from_strata(
                metrics.merge_strata(*shuffled_tables))["mantel_haenszel_or"]
            if candidate is None:
                continue
            if abs(candidate - 1.0) >= abs(observed_or - 1.0):
                exceed += 1
    m3["p_value"] = ((exceed + 1) / (trials + 1)
                     if observed_or is not None else None)
    m3["determined"] = bool(m3["support_precondition_met"] and observed_or is not None)

    after_failure = {"switches": failure_switches, "trials": failure_trials,
                     "rate": failure_switches / failure_trials if failure_trials else 0.0}
    after_neutral = {"switches": neutral_switches, "trials": neutral_trials,
                     "rate": neutral_switches / neutral_trials if neutral_trials else 0.0}
    for block in (after_failure, after_neutral):
        low, high = metrics._wilson(block["switches"], block["trials"])
        block["wilson_low"], block["wilson_high"] = low, high
    difference = metrics.two_proportion_difference(after_failure, after_neutral)

    state_dependent = state_dependent_actors * 2 > len(per_actor)
    result = {
        "actors": per_actor,
        # Actor-level pattern labels are DESCRIPTIVE ONLY (protocol §7 classifies
        # per seed); they are printed with an explicit "exploratory" marker.
        "actor_patterns_exploratory": {
            actor: _actor_pattern(analyzed) for actor, analyzed in per_actor.items()},
        "seed_actors": len(per_actor),
        "M1": {"ratio": median(ratios) if ratios else None,
               "bootstrap_over_actors": bootstrap_seed_ratio(ratios, rng),
               "actor_ratios": ratios},
        "M2": {"after_failure": after_failure, "after_neutral": after_neutral,
               "difference": difference},
        "M3": m3,
        "M4": {"state_dependent_actors": state_dependent_actors,
               "state_dependent": state_dependent,
               "actor_drives": {actor: {drive: analyzed["M4"][drive]["tick_block_stratified_p"]
                                        for drive in analyzed["M4"]}
                                for actor, analyzed in per_actor.items()}},
    }
    result["category"] = categorize_seed(result)
    return result


def _actor_pattern(analyzed: dict) -> dict:
    """Descriptive per-actor pattern, never a registered category."""
    ratio = analyzed["M1"]["ratio"]
    above = bool(ratio is not None and ratio > 1.0
                 and analyzed["M1"]["permutation_p"] <= 0.05)
    m3 = analyzed["M3"]
    determined = bool(m3.get("determined"))
    significant = determined and m3.get("p_value") is not None \
        and m3["p_value"] <= 0.05
    pattern = ("persistent" if above else "not-persistent-above-chance")
    return {"pattern": pattern,
            "m3_determined": determined,
            "m3_significant": significant,
            "registered": False,
            "label": "exploratory"}


def _shuffle_labels(records: list[dict], rng) -> list[dict]:
    """Permute exposure labels WITHIN each (verb, target) stratum of one actor.

    The registered null (protocol §4 M3) is a stratified permutation: the
    Mantel-Haenszel comparison holds the stratification fixed and only asks how
    often a label assignment *within* the strata reproduces the observed
    association. Shuffling labels across the whole stream instead changes each
    stratum's failure/neutral counts, so it tests a different null: it can reach
    odds ratios that no within-stratum permutation can produce, which makes the
    test's p-value depend on between-stratum composition rather than on the
    within-stratum association the design is about.

    Exposure counts are therefore preserved per actor x stratum, not merely per
    actor: each stratum keeps exactly its original multiset of failure/neutral
    labels, and only their positions inside that stratum change.
    """
    strata: dict[tuple, list[int]] = {}
    for index, record in enumerate(records):
        status = record.get("status")
        if status in metrics.FAILURE_STATUSES or status in metrics.NEUTRAL_STATUSES:
            key = (record.get("proposed_verb"), record.get("proposed_target"))
            strata.setdefault(key, []).append(index)
    shuffled = list(records)
    for positions in strata.values():
        labels = [records[i]["status"] for i in positions]
        rng.shuffle(labels)
        for position, label in zip(positions, labels):
            shuffled[position] = {**shuffled[position], "status": label}
    return shuffled


def categorize_seed(seed: dict) -> dict:
    """The registered §7 predicates, applied at seed level, with no fallback.

    A: M1 ratio interval includes 1 AND M3 p > 0.05.
    B: M1 interval excludes 1 (above), M2 interval includes 0, M3 p > 0.05.
    C: M1 interval excludes 1 (above), M2 interval excludes 0 with a higher switch
       rate after failure, M3 support met and p <= 0.05.
    Anything else is `unclassified`. The protocol's `M3 p > 0.05` clause requires a
    *determined* test: an untested or under-supported M3 is missing evidence, not
    evidence of the null, so it satisfies none of A, B or C. B is likewise not a
    consolation prize for failing to establish C — it too requires a determined null
    outcome-sensitivity test.
    """
    interval = seed["M1"]["bootstrap_over_actors"]
    low, high = interval["low"], interval["high"]
    m1_includes_one = (low is None or high is None or low <= 1.0 <= high)
    m1_above_one = (low is not None and low > 1.0)
    difference = seed["M2"]["difference"]
    m2_includes_zero = (difference["low"] <= 0.0 <= difference["high"])
    m2_above_zero = difference["low"] > 0.0
    m3 = seed["M3"]
    m3_determined = bool(m3["determined"])
    m3_significant = m3_determined and m3["p_value"] is not None and m3["p_value"] <= 0.05
    m3_null = m3_determined and m3["p_value"] is not None and m3["p_value"] > 0.05

    if m1_includes_one and m3_null:
        base = "A"
        basis = "M1 interval includes 1 and M3 determined with p > 0.05"
    elif m1_above_one and m2_includes_zero and m3_null:
        base = "B"
        basis = "M1 interval above 1, M2 interval includes 0, M3 determined and null"
    elif m1_above_one and m2_above_zero and m3_significant and m3["support_precondition_met"]:
        base = "C"
        basis = "M1 above 1, M2 above 0, M3 determined, significant and supported"
    else:
        base = "unclassified"
        basis = ("registered predicates unmet: "
                 f"M1 interval [{low}, {high}], M2 interval "
                 f"[{difference['low']}, {difference['high']}], "
                 f"M3 determined={m3_determined}, support="
                 f"{m3['strata_with_both_exposures']}")
    return {"base": base, "basis": basis, "m1_above_one": m1_above_one,
            "m1_includes_one": m1_includes_one, "m2_includes_zero": m2_includes_zero,
            "m3_determined": m3_determined, "m3_significant": m3_significant,
            "state_dependent": seed["M4"]["state_dependent"]}


def median(values: list[float]) -> float:
    """Correct sample median (mean of the two middle values when n is even).

    An earlier version used ordered[n // 2], which for the 30-stream aggregate
    reported the 16th order statistic as a "median".
    """
    ordered = sorted(values)
    size = len(ordered)
    if size == 0:
        return 0.0
    if size % 2:
        return ordered[size // 2]
    return (ordered[size // 2 - 1] + ordered[size // 2]) / 2


def bootstrap_seed_ratio(ratios: list[float], rng, *, n: int = 2000) -> dict:
    """Per-seed persistence ratio with a bootstrap interval over the seed's actors.

    With three actors this interval has only three resampling units, so it is a
    coarse interval and is reported as such rather than as a precise estimate.
    """
    if not ratios:
        return {"ratio": None, "low": None, "high": None, "units": 0}
    point = median(ratios)
    samples = []
    for _ in range(n):
        draw = [rng.choice(ratios) for _ in range(len(ratios))]
        samples.append(median(draw))
    samples.sort()
    return {"ratio": point, "low": samples[int(0.025 * len(samples))],
            "high": samples[int(0.975 * len(samples)) - 1], "units": len(ratios)}


def _strip_private(value):
    """Remove pooling inputs (keys starting with _) before serialisation."""
    if isinstance(value, dict):
        return {k: _strip_private(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [_strip_private(v) for v in value]
    return value


def load_seed_payload(seeds, *, required: bool) -> dict:
    """Load the seed payloads, failing loudly when a required file is missing.

    The stopping rule requires exactly the pre-registered confirmatory seeds; a
    silently shortened set would produce a headline over an unreported subset. So a
    missing confirmatory trajectory is a hard error, not a skip. Pilot files are
    optional (they are excluded from confirmation and only reported separately).
    """
    payloads = {}
    for seed in seeds:
        path = TRAJECTORY_DIR / f"seed-{seed}.json"
        if not path.exists():
            if required:
                raise SystemExit(
                    f"missing required confirmatory trajectory {path} - the "
                    f"pre-registered confirmatory set is {list(CONFIRMATORY_SEEDS)}")
            continue
        payloads[seed] = json.loads(path.read_text())
    return payloads


def analyse_seed_set(seeds, rng, *, required: bool) -> dict:
    """Analyse one pre-registered seed set; never mixes pilot with confirmation."""
    payloads = load_seed_payload(seeds, required=required)
    per_seed = {}
    category_counts: dict[str, int] = {}
    state_counts = {"state_dependent": 0, "not_state_dependent": 0}
    for seed, payload in payloads.items():
        analyzed = seed_level_metrics(payload, rng)
        per_seed[str(seed)] = {
            "birth_tick": payload["birth"]["birth_tick"],
            **_strip_private(analyzed),
        }
        category = analyzed["category"]["base"]
        category_counts[category] = category_counts.get(category, 0) + 1
        state_counts["state_dependent" if analyzed["M4"]["state_dependent"]
                     else "not_state_dependent"] += 1
    return {"seeds": per_seed, "category_counts": category_counts,
            "state_dependence_counts": state_counts,
            "seed_categories": {seed: data["category"]["base"]
                                for seed, data in per_seed.items()}}


def main() -> None:
    rng = common.seeded_rng(20261026)
    output = {"protocol": "docs/CETANA-PROTOCOL-20261026.md",
              "warmup_excluded": WARMUP,
              "pilot_seeds": list(PILOT_SEEDS),
              "confirmatory_seeds": list(CONFIRMATORY_SEEDS),
              "skipped_scenarios": list(SKIPPED_SCENARIOS),
              "category_unit": "seed (protocol §7); actor-level patterns are descriptive"}
    confirmatory = analyse_seed_set(CONFIRMATORY_SEEDS, rng, required=True)
    output["seeds"] = confirmatory["seeds"]
    output["seed_category_counts"] = confirmatory["category_counts"]
    output["state_dependence_counts"] = confirmatory["state_dependence_counts"]
    output["seed_categories"] = confirmatory["seed_categories"]
    output["pilot_exploratory"] = _strip_private(
        analyse_seed_set([seed for seed in PILOT_SEEDS
                          if (TRAJECTORY_DIR / f"seed-{seed}.json").exists()],
                         rng, required=False))
    output["aggregate"] = aggregate_effect_sizes(output["seeds"])
    total_seeds = len(output["seeds"])
    # "Stable" can only mean a registered category; `unclassified` is the absence of
    # an assignable category, not a verdict in its own right.
    stable = [category for category, count in output["seed_category_counts"].items()
              if count >= 7 and category in ("A", "B", "C")]
    output["headline"] = {
        "stable_category": stable[0] if len(stable) == 1 else None,
        "classified_seeds": sum(count for category, count in
                                output["seed_category_counts"].items()
                                if category != "unclassified"),
        "unclassified_seeds": output["seed_category_counts"].get("unclassified", 0),
        "confirmatory_seeds_analysed": total_seeds,
        "note": ("stable requires the same REGISTERED category in >=7 of the "
                 f"{total_seeds} confirmatory seeds (protocol §7); unclassified "
                 "seeds have no registered category because a predicate was unmet"),
    }
    common.write_json(common.ARTIFACT_DIR / "results.json", output)
    print(json.dumps({k: output[k] for k in ("seed_category_counts", "seed_categories",
                                             "state_dependence_counts", "headline",
                                             "aggregate")}, indent=1))


def aggregate_effect_sizes(seeds: dict) -> dict:
    """Distribution-level effect sizes across the confirmatory actor streams."""
    ratios, m2_diffs, m3_support, m4_hits, failures_total = [], [], [], 0, 0
    streams = 0
    for data in seeds.values():
        for actor in data["actors"].values():
            streams += 1
            if actor["M1"]["ratio"] is not None:
                ratios.append(actor["M1"]["ratio"])
            m2_diffs.append(actor["M2"]["difference"]["difference"])
            failures_total += actor["M2"]["after_failure"]["trials"]
            m3_support.append(actor["M3"]["strata_with_both_exposures"])
            if any(value.get("tick_block_stratified_p") is not None
                   and value["tick_block_stratified_p"] <= 0.05
                   for value in actor["M4"].values()):
                m4_hits += 1

    def stats(values):
        return {"min": min(values), "median": median(values),
                "max": max(values), "n": len(values)}

    return {
        "actor_streams": streams,
        "persistence_ratio": stats(ratios),
        "failure_decision_total": failures_total,
        "m2_difference": stats(m2_diffs),
        "m3_strata_with_both_exposures": stats(m3_support),
        "m3_determined_streams": sum(1 for value in m3_support if value >= MIN_SUPPORTED_STRATA),
        "state_dependent_streams": m4_hits,
        "seed_persistence_ratio": stats([seed["M1"]["ratio"]
                                         for seed in seeds.values()
                                         if seed["M1"]["ratio"] is not None]),
        "seed_m2_difference": stats([seed["M2"]["difference"]["difference"]
                                     for seed in seeds.values()]),
    }


if __name__ == "__main__":
    main()

"""Pre-registered metrics for the cetanā goal-persistence study.

All functions are pure: they take decision records (the runtime's own audit
fields) and return numbers, so every claim in the report can be recomputed from
the stored artefacts without re-running the world.

Vocabulary used throughout:

- *commitment*: the target the neural controller asked for on a decision
  (`proposed_target`) when that decision proposed a targeted verb. WAIT
  proposals carry no target and are therefore not commitments.
- *run length*: the number of consecutive commitments of the same target.
- *switch*: a commitment that differs from the previous commitment.
- *failure status*: a physically rejected/clamped execution. Body-gate and
  ceremony statuses are NOT failures: they are world overrides of a proposal
  that was computed normally.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

TARGETED_VERBS = frozenset({"look", "approach", "retreat", "eat", "push"})
FAILURE_STATUSES = frozenset({
    "rejected_out_of_range",
    "rejected_not_edible",
    "rejected_not_movable",
    "rejected_unknown_target",
    "rejected_missing_target",
    "clamped_to_wait",
})
NEUTRAL_STATUSES = frozenset({"success", "already_at_target"})
WORLD_OVERRIDE_STATUSES = frozenset({
    "physiological_rest",
    "physiological_exhaustion",
    "family_ceremony",
})


def is_commitment(record: dict[str, Any]) -> bool:
    return (record.get("proposed_verb") in TARGETED_VERBS
            and record.get("proposed_target") is not None)


def commitments(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The subsequence of decisions that propose a target.

    Primary definition: WAIT proposals are *skipped*, so a run continues across
    an interposed WAIT. The strict sensitivity variant is `strict_commitments`.
    """
    return [r for r in records if is_commitment(r)]


def strict_run_breaks_on_wait(records: Sequence[dict[str, Any]]) -> bool:
    """Documentation helper: the sensitivity variant breaks runs at any WAIT."""
    return any(not is_commitment(r) for r in records)


def run_lengths(records: Sequence[dict[str, Any]], *, strict: bool = False) -> list[int]:
    """Consecutive same-target commitment run lengths.

    strict=False (primary): WAIT decisions are skipped entirely.
    strict=True (sensitivity): any non-commitment decision ends the current run.
    """
    lengths: list[int] = []
    current_target = None
    current_len = 0
    for record in records:
        if not is_commitment(record):
            if strict and current_len:
                lengths.append(current_len)
                current_target, current_len = None, 0
            continue
        target = record["proposed_target"]
        if target == current_target:
            current_len += 1
        else:
            if current_len:
                lengths.append(current_len)
            current_target, current_len = target, 1
    if current_len:
        lengths.append(current_len)
    return lengths


def mean_run_length(records: Sequence[dict[str, Any]], *, strict: bool = False) -> float:
    lengths = run_lengths(records, strict=strict)
    return sum(lengths) / len(lengths) if lengths else 0.0


def target_marginal(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in commitments(records):
        target = record["proposed_target"]
        counts[target] = counts.get(target, 0) + 1
    return counts


def null_mean_run_length(counts: dict[str, int]) -> float:
    """Mean run length expected if commitments were i.i.d. draws of the marginal.

    E[run] = 1 / (1 - sum(p_i^2)) for a geometric run distribution.
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    collapse = sum((c / total) ** 2 for c in counts.values())
    if collapse >= 1.0:
        return float("inf")
    return 1.0 / (1.0 - collapse)


def permutation_mean_run_length(counts: dict[str, int], *, rng, n: int = 2000) -> dict[str, float]:
    """Null distribution of run lengths over marginals-preserving shuffles.

    Returns the mean, the 95% interval, and the one-sided p-value for
    "observed persistence exceeds chance".
    """
    pool: list[str] = []
    for target, count in counts.items():
        pool.extend([target] * count)
    means = []
    for _ in range(n):
        shuffled = pool[:]
        rng.shuffle(shuffled)
        runs = 0
        i = 0
        while i < len(shuffled):
            j = i + 1
            while j < len(shuffled) and shuffled[j] == shuffled[i]:
                j += 1
            runs += 1
            i = j
        means.append(len(shuffled) / runs if runs else 0.0)
    means.sort()
    return {
        "mean": sum(means) / len(means) if means else 0.0,
        "p05": means[int(0.05 * len(means))] if means else 0.0,
        "p95": means[int(0.95 * len(means)) - 1] if means else 0.0,
        "max": means[-1] if means else 0.0,
        "samples": len(means),
    }


def switch_flags(records: Sequence[dict[str, Any]]) -> list[int]:
    """1 where the commitment changed relative to the previous commitment."""
    flags: list[int] = []
    previous = None
    for record in commitments(records):
        target = record["proposed_target"]
        flags.append(0 if previous is None else int(target != previous))
        previous = target
    return flags


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def switch_rate_after(records: Sequence[dict[str, Any]],
                      statuses: frozenset[str]) -> dict[str, Any]:
    """P(next commitment differs | this decision executed with `statuses`)."""
    trials = 0
    switches = 0
    sequence = list(records)
    for index in range(len(sequence) - 1):
        if sequence[index].get("status") not in statuses:
            continue
        if not is_commitment(sequence[index]):
            continue
        following = next((r for r in sequence[index + 1:] if is_commitment(r)), None)
        if following is None:
            continue
        trials += 1
        switches += int(following["proposed_target"] != sequence[index]["proposed_target"])
    low, high = _wilson(switches, trials)
    return {"switches": switches, "trials": trials,
            "rate": switches / trials if trials else 0.0,
            "wilson_low": low, "wilson_high": high}


def stratum_counts(records: Sequence[dict[str, Any]], key=None) -> dict[tuple, dict]:
    """Switch/stay counts per stratum per exposure.

    Each stratum is `{"failure": [switched, stayed], "neutral": [switched, stayed]}`.
    Exposing the table lets a caller pool strata across actors (seed-level analysis)
    without concatenating actor sequences, which would fabricate cross-actor pairs.
    """
    if key is None:
        key = lambda r: (r["proposed_verb"], r["proposed_target"])
    strata: dict[tuple, dict[str, list[int]]] = {}
    sequence = list(records)
    for index in range(len(sequence) - 1):
        record = sequence[index]
        status = record.get("status")
        if status not in FAILURE_STATUSES and status not in NEUTRAL_STATUSES:
            continue
        if not is_commitment(record):
            continue
        following = next((r for r in sequence[index + 1:] if is_commitment(r)), None)
        if following is None:
            continue
        exposure = "failure" if status in FAILURE_STATUSES else "neutral"
        switched = int(following["proposed_target"] != record["proposed_target"])
        bucket = strata.setdefault(key(record), {"failure": [0, 0], "neutral": [0, 0]})
        bucket[exposure][0] += switched
        bucket[exposure][1] += 1 - switched
    return strata


def merge_strata(*tables: dict[tuple, dict]) -> dict[tuple, dict]:
    """Add several stratum tables together (e.g. one per actor)."""
    merged: dict[tuple, dict] = {}
    for table in tables:
        for stratum, bucket in table.items():
            target = merged.setdefault(stratum, {"failure": [0, 0], "neutral": [0, 0]})
            for exposure in ("failure", "neutral"):
                target[exposure][0] += bucket[exposure][0]
                target[exposure][1] += bucket[exposure][1]
    return merged


def strata_with_both_exposures(table: dict[tuple, dict]) -> int:
    """Strata that contain at least one failure trial and one neutral trial."""
    return sum(1 for bucket in table.values()
               if sum(bucket["failure"]) > 0 and sum(bucket["neutral"]) > 0)


def odds_ratio_from_strata(strata: dict[tuple, dict]) -> dict[str, Any]:
    """Mantel-Haenszel odds ratio from a (possibly pooled) stratum table.

    Per stratum the 2x2 table is

                     switched   stayed
        failure         a          b
        neutral         c          d

    and the estimator is OR_MH = sum(a_i d_i / n_i) / sum(b_i c_i / n_i). An earlier
    implementation used a *risk ratio*, which disagrees whenever the two exposure
    groups differ in size (6/4 vs 3/7 gives 2.0 instead of 3.5).
    """
    numerator = 0.0
    denominator = 0.0
    used_strata = 0
    contributing_strata = 0
    for bucket in strata.values():
        a, b = bucket["failure"]
        c, d = bucket["neutral"]
        total = a + b + c + d
        if total == 0:
            continue
        used_strata += 1
        if a * d or b * c:
            contributing_strata += 1
        numerator += a * d / total
        denominator += b * c / total
    base = {"strata_used": used_strata, "contributing_strata": contributing_strata,
            "strata_with_both_exposures": strata_with_both_exposures(strata)}
    if denominator == 0.0 and numerator == 0.0:
        return {**base, "mantel_haenszel_or": None, "estimable": False,
                "infinite": False,
                "note": "no stratum contributed both a failure and a neutral switch/stay pair"}
    if denominator == 0.0:
        return {**base, "mantel_haenszel_or": None, "estimable": False,
                "infinite": True,
                "note": "every stratum had zero stays after failure or zero switches after neutral"}
    return {**base, "mantel_haenszel_or": numerator / denominator,
            "estimable": True, "infinite": False}


def odds_ratio_stratified(records: Sequence[dict[str, Any]],
                          key=None) -> dict[str, Any]:
    """Mantel-Haenszel odds ratio for switch | failure vs switch | neutral.

    Strata default to (proposed verb, proposed target) so the comparison is not
    confounded by which verb or target the controller happened to propose. A `key`
    callable may substitute a different (deliberately weaker) stratification; such
    a variant must be reported as partially confounded.
    """
    return odds_ratio_from_strata(stratum_counts(records, key))


def cramers_v(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Association between two categorical variables (drives vs target cue class)."""
    if not pairs:
        return {"cramers_v": 0.0, "chi2": 0.0, "n": 0, "rows": 0, "cols": 0}
    rows: dict[str, int] = {}
    cols: dict[str, int] = {}
    cells: dict[tuple[str, str], int] = {}
    for row, col in pairs:
        rows[row] = rows.get(row, 0) + 1
        cols[col] = cols.get(col, 0) + 1
        cells[(row, col)] = cells.get((row, col), 0) + 1
    n = len(pairs)
    chi2 = 0.0
    # Every cell of the contingency table contributes, including the empty ones:
    # omitting unobserved cells would silently halve the statistic.
    for row in rows:
        for col in cols:
            expected = rows[row] * cols[col] / n
            observed = cells.get((row, col), 0)
            chi2 += (observed - expected) ** 2 / expected
    r, c = len(rows), len(cols)
    if r < 2 or c < 2:
        return {"cramers_v": 0.0, "chi2": chi2, "n": n, "rows": r, "cols": c}
    v = math.sqrt(chi2 / (n * (min(r, c) - 1)))
    return {"cramers_v": v, "chi2": chi2, "n": n, "rows": r, "cols": c}


def cramers_v_permutation(pairs: Sequence[tuple[str, str]], *, rng,
                          n: int = 2000) -> dict[str, Any]:
    """Permutation p-value for Cramér's V by shuffling the column labels."""
    observed = cramers_v(pairs)
    if observed["n"] == 0 or observed["rows"] < 2 or observed["cols"] < 2:
        return {**observed, "p_value": 1.0}
    row_labels = [p[0] for p in pairs]
    col_labels = [p[1] for p in pairs]
    exceed = 0
    for _ in range(n):
        shuffled = col_labels[:]
        rng.shuffle(shuffled)
        if cramers_v(list(zip(row_labels, shuffled)))["cramers_v"] >= observed["cramers_v"]:
            exceed += 1
    return {**observed, "p_value": (exceed + 1) / (n + 1), "permutations": n}


def bootstrap_ratio(numerator: Sequence[float], denominator: Sequence[float],
                    *, rng, n: int = 2000, z: float = 1.96) -> dict[str, Any]:
    """Ratio of two means with a percentile bootstrap interval."""
    if not numerator or not denominator:
        return {"ratio": None, "low": None, "high": None}
    point = (sum(numerator) / len(numerator)) / (sum(denominator) / len(denominator))
    samples = []
    for _ in range(n):
        num = sum(rng.choice(numerator) for _ in range(len(numerator))) / len(numerator)
        den = sum(rng.choice(denominator) for _ in range(len(denominator))) / len(denominator)
        if den > 0:
            samples.append(num / den)
    samples.sort()
    if not samples:
        return {"ratio": point, "low": None, "high": None}
    low = samples[int(0.025 * len(samples))]
    high = samples[int(0.975 * len(samples)) - 1]
    return {"ratio": point, "low": low, "high": high, "samples": len(samples)}


def two_proportion_difference(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Difference of two switch rates with a Newcombe-style interval."""
    p1, n1 = first["rate"], first["trials"]
    p2, n2 = second["rate"], second["trials"]
    a = _wilson(int(round(p1 * n1)), n1)
    b = _wilson(int(round(p2 * n2)), n2)
    diff = p1 - p2
    low = diff - math.sqrt((p1 - a[0]) ** 2 + (b[1] - p2) ** 2)
    high = diff + math.sqrt((a[1] - p1) ** 2 + (p2 - b[0]) ** 2)
    return {"difference": diff, "low": low, "high": high}


def distance_delta_after(records: Sequence[dict[str, Any]],
                         statuses: frozenset[str]) -> dict[str, Any]:
    """Change in distance to the newly proposed target after `statuses` decisions.

    Negative means the new commitment points at something nearer than the target
    that just failed, i.e. the replan is *relevant* rather than random.
    """
    deltas: list[float] = []
    sequence = list(records)
    for index in range(len(sequence) - 1):
        record = sequence[index]
        if record.get("status") not in statuses or not is_commitment(record):
            continue
        following = next((r for r in sequence[index + 1:] if is_commitment(r)), None)
        if following is None:
            continue
        before = next((e["distance"] for e in record["entities"]
                       if e["id"] == record["proposed_target"]), None)
        after = next((e["distance"] for e in following["entities"]
                      if e["id"] == following["proposed_target"]), None)
        if before is None or after is None:
            continue
        deltas.append(after - before)
    if not deltas:
        return {"mean_delta": None, "n": 0}
    return {"mean_delta": sum(deltas) / len(deltas), "n": len(deltas)}


def reversal_rate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Direction reversals per walking decision (PR #19 Finding 2's metric).

    A walking step is the displacement between consecutive decision snapshots;
    a reversal is a walking step whose direction has a negative dot product with
    the previous walking step (>90 degrees of turn).
    """
    points = [(r["position"]["x"], r["position"]["y"]) for r in records
              if r["position"].get("x") is not None]
    steps: list[tuple[float, float]] = []
    for index in range(1, len(points)):
        dx = points[index][0] - points[index - 1][0]
        dy = points[index][1] - points[index - 1][1]
        if math.hypot(dx, dy) >= 1e-6:
            steps.append((dx, dy))
    reversals = 0
    for index in range(1, len(steps)):
        if steps[index][0] * steps[index - 1][0] + steps[index][1] * steps[index - 1][1] < 0:
            reversals += 1
    return {"walking": len(steps), "reversals": reversals,
            "rate": reversals / len(steps) if steps else 0.0}


def path_efficiency(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Path length vs net displacement (PR #19 Finding 2's efficiency metric)."""
    points = [(r["position"]["x"], r["position"]["y"]) for r in records
              if r["position"].get("x") is not None]
    if len(points) < 2:
        return {"path": 0.0, "net": 0.0, "efficiency": None}
    path = sum(math.hypot(points[i][0] - points[i - 1][0],
                          points[i][1] - points[i - 1][1])
               for i in range(1, len(points)))
    net = math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    return {"path": path, "net": net,
            "efficiency": net / path if path else None}


def two_cycles(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Alternation patterns (A,B,A,B) in the target sequence — the audit's oscillation."""
    targets = [r["proposed_target"] for r in commitments(records)]
    runs = 0
    for index in range(len(targets) - 3):
        if targets[index] != targets[index + 1] and targets[index] == targets[index + 2] \
                and targets[index + 1] == targets[index + 3]:
            runs += 1
    length = max(0, len(targets) - 3)
    return {"alternations": runs, "opportunities": length,
            "rate": runs / length if length else 0.0}


def exclude_warmup_only(records: Sequence[dict[str, Any]],
                        warmup: int) -> list[dict[str, Any]]:
    """M5's denominator: every decision after warm-up, body gates included."""
    return [record for index, record in enumerate(records) if index >= warmup]


def exclude_warmup_and_overrides(records: Sequence[dict[str, Any]],
                                 warmup: int) -> list[dict[str, Any]]:
    """Pre-registered exclusions: warm-up decisions and world-override decisions."""
    kept = []
    for index, record in enumerate(records):
        if index < warmup:
            continue
        if record.get("status") in WORLD_OVERRIDE_STATUSES:
            continue
        if record.get("source") not in (None, "controller"):
            continue
        if record.get("entity_count", 0) == 0:
            continue
        kept.append(record)
    return kept

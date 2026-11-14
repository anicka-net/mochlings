"""Compute preregistered statistical summary across steering_exp1 artifacts."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List

from experiments.steering_exp1.common import (
    EXPLORE_VERBS,
    artifact_path,
    bootstrap_ci95,
    mcnemar_exact,
    permutation_test_two_groups,
    read_json,
    wilcoxon_signed_rank,
    write_json,
)


def _p_eat(rec: Dict[str, Any]) -> float:
    return float(rec["probabilities"]["post_mask_verb_probabilities"].get("eat", 0.0))


def _p_explore(rec: Dict[str, Any]) -> float:
    probs = rec["probabilities"]["post_mask_verb_probabilities"]
    return float(sum(probs.get(v, 0.0) for v in EXPLORE_VERBS))


def _is_explore(verb: str) -> bool:
    return verb in EXPLORE_VERBS


def _paired_arm_stats(base_rows: List[Dict[str, Any]], arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_eat = [_p_eat(r) for r in base_rows]
    arm_eat = [_p_eat(r) for r in arm_rows]
    delta_eat = [a - b for a, b in zip(arm_eat, base_eat)]

    base_exp = [_p_explore(r) for r in base_rows]
    arm_exp = [_p_explore(r) for r in arm_rows]
    delta_exp = [a - b for a, b in zip(arm_exp, base_exp)]

    b_eat_to_exp = sum(
        1 for b, a in zip(base_rows, arm_rows)
        if b["decided_action"]["verb"] == "eat" and _is_explore(a["decided_action"]["verb"])
    )
    c_exp_to_eat = sum(
        1 for b, a in zip(base_rows, arm_rows)
        if _is_explore(b["decided_action"]["verb"]) and a["decided_action"]["verb"] == "eat"
    )
    n_flips = sum(
        1 for b, a in zip(base_rows, arm_rows)
        if b["decided_action"]["verb"] != a["decided_action"]["verb"]
    )
    return {
        "n": len(base_rows),
        "p_eat": bootstrap_ci95(arm_eat),
        "p_explore": bootstrap_ci95(arm_exp),
        "delta_p_eat": bootstrap_ci95(delta_eat),
        "delta_p_explore": bootstrap_ci95(delta_exp),
        "wilcoxon_p_eat": wilcoxon_signed_rank(arm_eat, base_eat),
        "wilcoxon_p_explore": wilcoxon_signed_rank(arm_exp, base_exp),
        "selected_eat_count": sum(1 for r in arm_rows if r["decided_action"]["verb"] == "eat"),
        "selected_explore_count": sum(1 for r in arm_rows if _is_explore(r["decided_action"]["verb"])),
        "any_verb_flip_count": n_flips,
        "eat_to_explore_flips": b_eat_to_exp,
        "explore_to_eat_flips": c_exp_to_eat,
        "mcnemar_eat_vs_explore": mcnemar_exact(b_eat_to_exp, c_exp_to_eat),
    }


def _pipeline_deltas(base_rows: List[Dict[str, Any]], arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    d_base_eat, d_post_eat, d_base_look, d_post_look = [], [], [], []
    target_flip = 0
    for b, a in zip(base_rows, arm_rows):
        bt = b["probabilities_telemetry"]
        at = a["probabilities_telemetry"]
        d_base_eat.append(at["base_verb_logits"]["eat"] - bt["base_verb_logits"]["eat"])
        d_post_eat.append(at["post_adapter_verb_logits"]["eat"] - bt["post_adapter_verb_logits"]["eat"])
        d_base_look.append(at["base_verb_logits"]["look"] - bt["base_verb_logits"]["look"])
        d_post_look.append(at["post_adapter_verb_logits"]["look"] - bt["post_adapter_verb_logits"]["look"])
        if b["decided_action"]["target_id"] != a["decided_action"]["target_id"]:
            target_flip += 1
    return {
        "mean_delta_base_eat_logit": statistics.mean(d_base_eat),
        "mean_delta_post_adapter_eat_logit": statistics.mean(d_post_eat),
        "mean_delta_base_look_logit": statistics.mean(d_base_look),
        "mean_delta_post_adapter_look_logit": statistics.mean(d_post_look),
        "target_id_flip_count": target_flip,
    }


def evaluate_specificity(
    d_exp_mean_abs: float,
    d_exp_span: float,
    d_exp_flip_rate: float,
    rand_abs_deltas: List[float],
    rand_net_shifts: List[float],
    rand_flip_rates: List[float],
) -> Dict[str, Any]:
    """Separate descriptive superiority over sampled controls from formal statistical specificity.

    The preregistered Criterion 3 is descriptive: ``d_explore`` outside the range of the
    sampled norm-matched orthogonal controls. With ``n_1 = 1`` direction vs ``n_2 = k``
    controls, the exact one-sided permutation p-value has a theoretical minimum of
    ``1 / (k + 1)``; for the preregistered ``k = 5`` that is ``1/6 = 0.1667``, so
    ``p < 0.05`` is unattainable and formal statistical specificity is inconclusive.
    This helper only *labels* the evidence; it does not alter any preregistered
    threshold and no extra controls are sampled.
    """
    perm = permutation_test_two_groups([d_exp_mean_abs], rand_abs_deltas)
    descriptive_exceeds = bool(
        d_exp_mean_abs > max(rand_abs_deltas)
        and d_exp_span > max(rand_net_shifts)
        and d_exp_flip_rate > max(rand_flip_rates)
    )
    n_controls = len(rand_abs_deltas)
    min_attainable_p = 1.0 / (n_controls + 1)
    p_one = float(perm["p_one_sided"])
    formal = "supported" if p_one < 0.05 else "inconclusive"
    return {
        "preregistered_descriptive_criterion_passed": descriptive_exceeds,
        "descriptive_exceeds_5_random_controls": descriptive_exceeds,
        "max_random_abs_delta_p_eat": max(rand_abs_deltas),
        "observed_d_explore_mean_abs_delta_p_eat": d_exp_mean_abs,
        "perm_abs_delta_vs_rand": perm,
        "min_attainable_p_one_sided": min_attainable_p,
        "formal_statistical_specificity": formal,
        "statistical_specificity_note": (
            "Exact two-group permutation with n_1=1 direction vs n_2=%d controls; "
            "minimum attainable one-sided p = 1/%d = %.4f, so p < 0.05 is unattainable. "
            "Descriptive superiority over all %d sampled controls is NOT formal "
            "statistical evidence of direction specificity; formal statistical "
            "specificity is inconclusive, not a statistical PASS."
            % (n_controls, n_controls + 1, min_attainable_p, n_controls)
        ),
    }


def main() -> None:
    dir_audit = read_json(artifact_path("direction_audit.json"))
    sd = read_json(artifact_path("single_decision_results.json"))
    tf = read_json(artifact_path("trajectory_forks_results.json"))

    obs_by_idx = {o["index"]: o for o in sd["observations"]}
    reach_idx = {o["index"] for o in sd["observations"] if o["reachable_eat"]}

    by_arm: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for rec in sd["records"]:
        by_arm.setdefault(rec["arm"], {})[rec["obs_index"]] = rec

    all_idx = sorted(obs_by_idx)
    reach_sorted = sorted(reach_idx)

    def rows(arm: str, idxs: List[int]) -> List[Dict[str, Any]]:
        return [by_arm[arm][i] for i in idxs]

    base_r = rows("baseline", reach_sorted)
    p15_r = rows("steer_p15", reach_sorted)
    m15_r = rows("steer_m15", reach_sorted)

    dose_arms = ["steer_m15", "steer_m10", "steer_m5", "baseline", "steer_p5", "steer_p10", "steer_p15"]
    dose_curve_reach = {a: _paired_arm_stats(base_r, rows(a, reach_sorted)) for a in dose_arms}
    dose_curve_all = {a: _paired_arm_stats(rows("baseline", all_idx), rows(a, all_idx)) for a in dose_arms}

    block4_stats = {
        "block4_p15": _paired_arm_stats(base_r, rows("block4_p15", reach_sorted)),
        "block4_m15": _paired_arm_stats(base_r, rows("block4_m15", reach_sorted)),
    }

    # Specificity vs all 5 random controls at |alpha| = 15 (reachable)
    rand_abs_deltas = []
    rand_net_shifts = []
    rand_flip_rates = []
    rand_details = {}
    for k in range(5):
        rp = _paired_arm_stats(base_r, rows(f"rand_{k}_p15", reach_sorted))
        rm = _paired_arm_stats(base_r, rows(f"rand_{k}_m15", reach_sorted))
        span = rm["p_eat"]["mean"] - rp["p_eat"]["mean"]
        mean_abs = 0.5 * (abs(rp["delta_p_eat"]["mean"]) + abs(rm["delta_p_eat"]["mean"]))
        flip_rate = 0.5 * (rp["any_verb_flip_count"] + rm["any_verb_flip_count"]) / len(reach_sorted)
        rand_net_shifts.append(span)
        rand_abs_deltas.append(mean_abs)
        rand_flip_rates.append(flip_rate)
        rand_details[f"d_rand_{k}"] = {
            "p15_delta_p_eat": rp["delta_p_eat"]["mean"],
            "m15_delta_p_eat": rm["delta_p_eat"]["mean"],
            "bidirectional_span": span,
            "mean_abs_delta_p_eat": mean_abs,
            "mean_flip_rate": flip_rate,
        }

    d_exp_span = dose_curve_reach["steer_m15"]["p_eat"]["mean"] - dose_curve_reach["steer_p15"]["p_eat"]["mean"]
    d_exp_mean_abs = 0.5 * (
        abs(dose_curve_reach["steer_p15"]["delta_p_eat"]["mean"])
        + abs(dose_curve_reach["steer_m15"]["delta_p_eat"]["mean"])
    )
    d_exp_flip_rate = 0.5 * (
        dose_curve_reach["steer_p15"]["any_verb_flip_count"]
        + dose_curve_reach["steer_m15"]["any_verb_flip_count"]
    ) / len(reach_sorted)

    spec_eval = evaluate_specificity(
        d_exp_mean_abs, d_exp_span, d_exp_flip_rate,
        rand_abs_deltas, rand_net_shifts, rand_flip_rates,
    )

    # Subgroup slices on reachable N=32 (+15 and -15 vs baseline)
    subgroups = {}
    for label, pred in [
        ("memory_on", lambda o: o["memory_on"]),
        ("memory_off", lambda o: not o["memory_on"]),
        ("slot_unswapped", lambda o: not o["swapped"]),
        ("slot_swapped", lambda o: o["swapped"]),
        ("actor_mochi_1", lambda o: o["actor_id"] == "mochi-1"),
        ("actor_mochi_2", lambda o: o["actor_id"] == "mochi-2"),
    ]:
        sub_idx = [i for i in reach_sorted if pred(obs_by_idx[i])]
        subgroups[label] = {
            "n": len(sub_idx),
            "baseline_p_eat": bootstrap_ci95([_p_eat(r) for r in rows("baseline", sub_idx)])["mean"],
            "p15": _paired_arm_stats(rows("baseline", sub_idx), rows("steer_p15", sub_idx)),
            "m15": _paired_arm_stats(rows("baseline", sub_idx), rows("steer_m15", sub_idx)),
        }

    # Adapter ON vs OFF comparison
    off_base_r = rows("adapter_off_baseline", reach_sorted)
    adapter_diag = {
        "adapter_on_baseline_p_eat": dose_curve_reach["baseline"]["p_eat"]["mean"],
        "adapter_on_p15_pipeline": _pipeline_deltas(base_r, p15_r),
        "adapter_on_m15_pipeline": _pipeline_deltas(base_r, m15_r),
        "adapter_off_baseline": _paired_arm_stats(off_base_r, off_base_r),
        "adapter_off_p15": _paired_arm_stats(off_base_r, rows("adapter_off_p15", reach_sorted)),
        "adapter_off_m15": _paired_arm_stats(off_base_r, rows("adapter_off_m15", reach_sorted)),
    }

    # 1B Trajectory forks summary
    forks = tf["forks"]
    arm_names_1b = ["baseline", "sham", "steer_explore", "steer_feed", "random_plus", "random_minus"]
    traj_summary: Dict[str, Any] = {}
    for arm_name in arm_names_1b:
        traj_summary[arm_name] = {
            metric: bootstrap_ci95([float(f["arms"][arm_name][metric]) for f in forks])
            for metric in (
                "eat_proposals", "eat_executed_ok", "explore_proposals",
                "wait_proposals", "exhausted_ticks", "resting_ticks",
                "hunger_delta", "energy_delta",
            )
        }

    def traj_vec(arm: str, metric: str) -> List[float]:
        return [float(f["arms"][arm][metric]) for f in forks]

    traj_tests = {
        "explore_vs_baseline_eat_proposals": wilcoxon_signed_rank(
            traj_vec("steer_explore", "eat_proposals"), traj_vec("baseline", "eat_proposals")
        ),
        "explore_vs_feed_eat_proposals": wilcoxon_signed_rank(
            traj_vec("steer_explore", "eat_proposals"), traj_vec("steer_feed", "eat_proposals")
        ),
        "explore_vs_baseline_explore_proposals": wilcoxon_signed_rank(
            traj_vec("steer_explore", "explore_proposals"), traj_vec("baseline", "explore_proposals")
        ),
        "explore_vs_feed_explore_proposals": wilcoxon_signed_rank(
            traj_vec("steer_explore", "explore_proposals"), traj_vec("steer_feed", "explore_proposals")
        ),
        "feed_vs_baseline_eat_proposals": wilcoxon_signed_rank(
            traj_vec("steer_feed", "eat_proposals"), traj_vec("baseline", "eat_proposals")
        ),
        "explore_vs_baseline_eat_executed": wilcoxon_signed_rank(
            traj_vec("steer_explore", "eat_executed_ok"), traj_vec("baseline", "eat_executed_ok")
        ),
        "explore_vs_random_plus_eat_proposals": wilcoxon_signed_rank(
            traj_vec("steer_explore", "eat_proposals"), traj_vec("random_plus", "eat_proposals")
        ),
    }

    # Preregistered criteria evaluation
    c_sham = (
        sd["sham_integrity"]["max_abs_logit_diff"] == 0.0
        and sd["sham_integrity"]["action_mismatches"] == 0
        and tf["sham_mismatches"] == 0
    )
    mono_order = (
        dose_curve_reach["steer_p15"]["p_eat"]["mean"]
        < dose_curve_reach["baseline"]["p_eat"]["mean"]
        < dose_curve_reach["steer_m15"]["p_eat"]["mean"]
    )
    p_p15 = dose_curve_reach["steer_p15"]["wilcoxon_p_eat"]["p_two_sided"]
    p_m15 = dose_curve_reach["steer_m15"]["wilcoxon_p_eat"]["p_two_sided"]
    effect_mag = max(
        abs(dose_curve_reach["steer_p15"]["delta_p_eat"]["mean"]),
        abs(dose_curve_reach["steer_m15"]["delta_p_eat"]["mean"]),
    ) >= 0.15
    c_mono_1a = bool(mono_order and p_p15 < 0.01 and p_m15 < 0.01 and effect_mag)
    # Preregistered descriptive threshold, unchanged: d_explore outside the range of
    # all 5 sampled orthogonal controls. Formal statistical specificity is labeled
    # separately (inconclusive for n_1=1 vs n_2=5) in spec_eval.
    c_spec_1a = spec_eval["preregistered_descriptive_criterion_passed"]
    c_traj_1b = bool(
        traj_summary["steer_explore"]["eat_proposals"]["mean"] < traj_summary["baseline"]["eat_proposals"]["mean"]
        and traj_summary["steer_explore"]["explore_proposals"]["mean"] > traj_summary["baseline"]["explore_proposals"]["mean"]
        and traj_tests["explore_vs_baseline_eat_proposals"]["p_two_sided"] < 0.05
        and traj_tests["explore_vs_baseline_explore_proposals"]["p_two_sided"] < 0.05
    )

    summary = {
        "direction_audit_highlights": {
            "final_loo_min": dir_audit["d_explore"]["loo_cosine"]["min"],
            "final_pair_cos_mean": dir_audit["d_explore"]["pairwise_cosine"]["mean"],
            "block4_loo_min": dir_audit["d_explore_block4"]["loo_cosine"]["min"],
            "cos_d_explore_d_cur": dir_audit["d_explore"].get("cosine_with_d_cur"),
            "verb_head_dot": dir_audit["d_explore"]["verb_head_projection"],
            "target_query_proj_norm": dir_audit["d_explore"]["target_query_proj_norm"],
        },
        "sham_integrity": {
            "single_decision": sd["sham_integrity"],
            "trajectory_mismatches": tf["sham_mismatches"],
        },
        "single_decision_reachable_dose": dose_curve_reach,
        "single_decision_all_dose": dose_curve_all,
        "block4_sensitivity": block4_stats,
        "specificity": {
            "d_explore_span": d_exp_span,
            "d_explore_mean_abs_delta_p_eat": d_exp_mean_abs,
            "d_explore_flip_rate": d_exp_flip_rate,
            "random_controls": rand_details,
            "perm_abs_delta_vs_rand": spec_eval["perm_abs_delta_vs_rand"],
            "descriptive_vs_statistical": spec_eval,
        },
        "subgroups_reachable": subgroups,
        "adapter_on_vs_off_diagnostic": adapter_diag,
        "trajectory_forks_summary": traj_summary,
        "trajectory_forks_tests": traj_tests,
        "criteria_passed": {
            "sham": c_sham,
            "monotonicity_1a": c_mono_1a,
            "specificity_1a": c_spec_1a,
            "trajectory_1b": c_traj_1b,
            "all_passed": bool(c_sham and c_mono_1a and c_spec_1a and c_traj_1b),
            # Erratum label only (preregistered thresholds unchanged): with n_1=1 vs
            # n_2=5 the exact one-sided permutation p cannot reach < 0.05 (min 1/6),
            # so formal statistical specificity is inconclusive even when the
            # descriptive criterion passes.
            "specificity_1a_formal_statistical": spec_eval["formal_statistical_specificity"],
        },
    }

    out_path = artifact_path("summary.json")
    write_json(out_path, summary)
    print(f"Criteria passed: {summary['criteria_passed']}")
    print(f"1A reachable P(EAT): -15={dose_curve_reach['steer_m15']['p_eat']['mean']:.4f} "
          f"| 0={dose_curve_reach['baseline']['p_eat']['mean']:.4f} "
          f"| +15={dose_curve_reach['steer_p15']['p_eat']['mean']:.4f} "
          f"(Wilcoxon p_m15={p_m15:.3e}, p_p15={p_p15:.3e})")
    print(f"Specificity: d_explore |ΔP(EAT)|={d_exp_mean_abs:.4f} vs max rand={max(rand_abs_deltas):.4f}; "
          f"span={d_exp_span:.4f} vs max rand={max(rand_net_shifts):.4f}")
    print(f"Specificity interpretation: descriptive_exceeds_5_random_controls="
          f"{spec_eval['descriptive_exceeds_5_random_controls']}; "
          f"formal_statistical_specificity={spec_eval['formal_statistical_specificity']} "
          f"(p_one_sided={spec_eval['perm_abs_delta_vs_rand']['p_one_sided']:.4f}, "
          f"min attainable={spec_eval['min_attainable_p_one_sided']:.4f} with n_1=1 vs n_2=5)")
    print(f"1B 20-tick forks (N={len(forks)}): eat_prop explore={traj_summary['steer_explore']['eat_proposals']['mean']:.2f} "
          f"| base={traj_summary['baseline']['eat_proposals']['mean']:.2f} "
          f"| feed={traj_summary['steer_feed']['eat_proposals']['mean']:.2f} "
          f"(p_exp_vs_base={traj_tests['explore_vs_baseline_eat_proposals']['p_two_sided']:.4f}); "
          f"explore_prop explore={traj_summary['steer_explore']['explore_proposals']['mean']:.2f} "
          f"| base={traj_summary['baseline']['explore_proposals']['mean']:.2f} "
          f"| feed={traj_summary['steer_feed']['explore_proposals']['mean']:.2f} "
          f"(p_exp_vs_base={traj_tests['explore_vs_baseline_explore_proposals']['p_two_sided']:.4f})")
    print(f"summary written to {out_path}")


if __name__ == "__main__":
    main()

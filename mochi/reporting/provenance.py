"""Automated provenance verification between machine-readable results and report prose."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


class ProvenanceVerifier:
    """Verifies that human-readable Markdown reports remain bitwise consistent with JSON results."""

    @staticmethod
    def load_json(filepath: Path | str) -> Dict[str, Any]:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def verify_mvp_06a(
        report_path: Path | str = "research/milestones/mvp-0.6a-evaluation-repair.md",
        results_dir: Path | str = "research/results/mvp-0.6a",
    ) -> List[str]:
        """Validate headline metrics in MVP-0.6a report against JSON result files.

        Returns:
            List of verified headline claims.
        Raises:
            AssertionError if any headline metric is missing or numerically drifted.
        """
        report_text = Path(report_path).read_text(encoding="utf-8")
        res_dir = Path(results_dir)

        mlp = ProvenanceVerifier.load_json(res_dir / "mlp_repaired_metrics.json")
        childes = ProvenanceVerifier.load_json(res_dir / "childes_heavy_repaired_metrics.json")
        baseline = ProvenanceVerifier.load_json(res_dir / "baseline_repaired_metrics.json")
        closed_loop = ProvenanceVerifier.load_json(res_dir / "closed_loop_repaired.json")

        verified: List[str] = []

        # 1. Headline Offline Action Accuracies (Test Split)
        mlp_test_action = f"{mlp['splits']['test']['action_acc'] * 100:.2f}%"
        childes_test_action = f"{childes['splits']['test']['action_acc'] * 100:.2f}%"
        baseline_test_action = f"{baseline['splits']['test']['action_acc'] * 100:.2f}%"

        for name, val in [("MLP Test Action", mlp_test_action), 
                          ("Childes Test Action", childes_test_action), 
                          ("Baseline Test Action", baseline_test_action)]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}' in {report_path}"
            verified.append(f"{name}: {val}")

        # 2. Compositional & Counterfactual Action Accuracies
        mlp_comp_action = f"{mlp['splits']['compositional_test']['action_acc'] * 100:.2f}%"
        childes_comp_action = f"{childes['splits']['compositional_test']['action_acc'] * 100:.2f}%"
        baseline_comp_action = f"{baseline['splits']['compositional_test']['action_acc'] * 100:.2f}%"

        for name, val in [("MLP Comp Action", mlp_comp_action), 
                          ("Childes Comp Action", childes_comp_action), 
                          ("Baseline Comp Action", baseline_comp_action)]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}' in {report_path}"
            verified.append(f"{name}: {val}")

        # 3. Pointer Evaluation Metrics (Multi-Entity & Distractor)
        mlp_multi = f"{mlp['pointer_evaluation']['multi_entity_target_acc'] * 100:.2f}%"
        childes_multi = f"{childes['pointer_evaluation']['multi_entity_target_acc'] * 100:.2f}%"
        mlp_dist = f"{mlp['pointer_evaluation']['distractor_target_acc'] * 100:.2f}%"
        childes_dist = f"{childes['pointer_evaluation']['distractor_target_acc'] * 100:.2f}%"

        for name, val in [("MLP Multi-Entity Target", mlp_multi),
                          ("Childes Multi-Entity Target", childes_multi),
                          ("MLP Distractor Target", mlp_dist),
                          ("Childes Distractor Target", childes_dist)]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}' in {report_path}"
            verified.append(f"{name}: {val}")

        # 4. Graded Fatigue Sweep (F=0.95 argmax rates)
        mlp_fatigue_rate = f"{mlp['graded_body_sweeps']['fatigue_sweep']['sweep']['0.95']['wait_argmax_rate'] * 100:.2f}%"
        childes_fatigue_rate = f"{childes['graded_body_sweeps']['fatigue_sweep']['sweep']['0.95']['wait_argmax_rate'] * 100:.2f}%"
        baseline_fatigue_rate = f"{baseline['graded_body_sweeps']['fatigue_sweep']['sweep']['0.95']['wait_argmax_rate'] * 100:.2f}%"

        for name, val in [("MLP F=0.95 Wait Rate", mlp_fatigue_rate),
                          ("Childes F=0.95 Wait Rate", childes_fatigue_rate),
                          ("Baseline F=0.95 Wait Rate", baseline_fatigue_rate)]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}' in {report_path}"
            verified.append(f"{name}: {val}")

        # 5. Closed-Loop Metrics (Teacher Exploratory)
        teacher_cl = closed_loop["teacher_exploratory"]
        teacher_r_ep = f"{teacher_cl['avg_reward_per_episode']:.2f}"
        teacher_mem_written = str(teacher_cl["total_memories_written"])
        teacher_surv = f"{teacher_cl['survival_rate']:.2f}"

        assert teacher_r_ep in report_text, f"Provenance mismatch for Teacher Closed-Loop Reward: expected '{teacher_r_ep}'"
        assert teacher_mem_written in report_text, f"Provenance mismatch for Teacher Closed-Loop Memories Written: expected '{teacher_mem_written}'"
        assert teacher_surv in report_text, f"Provenance mismatch for Teacher Closed-Loop Survival: expected '{teacher_surv}'"
        verified.append(f"Teacher Closed-Loop Reward/Ep: {teacher_r_ep}")
        verified.append(f"Teacher Closed-Loop Memories Written: {teacher_mem_written}")

        return verified

    @staticmethod
    def verify_mvp_07(
        report_path: Path | str = "research/milestones/mvp-0.7-online-experience.md",
        results_dir: Path | str = "research/results/mvp-0.7",
    ) -> List[str]:
        """Validate headline metrics in MVP-0.7 report against JSON result files.

        Returns:
            List of verified headline claims.
        Raises:
            AssertionError if any headline metric is missing or numerically drifted.
        """
        report_text = Path(report_path).read_text(encoding="utf-8")
        res_dir = Path(results_dir)

        mlp = ProvenanceVerifier.load_json(res_dir / "mlp_final_metrics.json")
        childes = ProvenanceVerifier.load_json(res_dir / "childes_final_metrics.json")
        baseline = ProvenanceVerifier.load_json(res_dir / "baseline_final_metrics.json")
        random_ctrl = ProvenanceVerifier.load_json(res_dir / "random_control_metrics.json")
        closed_loop = ProvenanceVerifier.load_json(res_dir / "closed_loop_comparison.json")

        verified: List[str] = []

        # 1. Final Test Action Accuracies
        mlp_test = f"{mlp['splits']['test']['action_acc'] * 100:.2f}%"
        childes_test = f"{childes['splits']['test']['action_acc'] * 100:.2f}%"
        baseline_test = f"{baseline['splits']['test']['action_acc'] * 100:.2f}%"
        rand_test = f"{random_ctrl['splits']['test']['action_acc'] * 100:.2f}%"

        for name, val in [
            ("MLP Online Test Action", mlp_test),
            ("Childes Online Test Action", childes_test),
            ("Baseline Online Test Action", baseline_test),
            ("Random Control Test Action", rand_test),
        ]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}' in {report_path}"
            verified.append(f"{name}: {val}")

        # 2. Compositional & Counterfactual Action Accuracies
        for model_name, m_dict in [("MLP", mlp), ("Childes", childes), ("Baseline", baseline), ("Random Control", random_ctrl)]:
            comp_val = f"{m_dict['splits']['compositional_test']['action_acc'] * 100:.2f}%"
            cf_val = f"{m_dict['splits']['counterfactual_test']['action_acc'] * 100:.2f}%"
            assert comp_val in report_text, f"Provenance mismatch for {model_name} Comp: expected '{comp_val}'"
            assert cf_val in report_text, f"Provenance mismatch for {model_name} CF: expected '{cf_val}'"
            verified.append(f"{model_name} Comp Action: {comp_val}")
            verified.append(f"{model_name} CF Action: {cf_val}")

        # 3. Pointer Multi-Entity Accuracies
        childes_multi = f"{childes['pointer_evaluation']['multi_entity_target_acc'] * 100:.2f}%"
        assert childes_multi in report_text, f"Provenance mismatch for Childes Multi-Entity Target: expected '{childes_multi}'"
        verified.append(f"Childes Multi-Entity Target: {childes_multi}")

        # 4. Closed-Loop Metrics
        cl_childes = closed_loop["childes_final"]
        childes_surv = f"{cl_childes['survival_rate']:.2f}"
        assert childes_surv in report_text, f"Provenance mismatch for Childes Closed-Loop Survival: expected '{childes_surv}'"
        verified.append(f"Childes Closed-Loop Survival: {childes_surv}")

        # Bind each changed metric to its model column, not to a number
        # occurring somewhere else in the report.
        model_keys = ["mlp_final", "childes_final", "baseline_final", "random_control", "teacher"]
        headers = [line for line in report_text.splitlines() if line.startswith("| Metric | Round 0")]
        assert len(headers) == 1, "Provenance mismatch: missing or duplicate closed-loop header"
        header_cells = [cell.strip() for cell in headers[0].split("|")[1:-1]]
        assert header_cells[2:] == ["MLP Final", "Childes-Heavy Final", "Baseline Final", "Random Control", "Teacher (Oracle)"], \
            "Provenance mismatch: closed-loop model columns changed"
        for label, field, format_value in (
            ("CPU Decision Latency", "avg_cpu_decision_latency_ms", lambda value: f"{value:.2f} ms"),
            ("Causal Memory Use Count (aggregate steps)", "causal_memory_use_count", str),
        ):
            rows = [line for line in report_text.splitlines() if line.startswith(f"| **{label}** |")]
            assert len(rows) == 1, f"Provenance mismatch: missing or duplicate {label} row"
            cells = [cell.strip().replace("**", "") for cell in rows[0].split("|")[1:-1]]
            assert len(cells) == len(header_cells), f"Provenance mismatch: malformed {label} row"
            for column, key in enumerate(model_keys, start=2):
                expected = format_value(closed_loop[key][field])
                assert cells[column] == expected, \
                    f"Provenance mismatch for {key} {label}: expected {expected!r}, found {cells[column]!r}"
                verified.append(f"{key} {label}: {expected}")
        baseline_count = closed_loop["baseline_final"]["causal_memory_use_count"]
        assert f"baseline's aggregate directional steps ({baseline_count})" in report_text, \
            "Provenance mismatch: baseline aggregate count in explanatory footnote"

        return verified

    @staticmethod
    def verify_mvp_07a(
        report_path: Path | str = "research/milestones/mvp-0.7a-learned-mochling.md",
        results_dir: Path | str = "research/results/mvp-0.7a",
    ) -> List[str]:
        """Validate headline metrics in MVP-0.7a report against JSON result files.

        Returns:
            List of verified headline claims.
        Raises:
            AssertionError if any headline metric is missing or numerically drifted.
        """
        report_text = Path(report_path).read_text(encoding="utf-8")
        res_dir = Path(results_dir)

        trace = ProvenanceVerifier.load_json(res_dir / "learned_mochling_trace.json")
        summary = ProvenanceVerifier.load_json(res_dir / "mvp_07a_summary.json")
        rand_agg = ProvenanceVerifier.load_json(res_dir / "random_control_aggregate_metrics.json")
        cl = ProvenanceVerifier.load_json(res_dir / "closed_loop_comparison.json")

        verified: List[str] = []

        # 1. Controller Identity Invariant
        ctrl_type = trace["metadata"]["controller_type"]
        assert ctrl_type == "MochiCausalBrain"
        assert ctrl_type in report_text, f"Provenance mismatch for Controller Type: {ctrl_type}"
        verified.append(f"Controller Type: {ctrl_type}")

        # 2. Holdout Test Accuracies
        ch_test = f"{summary['holdouts']['childes']['splits']['test']['action_acc'] * 100:.2f}%"
        assert ch_test in report_text, f"Provenance mismatch for Childes Test Action: {ch_test}"
        verified.append(f"Childes Test Action: {ch_test}")

        # 3. Fair Random Control Aggregate Accuracies
        rand_test = f"{rand_agg['test_action_acc_mean'] * 100:.2f}%"
        assert rand_test in report_text, f"Provenance mismatch for Random Control Mean Test Action: {rand_test}"
        verified.append(f"Random Control Mean Test Action: {rand_test}")

        # 4. Closed-Loop Metrics
        cl_ch = cl["childes"]
        ch_homeo = f"{cl_ch['homeostatic_success_rate']:.2f}"
        assert ch_homeo in report_text, f"Provenance mismatch for Childes Homeostatic Success Rate: {ch_homeo}"
        verified.append(f"Childes Homeostatic Success Rate: {ch_homeo}")

        return verified

    @staticmethod
    def verify_mvp_07b(
        report_path: Path | str = "research/milestones/mvp-0.7b-working-state-exploration.md",
        results_dir: Path | str = "research/results/mvp-0.7b",
    ) -> List[str]:
        """Validate headline metrics in MVP-0.7b report against JSON result files.

        Returns:
            List of verified headline claims.
        Raises:
            AssertionError if any headline metric is missing or numerically drifted.
        """
        report_text = Path(report_path).read_text(encoding="utf-8")
        res_dir = Path(results_dir)

        trace = ProvenanceVerifier.load_json(res_dir / "learned_mochling_trace.json")
        childes = ProvenanceVerifier.load_json(res_dir / "childes_metrics.json")
        baseline = ProvenanceVerifier.load_json(res_dir / "baseline_metrics.json")
        mlp = ProvenanceVerifier.load_json(res_dir / "simple_mlp_metrics.json")
        cl = ProvenanceVerifier.load_json(res_dir / "closed_loop_comparison.json")

        verified: List[str] = []

        # 1. Controller Identity & Gate Passed
        ctrl_type = trace["metadata"]["controller_type"]
        assert ctrl_type == "MochiCausalBrain"
        assert ctrl_type in report_text, f"Provenance mismatch for Controller Type: {ctrl_type}"
        verified.append(f"Controller Type: {ctrl_type}")

        gate_status = "PASSED" if trace["gate_passed"] else "FAILED"
        assert gate_status in report_text, f"Provenance mismatch for Gate Status: {gate_status}"
        verified.append(f"Gate Status: {gate_status}")

        # 2. Holdout Test Action Accuracies
        ch_test = f"{childes['splits']['test']['action_acc'] * 100:.2f}%"
        b_test = f"{baseline['splits']['test']['action_acc'] * 100:.2f}%"
        mlp_test = f"{mlp['splits']['test']['action_acc'] * 100:.2f}%"

        for name, val in [("Childes Test Action", ch_test), ("Baseline Test Action", b_test), ("MLP Test Action", mlp_test)]:
            assert val in report_text, f"Provenance mismatch for {name}: expected '{val}'"
            verified.append(f"{name}: {val}")

        # 3. Pointer Evaluation Multi-Entity
        ch_multi = f"{childes['pointer_evaluation']['multi_entity_target_acc'] * 100:.2f}%"
        assert ch_multi in report_text, f"Provenance mismatch for Childes Multi-Entity Target: {ch_multi}"
        verified.append(f"Childes Multi-Entity Target: {ch_multi}")

        # 4. Closed-Loop Metrics
        cl_ch = cl["childes"]
        ch_explore = f"{cl_ch['exploratory_competence_rate']:.2f}"
        assert ch_explore in report_text, f"Provenance mismatch for Childes Exploratory Competence: {ch_explore}"
        verified.append(f"Childes Exploratory Competence Rate: {ch_explore}")

        ch_mem_reuse = f"{cl_ch['memory_reuse_rate']:.2f}"
        assert ch_mem_reuse in report_text, f"Provenance mismatch for Childes Memory Reuse Rate: {ch_mem_reuse}"
        verified.append(f"Childes Memory Reuse Rate: {ch_mem_reuse}")

        return verified

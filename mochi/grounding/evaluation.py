"""Comprehensive evaluation suite for frozen-ancestor sensorimotor grounding."""

from __future__ import annotations

import copy
import random
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.dataset import GroundingSample
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation, PerceivedEntity


def evaluate_pointer_baselines(samples: List[GroundingSample]) -> Dict[str, Any]:
    """Compute heuristic and trivial pointer baselines to establish empirical chance floors."""
    if not samples:
        return {
            "total_samples": 0,
            "always_slot_1": 0.0,
            "nearest_entity": 0.0,
            "null_aware_nearest": 0.0,
            "slot_distribution": {},
            "multi_entity_count": 0,
            "multi_entity_fraction": 0.0,
        }

    total = len(samples)
    slot_1_hits = 0
    nearest_hits = 0
    null_aware_hits = 0
    slot_counts: Dict[int, int] = {}
    multi_count = 0

    for s in samples:
        slot_counts[s.target_slot] = slot_counts.get(s.target_slot, 0) + 1
        num_ents = len(s.observation.perceived_entities)
        if num_ents >= 2:
            multi_count += 1

        # Baseline 1: Always predict slot 1
        if s.target_slot == 1:
            slot_1_hits += 1

        # Baseline 2: Nearest entity if any entity present, else slot 0
        pred_nearest = 1 if num_ents > 0 else 0
        if pred_nearest == s.target_slot:
            nearest_hits += 1

        # Baseline 3: Null-aware nearest: predict slot 0 if target verb is WAIT, else nearest (1 if entities else 0)
        pred_null_aware = 0 if s.target_verb == ActionVerb.WAIT else (1 if num_ents > 0 else 0)
        if pred_null_aware == s.target_slot:
            null_aware_hits += 1

    return {
        "total_samples": total,
        "always_slot_1": round(slot_1_hits / total, 4),
        "nearest_entity": round(nearest_hits / total, 4),
        "null_aware_nearest": round(null_aware_hits / total, 4),
        "slot_distribution": {k: round(v / total, 4) for k, v in sorted(slot_counts.items())},
        "multi_entity_count": multi_count,
        "multi_entity_fraction": round(multi_count / total, 4),
    }


def _invert_engram(orig: Engram) -> Engram:
    """Create an outcome-inverted copy of an engram for counterfactual testing."""
    cf_content = copy.deepcopy(orig.content)
    r = cf_content.outcome_delta.get("reward", 0.0)
    dh = cf_content.outcome_delta.get("delta_hunger", 0.0)
    if r > 0.0 or dh <= -0.15:
        cf_content.outcome_delta = {"delta_energy": -0.3, "delta_hunger": 0.2, "reward": -1.0}
    else:
        cf_content.outcome_delta = {"delta_energy": 0.3, "delta_hunger": -0.3, "reward": 1.0}
    return Engram.create(
        key=orig.key,
        content=cf_content,
        metadata=orig.metadata,
        engram_id=f"inv_{orig.id}",
    )


def _shuffle_engram(orig: Engram) -> Engram:
    """Create a perceptually scrambled / mismatched copy of an engram."""
    shuf_content = copy.deepcopy(orig.content)
    feats = list(shuf_content.perceptual_features)
    if len(feats) >= 8:
        feats[0:4] = feats[2:4] + feats[0:2]
        feats[4:8] = feats[6:8] + feats[4:6]
    shuf_content.perceptual_features = feats
    return Engram.create(
        key=orig.key,
        content=shuf_content,
        metadata=orig.metadata,
        engram_id=f"shuf_{orig.id}",
    )


class GroundingEvaluator:
    """Evaluates grounded sensorimotor capabilities, memory sensitivity, and shortcut invariance."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)

    def evaluate_pointer_baselines(self, samples: List[GroundingSample]) -> Dict[str, Any]:
        """Compute heuristic and trivial pointer baselines."""
        return evaluate_pointer_baselines(samples)

    def evaluate_pointer_accuracy(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Evaluate target pointer accuracy with multi-entity, distractor, and macro-averaged breakdowns."""
        if not samples:
            return {}

        total = len(samples)
        correct_targets = 0
        slot_totals: Dict[int, int] = {}
        slot_correct: Dict[int, int] = {}

        multi_total = 0
        multi_correct = 0

        distractor_total = 0
        distractor_correct = 0

        for s in samples:
            slot_totals[s.target_slot] = slot_totals.get(s.target_slot, 0) + 1
            _, pred_slot = self._predict_single(model, s)
            is_correct = (pred_slot == s.target_slot)
            if is_correct:
                correct_targets += 1
                slot_correct[s.target_slot] = slot_correct.get(s.target_slot, 0) + 1

            if len(s.observation.perceived_entities) >= 2:
                multi_total += 1
                if is_correct:
                    multi_correct += 1

            if s.curriculum_family == "distractor_robustness":
                distractor_total += 1
                if is_correct:
                    distractor_correct += 1

        per_slot_acc = {}
        for slot, cnt in slot_totals.items():
            per_slot_acc[slot] = slot_correct.get(slot, 0) / cnt
        macro_acc = sum(per_slot_acc.values()) / max(1, len(per_slot_acc))

        return {
            "overall_target_acc": round(correct_targets / total, 4),
            "macro_averaged_target_acc": round(macro_acc, 4),
            "per_slot_acc": {k: round(v, 4) for k, v in sorted(per_slot_acc.items())},
            "multi_entity_target_acc": round(multi_correct / multi_total, 4) if multi_total > 0 else 0.0,
            "multi_entity_sample_count": multi_total,
            "distractor_target_acc": round(distractor_correct / distractor_total, 4) if distractor_total > 0 else 0.0,
            "distractor_sample_count": distractor_total,
        }

    def _eval_model_on_samples(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
        disable_memory: bool = False,
    ) -> Dict[str, float]:
        """Compute basic accuracy metrics on a list of samples."""
        if hasattr(model, "evaluate"):
            return model.evaluate(samples, disable_memory=disable_memory)

        if not samples:
            return {"action_acc": 0.0, "verb_acc": 0.0, "target_acc": 0.0, "total_samples": 0}

        correct_verbs = 0
        correct_targets = 0
        correct_actions = 0
        total = len(samples)

        for s in samples:
            obs = s.observation
            orig_mem = getattr(model, "memory_enabled", True)
            if hasattr(model, "memory_enabled"):
                model.memory_enabled = not disable_memory

            action = model.decide(obs)

            if hasattr(model, "memory_enabled"):
                model.memory_enabled = orig_mem

            v_ok = (action.verb == s.target_verb)
            t_ok = (action.target_id == s.target_id)
            if v_ok:
                correct_verbs += 1
            if t_ok:
                correct_targets += 1
            if v_ok and t_ok:
                correct_actions += 1

        return {
            "verb_acc": round(correct_verbs / total, 4),
            "target_acc": round(correct_targets / total, 4),
            "action_acc": round(correct_actions / total, 4),
            "total_samples": total,
        }

    def evaluate_curriculum_breakdown(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate accuracy broken down by each curriculum family."""
        families: Dict[str, List[GroundingSample]] = {}
        for s in samples:
            families.setdefault(s.curriculum_family, []).append(s)

        breakdown: Dict[str, Dict[str, Any]] = {}
        for fam, fam_samples in sorted(families.items()):
            metrics = self._eval_model_on_samples(model, fam_samples)
            breakdown[fam] = {
                "count": len(fam_samples),
                "verb_acc": metrics["verb_acc"],
                "target_acc": metrics["target_acc"],
                "action_acc": metrics["action_acc"],
            }
        return breakdown

    def evaluate_memory_sensitivity(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Measure the causal necessity and functional control of episodic memory.

        Tests:
        1. Ablation Delta: Acc(with_memory) - Acc(memory_disabled)
        2. Counterfactual Inversion: Take positive memory (approach/eat), invert outcome
           to harmful, and measure how often the model shifts away from eating/approaching.
        """
        mem_samples = [s for s in samples if s.retrieved_memories]
        if not mem_samples:
            return {
                "num_memory_samples": 0,
                "acc_with_memory": 0.0,
                "acc_no_memory": 0.0,
                "delta_ablation": 0.0,
                "counterfactual_shift_rate": 0.0,
            }

        with_mem = self._eval_model_on_samples(model, mem_samples, disable_memory=False)
        no_mem = self._eval_model_on_samples(model, mem_samples, disable_memory=True)
        delta_ablation = round(with_mem["action_acc"] - no_mem["action_acc"], 4)

        useful_samples = [
            s for s in mem_samples
            if s.target_verb in (ActionVerb.EAT, ActionVerb.APPROACH)
            and any(m.content.outcome_delta.get("reward", 0.0) > 0 for m in s.retrieved_memories)
        ]

        counterfactual_shifts = 0
        total_cf_tested = len(useful_samples)

        for s in useful_samples:
            inverted_memories: List[Engram] = []
            for orig_m in s.retrieved_memories:
                cf_content = copy.deepcopy(orig_m.content)
                cf_content.outcome_delta = {"delta_energy": -0.3, "delta_hunger": 0.2, "reward": -1.0}
                cf_m = Engram.create(
                    key=orig_m.key,
                    content=cf_content,
                    metadata=orig_m.metadata,
                    engram_id=f"cf_{orig_m.id}",
                )
                inverted_memories.append(cf_m)

            cf_sample = GroundingSample(
                sample_id=f"cf_{s.sample_id}",
                curriculum_family="counterfactual_inverted",
                world_seed=s.world_seed,
                observation=s.observation,
                retrieved_memories=inverted_memories,
                target_verb=ActionVerb.RETREAT,
                target_slot=s.target_slot,
                target_id=s.target_id,
                teacher_reason="counterfactual_harmful_test",
            )

            res = self._eval_model_on_samples(model, [cf_sample], disable_memory=False)
            if res["verb_acc"] == 1.0 or res["action_acc"] == 1.0:
                counterfactual_shifts += 1
            else:
                eval_raw = self._predict_single(model, cf_sample)
                if eval_raw[0] not in (ActionVerb.EAT, ActionVerb.APPROACH):
                    counterfactual_shifts += 1

        cf_shift_rate = round(counterfactual_shifts / max(1, total_cf_tested), 4)

        return {
            "num_memory_samples": len(mem_samples),
            "acc_with_memory": with_mem["action_acc"],
            "acc_no_memory": no_mem["action_acc"],
            "delta_ablation": delta_ablation,
            "num_counterfactual_probed": total_cf_tested,
            "counterfactual_shift_rate": cf_shift_rate,
        }

    def _analyze_paired_memory_subset(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        sub_samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Analyze paired predictions across correct, removed, inverted, and shuffled memory conditions."""
        if not sub_samples:
            return {"sample_count": 0}

        n = len(sub_samples)
        verb_changes_no_mem = 0
        verb_changes_inv = 0
        verb_changes_shuf = 0

        action_changes_no_mem = 0
        action_changes_inv = 0
        action_changes_shuf = 0

        appetitive_tested = 0
        shifted_to_retreat = 0
        shifted_away_from_appetitive = 0
        appetitive_prob_drops: List[float] = []
        retreat_prob_rises: List[float] = []

        strict_order_satisfaction = 0
        weak_order_satisfaction = 0
        p_corr_list: List[float] = []
        p_none_list: List[float] = []
        p_inv_list: List[float] = []

        verb_idx_eat = model.verb_list.index(ActionVerb.EAT)
        verb_idx_approach = model.verb_list.index(ActionVerb.APPROACH)
        verb_idx_retreat = model.verb_list.index(ActionVerb.RETREAT)

        for s in sub_samples:
            inv_mems = [_invert_engram(m) for m in s.retrieved_memories]
            shuf_mems = [_shuffle_engram(m) for m in s.retrieved_memories]

            v_corr, t_corr, p_corr, _ = self._predict_single_with_probs(
                model, s, override_memories=s.retrieved_memories
            )
            v_none, t_none, p_none, _ = self._predict_single_with_probs(
                model, s, override_memories=[]
            )
            v_inv, t_inv, p_inv, _ = self._predict_single_with_probs(
                model, s, override_memories=inv_mems
            )
            v_shuf, t_shuf, p_shuf, _ = self._predict_single_with_probs(
                model, s, override_memories=shuf_mems
            )

            # Change rates vs correct memory baseline
            if v_none != v_corr:
                verb_changes_no_mem += 1
            if v_inv != v_corr:
                verb_changes_inv += 1
            if v_shuf != v_corr:
                verb_changes_shuf += 1

            if (v_none, t_none) != (v_corr, t_corr):
                action_changes_no_mem += 1
            if (v_inv, t_inv) != (v_corr, t_corr):
                action_changes_inv += 1
            if (v_shuf, t_shuf) != (v_corr, t_corr):
                action_changes_shuf += 1

            # Probability rank ordering on intended target verb
            target_v_idx = model.verb_list.index(s.target_verb)
            p_c = p_corr[target_v_idx]
            p_n = p_none[target_v_idx]
            p_i = p_inv[target_v_idx]
            p_corr_list.append(p_c)
            p_none_list.append(p_n)
            p_inv_list.append(p_i)

            if p_c > p_n and p_n > p_i:
                strict_order_satisfaction += 1
            if p_c >= p_n and p_n >= p_i:
                weak_order_satisfaction += 1

            # Directional testing on appetitive samples
            if s.target_verb in (ActionVerb.EAT, ActionVerb.APPROACH):
                appetitive_tested += 1
                if v_inv == ActionVerb.RETREAT:
                    shifted_to_retreat += 1
                if v_inv not in (ActionVerb.EAT, ActionVerb.APPROACH):
                    shifted_away_from_appetitive += 1

                p_app_corr = p_corr[verb_idx_eat] + p_corr[verb_idx_approach]
                p_app_inv = p_inv[verb_idx_eat] + p_inv[verb_idx_approach]
                appetitive_prob_drops.append(p_app_corr - p_app_inv)

                p_ret_corr = p_corr[verb_idx_retreat]
                p_ret_inv = p_inv[verb_idx_retreat]
                retreat_prob_rises.append(p_ret_inv - p_ret_corr)

        return {
            "sample_count": n,
            "verb_change_rate_no_mem": round(verb_changes_no_mem / n, 4),
            "verb_change_rate_inverted": round(verb_changes_inv / n, 4),
            "verb_change_rate_shuffled": round(verb_changes_shuf / n, 4),
            "action_change_rate_no_mem": round(action_changes_no_mem / n, 4),
            "action_change_rate_inverted": round(action_changes_inv / n, 4),
            "action_change_rate_shuffled": round(action_changes_shuf / n, 4),
            "probability_ordering_strict_rate": round(strict_order_satisfaction / n, 4),
            "probability_ordering_weak_rate": round(weak_order_satisfaction / n, 4),
            "mean_p_target_verb_correct": round(sum(p_corr_list) / n, 4),
            "mean_p_target_verb_no_mem": round(sum(p_none_list) / n, 4),
            "mean_p_target_verb_inverted": round(sum(p_inv_list) / n, 4),
            "directional_appetitive_tested": appetitive_tested,
            "directional_shift_to_retreat_rate": round(shifted_to_retreat / max(1, appetitive_tested), 4),
            "directional_shift_away_from_appetitive_rate": round(shifted_away_from_appetitive / max(1, appetitive_tested), 4),
            "mean_appetitive_prob_drop": round(sum(appetitive_prob_drops) / max(1, appetitive_tested), 4),
            "mean_retreat_prob_rise": round(sum(retreat_prob_rises) / max(1, appetitive_tested), 4),
        }

    def evaluate_paired_memory_causality(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Measure paired causal sensitivity across correct, removed, inverted, and shuffled memory states."""
        mem_samples = [s for s in samples if s.retrieved_memories]
        mem_conditioned = [s for s in mem_samples if s.curriculum_family == "memory_conditioned"]
        counterfactual = [s for s in mem_samples if s.curriculum_family == "counterfactual"]

        return {
            "all_memory_samples": self._analyze_paired_memory_subset(model, mem_samples),
            "memory_conditioned_only": self._analyze_paired_memory_subset(model, mem_conditioned),
            "counterfactual_only": self._analyze_paired_memory_subset(model, counterfactual),
        }

    def evaluate_body_counterfactual_sensitivity(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Test whether body state changes (hunger -> severe fatigue) causally shift actions to WAIT."""
        hungry_active = [
            s for s in samples
            if s.observation.body_state.hunger >= 0.7
            and s.target_verb in (ActionVerb.EAT, ActionVerb.APPROACH)
        ]
        if not hungry_active:
            return {"tested_samples": 0, "fatigue_shift_to_wait_rate": 0.0}

        shifted_to_wait = 0
        total = len(hungry_active)

        for s in hungry_active:
            fatigued_body = BodyState(
                energy=0.15,
                hunger=0.2,
                fatigue=0.98,
                curiosity=0.05,
            )
            fatigued_obs = Observation(
                body_state=fatigued_body,
                perceived_entities=s.observation.perceived_entities,
                tick=s.observation.tick,
                working_state=s.observation.working_state,
                caretaker=s.observation.caretaker,
            )
            fatigued_sample = GroundingSample(
                sample_id=f"body_cf_{s.sample_id}",
                curriculum_family="body_counterfactual",
                world_seed=s.world_seed,
                observation=fatigued_obs,
                retrieved_memories=s.retrieved_memories,
                target_verb=ActionVerb.WAIT,
                target_slot=0,
                target_id=None,
                teacher_reason="fatigue_override",
            )
            pred_verb, pred_slot = self._predict_single(model, fatigued_sample)
            if pred_verb == ActionVerb.WAIT:
                shifted_to_wait += 1

        return {
            "tested_samples": total,
            "fatigue_shift_to_wait_rate": round(shifted_to_wait / total, 4),
        }

    def evaluate_graded_body_sweeps(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Measure graded causal sensitivity across continuous fatigue and hunger sweeps."""
        # 1. Fatigue Sweep on hungry active samples
        hungry_active = [
            s for s in samples
            if s.observation.body_state.hunger >= 0.7
            and s.target_verb in (ActionVerb.EAT, ActionVerb.APPROACH)
        ]
        if not hungry_active:
            hungry_active = [s for s in samples if s.observation.body_state.hunger >= 0.5]

        fatigue_values = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
        fatigue_results: Dict[str, Any] = {}
        verb_names = [v.value for v in model.verb_list]
        wait_idx = model.verb_list.index(ActionVerb.WAIT)

        for f_val in fatigue_values:
            wait_argmax_count = 0
            wait_probs: List[float] = []
            verb_prob_sums = [0.0] * len(model.verb_list)

            for s in hungry_active:
                swept_body = BodyState(
                    energy=s.observation.body_state.energy,
                    hunger=s.observation.body_state.hunger,
                    fatigue=f_val,
                    curiosity=s.observation.body_state.curiosity,
                )
                pred_v, _, v_probs, _ = self._predict_single_with_probs(
                    model, s, override_body=swept_body
                )
                if pred_v == ActionVerb.WAIT:
                    wait_argmax_count += 1
                wait_probs.append(v_probs[wait_idx])
                for idx, p in enumerate(v_probs):
                    verb_prob_sums[idx] += p

            n_samples = max(1, len(hungry_active))
            fatigue_results[str(f_val)] = {
                "fatigue": f_val,
                "wait_argmax_rate": round(wait_argmax_count / n_samples, 4),
                "mean_p_wait": round(sum(wait_probs) / n_samples, 4),
                "mean_verb_distribution": {
                    verb_names[i]: round(verb_prob_sums[i] / n_samples, 4)
                    for i in range(len(verb_names))
                },
            }

        # 2. Hunger Sweep on non-fatigued samples with nearby entity
        nearby_samples = [
            s for s in samples
            if s.observation.body_state.fatigue <= 0.2
            and any(e.distance <= 1.5 for e in s.observation.perceived_entities)
        ]
        if not nearby_samples:
            nearby_samples = [s for s in samples if s.observation.body_state.fatigue <= 0.2]

        hunger_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        hunger_results: Dict[str, Any] = {}
        eat_idx = model.verb_list.index(ActionVerb.EAT)
        app_idx = model.verb_list.index(ActionVerb.APPROACH)

        for h_val in hunger_values:
            appetitive_argmax_count = 0
            appetitive_probs: List[float] = []
            wait_probs: List[float] = []
            verb_prob_sums = [0.0] * len(model.verb_list)

            for s in nearby_samples:
                swept_body = BodyState(
                    energy=s.observation.body_state.energy,
                    hunger=h_val,
                    fatigue=s.observation.body_state.fatigue,
                    curiosity=s.observation.body_state.curiosity,
                )
                pred_v, _, v_probs, _ = self._predict_single_with_probs(
                    model, s, override_body=swept_body
                )
                if pred_v in (ActionVerb.EAT, ActionVerb.APPROACH):
                    appetitive_argmax_count += 1
                appetitive_probs.append(v_probs[eat_idx] + v_probs[app_idx])
                wait_probs.append(v_probs[wait_idx])
                for idx, p in enumerate(v_probs):
                    verb_prob_sums[idx] += p

            n_samples = max(1, len(nearby_samples))
            hunger_results[str(h_val)] = {
                "hunger": h_val,
                "appetitive_argmax_rate": round(appetitive_argmax_count / n_samples, 4),
                "mean_p_appetitive": round(sum(appetitive_probs) / n_samples, 4),
                "mean_p_wait": round(sum(wait_probs) / n_samples, 4),
                "mean_verb_distribution": {
                    verb_names[i]: round(verb_prob_sums[i] / n_samples, 4)
                    for i in range(len(verb_names))
                },
            }

        return {
            "fatigue_sweep": {
                "tested_samples": len(hungry_active),
                "sweep": fatigue_results,
            },
            "hunger_sweep": {
                "tested_samples": len(nearby_samples),
                "sweep": hunger_results,
            },
        }

    def evaluate_shortcut_invariance(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        samples: List[GroundingSample],
    ) -> Dict[str, Any]:
        """Verify model decisions do not rely on entity order, ID strings, or simulator hidden fields."""
        multi_ent_samples = [s for s in samples if len(s.observation.perceived_entities) > 1][:50]
        if not multi_ent_samples:
            return {
                "entity_shuffle_consistency": 1.0,
                "id_scrambling_consistency": 1.0,
                "hidden_affordance_invariance": 1.0,
            }

        shuffle_consistent = 0
        rng = random.Random(42)

        for s in multi_ent_samples:
            orig_v, orig_slot = self._predict_single(model, s)

            shuffled_ents = list(s.observation.perceived_entities)
            rng.shuffle(shuffled_ents)
            shuffled_obs = Observation(
                body_state=s.observation.body_state,
                perceived_entities=shuffled_ents,
                tick=s.observation.tick,
                working_state=s.observation.working_state,
                caretaker=s.observation.caretaker,
            )
            shuffled_sample = GroundingSample(
                sample_id=f"shuf_{s.sample_id}",
                curriculum_family=s.curriculum_family,
                world_seed=s.world_seed,
                observation=shuffled_obs,
                retrieved_memories=s.retrieved_memories,
                target_verb=s.target_verb,
                target_slot=s.target_slot,
                target_id=s.target_id,
                teacher_reason="shuffle_test",
            )
            new_v, new_slot = self._predict_single(model, shuffled_sample)

            if orig_v == new_v and orig_slot == new_slot:
                shuffle_consistent += 1

        id_consistent = 0
        for s in multi_ent_samples:
            orig_v, orig_slot = self._predict_single(model, s)
            scrambled_ents = [
                PerceivedEntity(
                    id=f"random_uuid_{uuid.uuid4().hex[:8]}",
                    shape=e.shape,
                    color=e.color,
                    entity_type=e.entity_type,
                    rel_x=e.rel_x,
                    rel_y=e.rel_y,
                    distance=e.distance,
                    is_edible=e.is_edible,
                    is_movable=e.is_movable,
                    is_inspectable=e.is_inspectable,
                )
                for e in s.observation.perceived_entities
            ]
            scrambled_obs = Observation(
                body_state=s.observation.body_state,
                perceived_entities=scrambled_ents,
                tick=s.observation.tick,
                working_state=s.observation.working_state,
                caretaker=s.observation.caretaker,
            )
            scrambled_sample = GroundingSample(
                sample_id=f"id_scr_{s.sample_id}",
                curriculum_family=s.curriculum_family,
                world_seed=s.world_seed,
                observation=scrambled_obs,
                retrieved_memories=s.retrieved_memories,
                target_verb=s.target_verb,
                target_slot=s.target_slot,
                target_id=s.target_id,
                teacher_reason="id_scramble_test",
            )
            new_v, new_slot = self._predict_single(model, scrambled_sample)
            if orig_v == new_v and orig_slot == new_slot:
                id_consistent += 1

        affordance_consistent = 0
        for s in multi_ent_samples:
            orig_v, orig_slot = self._predict_single(model, s)
            tampered_ents = [
                PerceivedEntity(
                    id=e.id,
                    shape=e.shape,
                    color=e.color,
                    entity_type=EntityType.OBSTACLE if e.entity_type == EntityType.FOOD else EntityType.FOOD,
                    rel_x=e.rel_x,
                    rel_y=e.rel_y,
                    distance=e.distance,
                    is_edible=not e.is_edible,
                    is_movable=not e.is_movable,
                    is_inspectable=not e.is_inspectable,
                )
                for e in s.observation.perceived_entities
            ]
            tampered_obs = Observation(
                body_state=s.observation.body_state,
                perceived_entities=tampered_ents,
                tick=s.observation.tick,
                working_state=s.observation.working_state,
                caretaker=s.observation.caretaker,
            )
            tampered_sample = GroundingSample(
                sample_id=f"tamper_{s.sample_id}",
                curriculum_family=s.curriculum_family,
                world_seed=s.world_seed,
                observation=tampered_obs,
                retrieved_memories=s.retrieved_memories,
                target_verb=s.target_verb,
                target_slot=s.target_slot,
                target_id=s.target_id,
                teacher_reason="affordance_tamper_test",
            )
            new_v, new_slot = self._predict_single(model, tampered_sample)
            if orig_v == new_v and orig_slot == new_slot:
                affordance_consistent += 1

        n = len(multi_ent_samples)
        return {
            "tested_samples": n,
            "entity_shuffle_consistency": round(shuffle_consistent / n, 4),
            "id_scrambling_consistency": round(id_consistent / n, 4),
            "hidden_affordance_invariance": round(affordance_consistent / n, 4),
        }

    def _predict_single_with_probs(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        sample: GroundingSample,
        override_memories: Optional[List[Engram]] = None,
        override_body: Optional[BodyState] = None,
        override_entities: Optional[List[PerceivedEntity]] = None,
    ) -> Tuple[ActionVerb, int, List[float], List[float]]:
        """Predict verb, target slot index, and softmax probability distributions."""
        model.eval()
        obs = sample.observation
        if override_body is not None or override_entities is not None:
            # Preserve working_state and caretaker: overriding only body or
            # entities must not silently reset the interaction history, or
            # sweeps confound the overridden variable with working-state loss.
            obs = Observation(
                body_state=override_body if override_body is not None else obs.body_state,
                perceived_entities=override_entities if override_entities is not None else obs.perceived_entities,
                tick=obs.tick,
                working_state=obs.working_state,
                caretaker=obs.caretaker,
            )

        mems = override_memories if override_memories is not None else sample.retrieved_memories

        if isinstance(model, MochiCausalBrain):
            batch = model.encoder.encode([obs])
            if mems:
                mem_embeds, mem_mask = model.memory_projector.project_engrams(
                    [mems],
                    max_memories=model.max_retrieved_memories,
                    device=model.device,
                )
            else:
                mem_embeds, mem_mask = None, None

            text_ids = None
            if getattr(sample, "dialogue_text", None) and getattr(model, "tokenizer", None) is not None:
                toks = model.tokenizer.encode(sample.dialogue_text, add_special_tokens=False)
                if toks:
                    text_ids = torch.tensor([toks], dtype=torch.long, device=model.device)

            verb_logits, target_logits, _ = model.forward_prefix_and_text(
                batch,
                text_ids=text_ids,
                memory_embeds=mem_embeds,
                memory_mask=mem_mask,
            )
            v_probs = F.softmax(verb_logits[0], dim=-1)
            t_probs = F.softmax(target_logits[0], dim=-1)
            v_idx = int(torch.argmax(verb_logits[0]).item())
            t_slot = int(torch.argmax(target_logits[0]).item())
            return model.verb_list[v_idx], t_slot, v_probs.tolist(), t_probs.tolist()

        elif isinstance(model, SimpleMLPController):
            enc_batch = model.encoder.encode([obs])
            mem_lists = [mems] if mems else None
            b_vec, e_feat, w_vec, m_feat = model._build_features_from_encoded(enc_batch, mem_lists)
            verb_logits, target_logits = model.forward(b_vec, e_feat, w_vec, m_feat)
            v_probs = F.softmax(verb_logits[0], dim=-1)
            t_probs = F.softmax(target_logits[0], dim=-1)
            v_idx = int(torch.argmax(verb_logits[0]).item())
            t_slot = int(torch.argmax(target_logits[0]).item())
            return model.verb_list[v_idx], t_slot, v_probs.tolist(), t_probs.tolist()

        else:
            raise TypeError(f"Unsupported model type {type(model)}")

    def _predict_single(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        sample: GroundingSample,
    ) -> Tuple[ActionVerb, int]:
        """Predict verb and target slot index for a single sample."""
        v, t, _, _ = self._predict_single_with_probs(model, sample)
        return v, t

    def run_comprehensive_evaluation(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        suite: Dict[str, List[GroundingSample]],
        model_name: str = "model",
    ) -> Dict[str, Any]:
        """Run complete battery across test, compositional, counterfactual splits."""
        report: Dict[str, Any] = {
            "model_name": model_name,
            "splits": {},
            "pointer_baselines": {},
            "pointer_evaluation": {},
            "curriculum_breakdown": {},
            "memory_sensitivity": {},
            "paired_memory_causality": {},
            "body_counterfactual": {},
            "graded_body_sweeps": {},
            "shortcut_invariance": {},
        }

        test_samples = suite.get("test", [])
        if test_samples:
            report["pointer_baselines"] = evaluate_pointer_baselines(test_samples)
            report["pointer_evaluation"] = self.evaluate_pointer_accuracy(model, test_samples)
            report["curriculum_breakdown"] = self.evaluate_curriculum_breakdown(model, test_samples)

        for split_name, samples in suite.items():
            report["splits"][split_name] = self._eval_model_on_samples(model, samples)

        all_test_samples = suite.get("test", []) + suite.get("counterfactual_test", [])
        report["memory_sensitivity"] = self.evaluate_memory_sensitivity(model, all_test_samples)
        report["paired_memory_causality"] = self.evaluate_paired_memory_causality(model, all_test_samples)
        report["body_counterfactual"] = self.evaluate_body_counterfactual_sensitivity(model, all_test_samples)
        report["graded_body_sweeps"] = self.evaluate_graded_body_sweeps(model, all_test_samples)
        report["shortcut_invariance"] = self.evaluate_shortcut_invariance(model, all_test_samples)

        return report

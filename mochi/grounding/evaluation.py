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


class GroundingEvaluator:
    """Evaluates grounded sensorimotor capabilities, memory sensitivity, and shortcut invariance."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)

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

    def _predict_single(
        self,
        model: Union[MochiCausalBrain, SimpleMLPController],
        sample: GroundingSample,
    ) -> Tuple[ActionVerb, int]:
        """Predict verb and target slot index for a single sample."""
        model.eval()
        if isinstance(model, MochiCausalBrain):
            batch = model.encoder.encode([sample.observation])
            if sample.retrieved_memories:
                mem_embeds, mem_mask = model.memory_projector.project_engrams(
                    [sample.retrieved_memories],
                    max_memories=model.max_retrieved_memories,
                    device=model.device,
                )
            else:
                mem_embeds, mem_mask = None, None

            verb_logits, target_logits, _ = model.forward_prefix_and_text(
                batch,
                text_ids=None,
                memory_embeds=mem_embeds,
                memory_mask=mem_mask,
            )
            v_idx = int(torch.argmax(verb_logits[0]).item())
            t_slot = int(torch.argmax(target_logits[0]).item())
            return model.verb_list[v_idx], t_slot

        elif isinstance(model, SimpleMLPController):
            enc_batch = model.encoder.encode([sample.observation])
            mem_lists = [sample.retrieved_memories] if sample.retrieved_memories else None
            b_vec, e_feat, m_feat = model._build_features_from_encoded(enc_batch, mem_lists)
            verb_logits, target_logits = model.forward(b_vec, e_feat, m_feat)
            v_idx = int(torch.argmax(verb_logits[0]).item())
            t_slot = int(torch.argmax(target_logits[0]).item())
            return model.verb_list[v_idx], t_slot

        else:
            raise TypeError(f"Unsupported model type {type(model)}")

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
            "curriculum_breakdown": {},
            "memory_sensitivity": {},
            "body_counterfactual": {},
            "shortcut_invariance": {},
        }

        for split_name, samples in suite.items():
            report["splits"][split_name] = self._eval_model_on_samples(model, samples)

        test_samples = suite.get("test", [])
        if test_samples:
            report["curriculum_breakdown"] = self.evaluate_curriculum_breakdown(model, test_samples)

        all_test_samples = suite.get("test", []) + suite.get("counterfactual_test", [])
        report["memory_sensitivity"] = self.evaluate_memory_sensitivity(model, all_test_samples)
        report["body_counterfactual"] = self.evaluate_body_counterfactual_sensitivity(model, all_test_samples)
        report["shortcut_invariance"] = self.evaluate_shortcut_invariance(model, all_test_samples)

        return report

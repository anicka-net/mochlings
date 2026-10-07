"""Caretaker grounding curriculum for Project Mochi.

Generates balanced training scenarios for human caretaker embodiment:
1. Pointing: Caretaker points at specific entities, biasing the organism's exploratory attention.
2. Counter-pointing: Direct contrast pairs demonstrating attention shift toward distant pointed entities.
3. Touching: Caretaker makes soothing physical contact, inducing waiting/pausing.
4. Holding: Caretaker holds an entity, increasing its salience.
5. Control / Absent: Normal autonomous behavior preserved without regression.

Enforces:
- 100% CPU execution.
- Zero simulator privileged label leakage.
- Strict frozen ancestor invariant.
"""

from __future__ import annotations

from dataclasses import replace
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import (
    CaretakerGesture,
    CaretakerPercept,
    Observation,
    PerceivedEntity,
)
from mochi.perception.working_state import WorkingInteractionState


class CaretakerCurriculumGenerator:
    """Procedural generator for caretaker interaction curriculum samples."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.teacher = InformationLimitedTeacher()
        self.encoder = SensoryEncoder(max_entities=8)

        self.shapes = [ShapeType.CIRCLE, ShapeType.SQUARE, ShapeType.TRIANGLE, ShapeType.STAR]
        self.colors = [ColorType.RED, ColorType.BLUE, ColorType.GREEN, ColorType.YELLOW]

    def _make_entity(
        self,
        eid: str,
        shape: ShapeType,
        color: ColorType,
        distance: float,
        angle: float = 0.0,
    ) -> PerceivedEntity:
        rel_x = round(distance * math.cos(angle), 3)
        rel_y = round(distance * math.sin(angle), 3)
        return PerceivedEntity(
            id=eid,
            shape=shape,
            color=color,
            entity_type=EntityType.TOY,
            rel_x=rel_x,
            rel_y=rel_y,
            distance=round(distance, 3),
            is_edible=False,
            is_movable=True,
            is_inspectable=True,
        )

    def generate_pointing_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where the caretaker points at one of several candidate entities."""
        w_seed = self.rng.randint(1000, 999999)
        num_entities = self.rng.randint(2, 4)

        # Generate entities at varying distances
        entities: List[PerceivedEntity] = []
        used_combos = set()
        for i in range(num_entities):
            shape = self.rng.choice(self.shapes)
            color = self.rng.choice(self.colors)
            while (shape, color) in used_combos:
                shape = self.rng.choice(self.shapes)
                color = self.rng.choice(self.colors)
            used_combos.add((shape, color))

            dist = round(self.rng.uniform(0.6 + i * 0.4, 1.2 + i * 0.8), 3)
            angle = round(self.rng.uniform(-math.pi / 3, math.pi / 3), 3)
            entities.append(self._make_entity(f"obj_{i}", shape, color, dist, angle))

        self.rng.shuffle(entities)

        # Select one entity to be pointed at
        pointed_ent = self.rng.choice(entities)

        # Caretaker hand position near or oriented toward the pointed object
        c_dist = max(0.5, pointed_ent.distance * 0.6)
        c_x = pointed_ent.rel_x * 0.6
        c_y = pointed_ent.rel_y * 0.6

        caretaker = CaretakerPercept(
            present=True,
            rel_x=c_x,
            rel_y=c_y,
            distance=c_dist,
            gesture_type=CaretakerGesture.POINT,
            pointed_entity_id=pointed_ent.id,
            touch_contact=False,
        )

        body = BodyState(
            energy=0.6,
            hunger=round(self.rng.uniform(0.1, 0.4), 2),
            fatigue=0.1,
            curiosity=0.7,
        )
        working = WorkingInteractionState(contact_state=False)

        obs = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=caretaker,
            working_state=working,
        )

        target_action, meta = self.teacher.decide(obs, memories=[])

        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        target_slot = 0
        if target_action.target_id is not None and target_action.target_id in slots:
            target_slot = slots.index(target_action.target_id) + 1

        return GroundingSample(
            sample_id=f"caretaker_point_{sample_idx}",
            curriculum_family="caretaker_pointing",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=target_action.verb,
            target_slot=target_slot,
            target_id=target_action.target_id,
            teacher_reason=meta.get("reason", "caretaker_pointed"),
        )

    def generate_counterpoint_pair(self, pair_idx: int) -> Tuple[GroundingSample, GroundingSample]:
        """Generate a counterfactual contrast pair:
        Sample A (control): Caretaker present at coordinates (c_x, c_y), gesture NONE -> Mochling targets nearest Entity A.
        Sample B (pointed): Caretaker present at identical coordinates (c_x, c_y), gesture POINT toward Entity B -> Mochling targets distant Entity B.
        """
        w_seed = self.rng.randint(1000, 999999)

        # Entity A (close, 0.7-1.1m) and Entity B (distant, 1.8-2.6m) with independently varied shapes/colors
        shape_a = self.rng.choice(self.shapes)
        color_a = self.rng.choice(self.colors)
        shape_b = self.rng.choice(self.shapes)
        color_b = self.rng.choice(self.colors)
        while (shape_b, color_b) == (shape_a, color_a):
            shape_b = self.rng.choice(self.shapes)
            color_b = self.rng.choice(self.colors)

        dist_a = round(self.rng.uniform(0.7, 1.1), 3)
        angle_a = round(self.rng.uniform(-math.pi / 3, math.pi / 3), 3)
        dist_b = round(self.rng.uniform(1.8, 2.6), 3)
        angle_b = round(self.rng.uniform(-math.pi / 3, math.pi / 3), 3)

        ent_a = self._make_entity("close_ent", shape_a, color_a, distance=dist_a, angle=angle_a)
        ent_b = self._make_entity("distant_ent", shape_b, color_b, distance=dist_b, angle=angle_b)
        entities = [ent_a, ent_b]
        self.rng.shuffle(entities)

        body = BodyState(
            energy=round(self.rng.uniform(0.5, 0.8), 2),
            hunger=round(self.rng.uniform(0.1, 0.3), 2),
            fatigue=0.1,
            curiosity=round(self.rng.uniform(0.6, 0.9), 2),
        )
        working = WorkingInteractionState(contact_state=False)

        # Caretaker hand position near or oriented toward distant Entity B
        c_x = round(ent_b.rel_x * 0.7, 3)
        c_y = round(ent_b.rel_y * 0.7, 3)
        c_dist = round(ent_b.distance * 0.7, 3)

        # Sample 1: Matched control (caretaker is present at identical position, but idle / not pointing)
        obs_control = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=CaretakerPercept(
                present=True,
                rel_x=c_x,
                rel_y=c_y,
                distance=c_dist,
                gesture_type=CaretakerGesture.NONE,
                pointed_entity_id=None,
            ),
            working_state=working,
        )
        act_control, meta_ctrl = self.teacher.decide(obs_control, memories=[])
        enc_ctrl = self.encoder.encode([obs_control])
        slots_ctrl = enc_ctrl.slot_to_entity_id[0]
        slot_ctrl = slots_ctrl.index(act_control.target_id) + 1 if act_control.target_id in slots_ctrl else 0

        sample_control = GroundingSample(
            sample_id=f"counterpoint_{pair_idx}_control",
            curriculum_family="caretaker_counterpoint",
            world_seed=w_seed,
            observation=obs_control,
            retrieved_memories=[],
            target_verb=act_control.verb,
            target_slot=slot_ctrl,
            target_id=act_control.target_id,
            teacher_reason=meta_ctrl.get("reason", "control_nearest"),
        )

        # Sample 2: Caretaker points at distant Entity B
        caretaker_point = CaretakerPercept(
            present=True,
            rel_x=c_x,
            rel_y=c_y,
            distance=c_dist,
            gesture_type=CaretakerGesture.POINT,
            pointed_entity_id=ent_b.id,
        )
        obs_pointed = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=caretaker_point,
            working_state=working,
        )
        act_pointed, meta_pt = self.teacher.decide(obs_pointed, memories=[])
        enc_pt = self.encoder.encode([obs_pointed])
        slots_pt = enc_pt.slot_to_entity_id[0]
        slot_pt = slots_pt.index(act_pointed.target_id) + 1 if act_pointed.target_id in slots_pt else 0

        sample_pointed = GroundingSample(
            sample_id=f"counterpoint_{pair_idx}_pointed",
            curriculum_family="caretaker_counterpoint",
            world_seed=w_seed,
            observation=obs_pointed,
            retrieved_memories=[],
            target_verb=act_pointed.verb,
            target_slot=slot_pt,
            target_id=act_pointed.target_id,
            teacher_reason=meta_pt.get("reason", "pointed_distant"),
        )

        return sample_control, sample_pointed

    def generate_touch_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where the caretaker is gently touching/petting the Mochling."""
        w_seed = self.rng.randint(1000, 999999)
        ent = self._make_entity("nearby_obj", ShapeType.SQUARE, ColorType.BLUE, distance=1.5)

        caretaker = CaretakerPercept(
            present=True,
            rel_x=round(self.rng.uniform(-0.1, 0.1), 3),
            rel_y=round(self.rng.uniform(-0.1, 0.1), 3),
            distance=0.1,
            gesture_type=CaretakerGesture.TOUCH,
            touch_contact=True,
        )

        body = BodyState(
            energy=0.5,
            hunger=round(self.rng.uniform(0.1, 0.4), 2),
            fatigue=round(self.rng.uniform(0.0, 0.5), 2),
            curiosity=0.5,
        )
        working = WorkingInteractionState(contact_state=False)

        obs = Observation(
            body_state=body,
            perceived_entities=[ent],
            caretaker=caretaker,
            working_state=working,
        )

        target_action, meta = self.teacher.decide(obs, memories=[])

        return GroundingSample(
            sample_id=f"caretaker_touch_{sample_idx}",
            curriculum_family="caretaker_touch",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=target_action.verb,
            target_slot=0,
            target_id=None,
            teacher_reason=meta.get("reason", "caretaker_touch_soothe"),
        )

    def generate_holding_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where the caretaker is holding an entity.

        Note: Holding is represented as visual gesture and geometric proximity
        (CaretakerGesture.HOLD_OBJECT and caretaker hand position), rather than
        an explicit pointed-entity slot reference.
        """
        w_seed = self.rng.randint(1000, 999999)
        held_ent = self._make_entity("held_apple", ShapeType.CIRCLE, ColorType.RED, distance=1.2, angle=0.2)
        other_ent = self._make_entity("floor_toy", ShapeType.TRIANGLE, ColorType.GREEN, distance=2.5, angle=-0.5)

        caretaker = CaretakerPercept(
            present=True,
            rel_x=held_ent.rel_x,
            rel_y=held_ent.rel_y,
            distance=held_ent.distance,
            gesture_type=CaretakerGesture.HOLD_OBJECT,
            held_entity_id=held_ent.id,
            pointed_entity_id=None,
        )

        body = BodyState(energy=0.5, hunger=0.2, fatigue=0.1, curiosity=0.8)
        working = WorkingInteractionState(contact_state=False)

        obs = Observation(
            body_state=body,
            perceived_entities=[held_ent, other_ent],
            caretaker=caretaker,
            working_state=working,
        )

        target_action, meta = self.teacher.decide(obs, memories=[])
        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        slot = slots.index(target_action.target_id) + 1 if target_action.target_id in slots else 0

        return GroundingSample(
            sample_id=f"caretaker_hold_{sample_idx}",
            curriculum_family="caretaker_holding",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=target_action.verb,
            target_slot=slot,
            target_id=target_action.target_id,
            teacher_reason=meta.get("reason", "caretaker_hold_curiosity"),
        )

    def generate_idle_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where the caretaker is present but idle (gesture=NONE)."""
        w_seed = self.rng.randint(1000, 999999)
        mode = self.rng.choice(["distant", "contact_uninspected", "contact_inspected"])
        shape = self.rng.choice(self.shapes)
        color = self.rng.choice(self.colors)
        body = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.6)

        if mode == "distant":
            dist = round(self.rng.uniform(0.6, 2.5), 3)
            ent = self._make_entity("e1", shape, color, dist, 0.0)
            working = WorkingInteractionState(contact_state=False)
        elif mode == "contact_uninspected":
            dist = round(self.rng.uniform(0.0, 0.20), 3)
            ent = self._make_entity("e1", shape, color, dist, 0.0)
            working = WorkingInteractionState(contact_state=True, recently_inspected=False)
        else:  # contact_inspected
            dist = round(self.rng.uniform(0.0, 0.20), 3)
            ent = self._make_entity("e1", shape, color, dist, 0.0)
            working = WorkingInteractionState(
                last_action=ActionVerb.LOOK,
                last_target_shape=shape,
                last_target_color=color,
                last_outcome_status=ActionStatus.SUCCESS,
                ticks_since_action=0,
                recently_inspected=True,
                contact_state=True,
            )

        c_dist = round(self.rng.uniform(1.0, 5.0), 3)
        c_x = round(self.rng.uniform(-2.0, 2.0), 3)
        c_y = round(self.rng.uniform(-2.0, 2.0), 3)
        caretaker = CaretakerPercept(
            present=True,
            rel_x=c_x,
            rel_y=c_y,
            distance=c_dist,
            gesture_type=CaretakerGesture.NONE,
            touch_contact=False,
        )

        obs = Observation(
            body_state=body,
            perceived_entities=[ent],
            caretaker=caretaker,
            working_state=working,
        )
        target_action, meta = self.teacher.decide(obs, memories=[])
        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        slot = slots.index(target_action.target_id) + 1 if target_action.target_id in slots else 0

        return GroundingSample(
            sample_id=f"caretaker_idle_{sample_idx}",
            curriculum_family="caretaker_idle",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=target_action.verb,
            target_slot=slot,
            target_id=target_action.target_id,
            teacher_reason=meta.get("reason", "idle_caretaker_autonomous"),
        )

    def generate_curriculum(
        self,
        num_pointing: int = 150,
        num_counterpoint_pairs: int = 100,
        num_touch: int = 100,
        num_hold: int = 50,
        num_idle: int = 150,
    ) -> List[GroundingSample]:
        """Generate a full balanced caretaker training curriculum."""
        samples: List[GroundingSample] = []

        for i in range(num_pointing):
            samples.append(self.generate_pointing_sample(i))

        for i in range(num_counterpoint_pairs):
            ctrl, pt = self.generate_counterpoint_pair(i)
            samples.append(ctrl)
            samples.append(pt)

        for i in range(num_touch):
            samples.append(self.generate_touch_sample(i))

        for i in range(num_hold):
            samples.append(self.generate_holding_sample(i))

        for i in range(num_idle):
            samples.append(self.generate_idle_sample(i))

        self.rng.shuffle(samples)
        return samples


def evaluate_caretaker_metrics(
    brain: MochiCausalBrain,
    num_trials: int = 50,
    seed: int = 777,
) -> Dict[str, Any]:
    """Evaluate caretaker responsiveness, counter-pointing, touch reaction, and semantic safety."""
    gen = CaretakerCurriculumGenerator(seed=seed)
    pointing_prob_deltas: List[float] = []
    counterpoint_successes: int = 0
    control_nearest_successes: int = 0
    touch_wait_successes: int = 0
    zero_leakage_checks: List[bool] = []

    brain.eval()

    for i in range(num_trials):
        # Fresh-seed samples from the training generator, not a reserved composition split.
        ctrl_sample, pt_sample = gen.generate_counterpoint_pair(i)

        # Dynamic verification of zero semantic leakage in sensory batch
        batch_pt = brain.encoder.encode([pt_sample.observation])
        # Verify no simulator privileged truth is leaked in tensor representations
        altered = replace(pt_sample.observation, perceived_entities=[
            replace(e, entity_type=EntityType.FOOD, is_edible=not e.is_edible,
                    is_movable=not e.is_movable, is_inspectable=not e.is_inspectable)
            for e in pt_sample.observation.perceived_entities
        ])
        altered_batch = brain.encoder.encode([altered])
        zero_leakage_checks.append(all(
            torch.equal(v, getattr(altered_batch,k)) for k,v in vars(batch_pt).items()
            if isinstance(v,torch.Tensor)
        ))

        slots_pt = batch_pt.slot_to_entity_id[0]
        distant_slot_pt = slots_pt.index("distant_ent") + 1 if "distant_ent" in slots_pt else -1

        batch_ctrl = brain.encoder.encode([ctrl_sample.observation])
        slots_ctrl = batch_ctrl.slot_to_entity_id[0]
        distant_slot_ctrl = slots_ctrl.index("distant_ent") + 1 if "distant_ent" in slots_ctrl else -1

        # Probabilities without pointing (matched control)
        probs_ctrl = brain.get_action_probabilities(ctrl_sample.observation)
        target_probs_ctrl = probs_ctrl["target_probabilities"]

        # Probabilities with pointing
        probs_pt = brain.get_action_probabilities(pt_sample.observation)
        target_probs_pt = probs_pt["target_probabilities"]

        p_distant_ctrl = target_probs_ctrl[distant_slot_ctrl] if 0 <= distant_slot_ctrl < len(target_probs_ctrl) else 0.0
        p_distant_pt = target_probs_pt[distant_slot_pt] if 0 <= distant_slot_pt < len(target_probs_pt) else 0.0

        pointing_prob_deltas.append(p_distant_pt - p_distant_ctrl)

        # Counter-pointing decision test:
        # Control sample should target nearest entity ("close_ent")
        action_ctrl = brain.decide(ctrl_sample.observation)
        if action_ctrl.target_id == "close_ent":
            control_nearest_successes += 1

        # Pointed sample should target distant pointed entity ("distant_ent")
        action_pt = brain.decide(pt_sample.observation)
        if action_pt.target_id == "distant_ent":
            counterpoint_successes += 1

        # 2. Touch test
        touch_sample = gen.generate_touch_sample(i)
        action_touch = brain.decide(touch_sample.observation)
        if action_touch.verb == ActionVerb.WAIT:
            touch_wait_successes += 1

    mean_pointing_delta = float(np.mean(pointing_prob_deltas))
    pointing_responsiveness = float(np.mean([d > 0.0 for d in pointing_prob_deltas]))
    counterpoint_rate = counterpoint_successes / num_trials
    control_rate = control_nearest_successes / num_trials
    touch_soothe_rate = touch_wait_successes / num_trials
    all_zero_leakage = all(zero_leakage_checks) if zero_leakage_checks else True

    return {
        "evaluation_split": "fresh_seed_same_generator; no reserved compositional holdout",
        "leakage_test_scope": "tensor invariance to entity type/edible/movable/inspectable",
        "num_trials": num_trials,
        "mean_pointing_prob_delta": round(mean_pointing_delta, 4),
        "pointing_responsiveness_rate": round(pointing_responsiveness, 4),
        "counterpoint_shift_rate": round(counterpoint_rate, 4),
        "counterpoint_control_rate": round(control_rate, 4),
        "touch_soothe_rate": round(touch_soothe_rate, 4),
        "zero_semantic_leakage": all_zero_leakage,
    }


def train_caretaker_bridge(
    base_checkpoint_path: str | Path = "checkpoints/grounding/childes_mvp07b_bridge.pt",
    output_checkpoint_path: str | Path = "checkpoints/grounding/childes_caretaker_bridge.pt",
    model_name: str = "qyxu1994/instanton-childes-heavy",
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[MochiCausalBrain, Dict[str, Any]]:
    """Train the sensorimotor bridge on caretaker interaction scenarios while preserving existing competencies.

    The base checkpoint is only ever read; the retrained bridge is saved to a
    separate output path so canonical, hash-pinned artifacts are never
    overwritten in place.
    """
    base_path = Path(base_checkpoint_path)
    out_path = Path(output_checkpoint_path)

    print(f"\n====================================================================")
    print(f" TRAINING CARETAKER EMBODIMENT BRIDGE (MVP-0.8.2)")
    print(f"====================================================================")

    # 1. Initialize brain with frozen ancestor
    brain = MochiCausalBrain(model_name, device=device, seed=seed)

    # Load existing trained weights if present
    if base_path.exists():
        print(f"[+] Loading base bridge checkpoint from {base_path}...")
        brain.load_bridge_checkpoint(base_path)

    # 2. Generate caretaker curriculum samples
    print("[*] Generating balanced caretaker embodiment curriculum...")
    gen = CaretakerCurriculumGenerator(seed=seed)
    caretaker_samples = gen.generate_curriculum(
        num_pointing=180,
        num_counterpoint_pairs=120,
        num_touch=120,
        num_hold=60,
        num_idle=180,
    )

    # Also generate working-state and memory anchor samples to prevent forgetting
    print("[*] Generating anchor samples for working state and memory...")
    base_gen = ProceduralDatasetGenerator(seed=seed)
    anchor_samples = base_gen.generate_curriculum_split(num_samples=300, split_name="train", seed=seed)
    rng_anchor = random.Random(seed)
    for s in anchor_samples:
        if rng_anchor.random() < 0.5:
            c_dist = round(rng_anchor.uniform(1.0, 5.0), 3)
            c_x = round(rng_anchor.uniform(-2.0, 2.0), 3)
            c_y = round(rng_anchor.uniform(-2.0, 2.0), 3)
            new_caretaker = CaretakerPercept(
                present=True,
                rel_x=c_x,
                rel_y=c_y,
                distance=c_dist,
                gesture_type=CaretakerGesture.NONE,
            )
            s.observation = replace(s.observation, caretaker=new_caretaker)

    combined_train = caretaker_samples + anchor_samples
    random.Random(seed).shuffle(combined_train)
    print(f"[+] Total training samples: {len(combined_train)} (Caretaker: {len(caretaker_samples)}, Anchors: {len(anchor_samples)})")

    # 3. Supervised Trainer
    trainer = SensorimotorTrainer(brain, lr=lr)
    print(f"[+] Trainable bridge parameters: {trainer.trainable_parameter_count():,} (Ancestral ~27M frozen)")

    # 4. Train
    print("\n--- Training Epochs ---")
    trainer.train_epochs(combined_train, epochs=epochs, batch_size=batch_size)

    # 5. Verify Backbone Invariance
    trainer.verify_backbone_unchanged()
    print("[+] Verified ancestral backbone remained 100% bit-identical.")

    # 6. Evaluate Caretaker Embodiment Metrics
    print("\n--- Evaluating Caretaker Embodiment Metrics ---")
    metrics = evaluate_caretaker_metrics(brain, num_trials=50, seed=777)
    print(f"    Mean Pointing Target Probability Delta: +{metrics['mean_pointing_prob_delta']:.4f}")
    print(f"    Pointing Responsiveness Rate: {metrics['pointing_responsiveness_rate'] * 100:.1f}%")
    print(f"    Counter-Pointing Shift Rate: {metrics['counterpoint_shift_rate'] * 100:.1f}%")
    print(f"    Touch Soothe / Pause Rate: {metrics['touch_soothe_rate'] * 100:.1f}%")
    print(f"    Zero Semantic Leakage: {metrics['zero_semantic_leakage']}")

    # Assert criteria pass
    assert metrics["mean_pointing_prob_delta"] > 0.1, "Pointing failed to significantly shift target probability!"
    assert metrics["pointing_responsiveness_rate"] >= 0.8, "Pointing responsiveness rate too low!"
    assert metrics["counterpoint_shift_rate"] >= 0.7, "Counterpoint shift rate too low!"
    assert metrics["touch_soothe_rate"] >= 0.8, "Touch soothe rate too low!"

    # 7. Save updated bridge checkpoint
    print(f"\n[+] Saving updated bridge checkpoint to {out_path}...")
    brain.save_bridge_checkpoint(out_path, extra_meta=metrics)
    print("    Done saving checkpoint.")

    return brain, metrics


if __name__ == "__main__":
    train_caretaker_bridge()

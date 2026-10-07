"""Social-language and PUSH grounding curriculum for Project Mochi MVP-0.10.

Generates balanced training scenarios for:
1. PUSH physical interaction (movable toys/items at reach distance);
2. Referential language grounding (colors, shapes, combinations, attention phrases);
3. Pointing + speech composition (congruent and conflicting cues);
4. Dialogue-context motor supervision (no next-token speech objective);
5. Non-destructive anchor samples (autonomous food, memory avoidance, caretaker touch/pointing).

Enforces:
- 100% CPU execution.
- Zero simulator privileged label leakage.
- Strict frozen ancestor invariant.
"""

from __future__ import annotations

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
from mochi.grounding.caretaker_curriculum import CaretakerCurriculumGenerator, evaluate_caretaker_metrics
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


COLOR_WORDS = {
    ColorType.RED: ["red", "the red one"],
    ColorType.GREEN: ["green", "the green one"],
    ColorType.BLUE: ["blue", "the blue one"],
    ColorType.YELLOW: ["yellow", "the yellow one"],
}

SHAPE_WORDS = {
    ShapeType.CIRCLE: ["circle", "the circle"],
    ShapeType.SQUARE: ["square", "the square"],
    ShapeType.TRIANGLE: ["triangle", "the triangle"],
    ShapeType.STAR: ["star", "the star"],
}

ATTENTION_PREFIXES = [
    "look at ",
    "look ",
    "see ",
    "see the ",
]


class SocialLanguageCurriculumGenerator:
    """Procedural generator for grounded language and PUSH interaction curriculum."""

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
        is_movable: bool = True,
        is_edible: bool = False,
    ) -> PerceivedEntity:
        rel_x = round(distance * math.cos(angle), 3)
        rel_y = round(distance * math.sin(angle), 3)
        return PerceivedEntity(
            id=eid,
            shape=shape,
            color=color,
            entity_type=EntityType.FOOD if is_edible else (EntityType.TOY if is_movable else EntityType.OBSTACLE),
            rel_x=rel_x,
            rel_y=rel_y,
            distance=round(distance, 3),
            is_edible=is_edible,
            is_movable=is_movable,
            is_inspectable=True,
        )

    def generate_push_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where the organism is in reach distance of a movable toy and pushes it."""
        w_seed = self.rng.randint(1000, 999999)
        toy_shape = self.rng.choice(self.shapes)
        toy_color = self.rng.choice(self.colors)
        toy_angle = round(self.rng.uniform(-0.5, 0.5), 3)

        # Push target at contact/reach distance (0.2 - 0.5m)
        target_toy = self._make_entity("toy_push", toy_shape, toy_color, distance=0.35, angle=toy_angle, is_movable=True)

        other_dist = round(self.rng.uniform(1.2, 2.5), 3)
        other_color = self.rng.choice([c for c in self.colors if c != toy_color])
        other_shape = self.rng.choice(self.shapes)
        other_angle = round(self.rng.uniform(-math.pi * 0.75, math.pi * 0.75), 3)
        other_ent = self._make_entity("other_obj", other_shape, other_color, distance=other_dist, angle=other_angle)
        entities = [target_toy, other_ent]
        self.rng.shuffle(entities)

        body = BodyState(
            energy=0.7,
            hunger=0.2,  # Not starving, playful/curious
            fatigue=0.1,
            curiosity=0.8,
        )
        working = WorkingInteractionState(contact_state=True)

        obs = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=CaretakerPercept(present=False),
            working_state=working,
        )

        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        target_slot = slots.index("toy_push") + 1 if "toy_push" in slots else 1

        return GroundingSample(
            sample_id=f"push_{sample_idx}",
            curriculum_family="push_interaction",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=ActionVerb.PUSH,
            target_slot=target_slot,
            target_id="toy_push",
            teacher_reason="curious_reach_pushable_toy",
            dialogue_text=None,
        )

    def generate_referential_language_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene where caretaker speech references observable properties of a target entity."""
        w_seed = self.rng.randint(1000, 999999)

        # Create 2 distinct entities with randomized angles and attributes
        target_shape = self.rng.choice(self.shapes)
        target_color = self.rng.choice(self.colors)
        target_dist = round(self.rng.uniform(0.8, 2.0), 3)
        target_angle = round(self.rng.uniform(-math.pi * 0.75, math.pi * 0.75), 3)
        target_ent = self._make_entity("target_ent", target_shape, target_color, distance=target_dist, angle=target_angle)

        # Distractor entity with different color and/or shape
        other_shape = self.rng.choice([s for s in self.shapes if s != target_shape])
        other_color = self.rng.choice([c for c in self.colors if c != target_color])
        other_dist = round(self.rng.uniform(0.8, 2.0), 3)
        other_angle = round(self.rng.uniform(-math.pi * 0.75, math.pi * 0.75), 3)
        other_ent = self._make_entity("distractor_ent", other_shape, other_color, distance=other_dist, angle=other_angle)

        entities = [target_ent, other_ent]
        self.rng.shuffle(entities)

        # Pick utterance style: 0=color, 1=shape, 2=combo, 3=attention
        style = self.rng.choice(["color", "shape", "combo", "attention"])
        if style == "color":
            phrase = self.rng.choice(COLOR_WORDS[target_color])
        elif style == "shape":
            phrase = self.rng.choice(SHAPE_WORDS[target_shape])
        elif style == "combo":
            c_word = COLOR_WORDS[target_color][0]
            s_word = SHAPE_WORDS[target_shape][0]
            phrase = f"{c_word} {s_word}"
        else:
            prefix = self.rng.choice(ATTENTION_PREFIXES)
            c_word = COLOR_WORDS[target_color][0]
            phrase = f"{prefix}{c_word}"

        dialogue = f"Caretaker: {phrase}\nMochi:"

        body = BodyState(
            energy=0.6,
            hunger=0.3,
            fatigue=0.1,
            curiosity=0.7,
        )
        working = WorkingInteractionState(contact_state=False)

        obs = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=CaretakerPercept(present=True, distance=1.5, gesture_type=CaretakerGesture.NONE),
            working_state=working,
        )

        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        target_slot = slots.index("target_ent") + 1 if "target_ent" in slots else 1

        # Spoken reference orienting attention -> LOOK or APPROACH
        target_verb = ActionVerb.LOOK if self.rng.random() < 0.5 else ActionVerb.APPROACH

        return GroundingSample(
            sample_id=f"lang_ref_{sample_idx}",
            curriculum_family="language_referential",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=target_verb,
            target_slot=target_slot,
            target_id="target_ent",
            teacher_reason=f"referential_cue_{phrase}",
            dialogue_text=dialogue,
        )

    def generate_pointing_speech_composition_sample(self, sample_idx: int) -> GroundingSample:
        """Generate a scene testing composition of caretaker pointing and speech cues."""
        w_seed = self.rng.randint(1000, 999999)

        shape_a = self.rng.choice(self.shapes)
        color_a = self.rng.choice(self.colors)
        shape_b = self.rng.choice([s for s in self.shapes if s != shape_a])
        color_b = self.rng.choice([c for c in self.colors if c != color_a])
        dist_a = round(self.rng.uniform(1.0, 2.0), 3)
        dist_b = round(self.rng.uniform(1.0, 2.0), 3)
        angle_a = round(self.rng.uniform(-math.pi * 0.75, math.pi * 0.75), 3)
        angle_b = round(self.rng.uniform(-math.pi * 0.75, math.pi * 0.75), 3)

        ent_a = self._make_entity("ent_a", shape_a, color_a, distance=dist_a, angle=angle_a)
        ent_b = self._make_entity("ent_b", shape_b, color_b, distance=dist_b, angle=angle_b)
        entities = [ent_a, ent_b]
        self.rng.shuffle(entities)

        is_congruent = self.rng.random() < 0.7
        pointed_ent = ent_a
        speech_ent = ent_a if is_congruent else ent_b

        phrase = self.rng.choice(COLOR_WORDS[speech_ent.color])
        dialogue = f"Caretaker: {phrase}\nMochi:"

        caretaker = CaretakerPercept(
            present=True,
            rel_x=pointed_ent.rel_x * 0.6,
            rel_y=pointed_ent.rel_y * 0.6,
            distance=pointed_ent.distance * 0.6,
            gesture_type=CaretakerGesture.POINT,
            pointed_entity_id=pointed_ent.id,
        )

        body = BodyState(energy=0.6, hunger=0.25, fatigue=0.1, curiosity=0.7)
        working = WorkingInteractionState(contact_state=False)

        obs = Observation(
            body_state=body,
            perceived_entities=entities,
            caretaker=caretaker,
            working_state=working,
        )

        enc_batch = self.encoder.encode([obs])
        slots = enc_batch.slot_to_entity_id[0]
        # In congruent case target ent_a; in incongruent case pointing still provides physical grounding
        target_slot = slots.index(pointed_ent.id) + 1 if pointed_ent.id in slots else 1

        return GroundingSample(
            sample_id=f"composition_{sample_idx}_{'congruent' if is_congruent else 'incongruent'}",
            curriculum_family="pointing_speech_composition",
            world_seed=w_seed,
            observation=obs,
            retrieved_memories=[],
            target_verb=ActionVerb.APPROACH,
            target_slot=target_slot,
            target_id=pointed_ent.id,
            teacher_reason=f"composed_{'congruent' if is_congruent else 'incongruent'}",
            dialogue_text=dialogue,
        )

    def generate_curriculum(
        self,
        num_push: int = 150,
        num_language: int = 240,
        num_composition: int = 150,
    ) -> List[GroundingSample]:
        """Generate balanced set of MVP-0.10 grounding curriculum samples."""
        samples: List[GroundingSample] = []
        for i in range(num_push):
            samples.append(self.generate_push_sample(i))
        for i in range(num_language):
            samples.append(self.generate_referential_language_sample(i))
        for i in range(num_composition):
            samples.append(self.generate_pointing_speech_composition_sample(i))
        self.rng.shuffle(samples)
        return samples


def evaluate_language_causality(
    brain: MochiCausalBrain,
    num_trials: int = 30,
    seed: int = 777,
) -> Dict[str, Any]:
    """Evaluate whether caretaker language measurably and directionally shifts subsequent physical choice."""
    rng = random.Random(seed)
    red_deltas = []
    green_deltas = []
    red_shift_successes = 0
    green_shift_successes = 0
    red_target_successes = 0
    green_target_successes = 0
    nonsense_deltas = []
    prompts = {w: brain.tokenizer.encode(f"Caretaker: {w}\nMochi:", add_special_tokens=False)
               for w in ("red", "green", "xxx", "zzz")}
    lengths = {w: len(ids) for w, ids in prompts.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Language controls require matched token lengths: {lengths}")

    shapes = [ShapeType.CIRCLE, ShapeType.SQUARE, ShapeType.TRIANGLE, ShapeType.STAR]

    brain.eval()

    for i in range(num_trials):
        # Create matched world with Red and Green entities in symmetric inspectable framing
        # Randomize shapes independently to decouple color from shape cues
        dist = round(rng.uniform(1.2, 1.8), 3)
        angle = round(rng.uniform(0.2, 0.6), 3)
        rx = round(dist * math.cos(angle), 3)
        ry = round(dist * math.sin(angle), 3)
        gx = round(dist * math.cos(-angle), 3)
        gy = round(dist * math.sin(-angle), 3)

        sh_r = rng.choice(shapes)
        sh_g = rng.choice(shapes)

        if rng.random() < 0.5:
            red_ent = PerceivedEntity("red_obj", sh_r, ColorType.RED, EntityType.TOY, rx, ry, dist, False, True, True)
            green_ent = PerceivedEntity("green_obj", sh_g, ColorType.GREEN, EntityType.TOY, gx, gy, dist, False, True, True)
        else:
            red_ent = PerceivedEntity("red_obj", sh_r, ColorType.RED, EntityType.TOY, gx, gy, dist, False, True, True)
            green_ent = PerceivedEntity("green_obj", sh_g, ColorType.GREEN, EntityType.TOY, rx, ry, dist, False, True, True)

        entities = [red_ent, green_ent]
        rng.shuffle(entities)

        obs = Observation(
            body_state=BodyState(energy=0.7, hunger=0.2, fatigue=0.1, curiosity=0.8),
            perceived_entities=entities,
            caretaker=CaretakerPercept(present=True, distance=1.5, gesture_type=CaretakerGesture.NONE),
            working_state=WorkingInteractionState(contact_state=False),
        )

        batch = brain.encoder.encode([obs])
        slots = batch.slot_to_entity_id[0]
        red_slot = slots.index("red_obj") + 1 if "red_obj" in slots else -1
        green_slot = slots.index("green_obj") + 1 if "green_obj" in slots else -1

        # 1. Baseline without text
        with torch.no_grad():
            _, t_logits_base, _ = brain.forward_prefix_and_text(batch, None)
            base_t_probs = F.softmax(t_logits_base[0], dim=-1).cpu().numpy()
            base_p_red = float(base_t_probs[red_slot]) if red_slot > 0 else 0.0
            base_p_green = float(base_t_probs[green_slot]) if green_slot > 0 else 0.0

        # 2. With "red"
        text_ids_red = torch.tensor([prompts["red"]], dtype=torch.long, device=brain.device)
        with torch.no_grad():
            _, t_logits_red, _ = brain.forward_prefix_and_text(batch, text_ids_red)
            red_t_probs = F.softmax(t_logits_red[0], dim=-1).cpu().numpy()
            p_red_under_red = float(red_t_probs[red_slot]) if red_slot > 0 else 0.0
            p_green_under_red = float(red_t_probs[green_slot]) if green_slot > 0 else 0.0

        # 3. With "green"
        text_ids_green = torch.tensor([prompts["green"]], dtype=torch.long, device=brain.device)
        with torch.no_grad():
            _, t_logits_green, _ = brain.forward_prefix_and_text(batch, text_ids_green)
            green_t_probs = F.softmax(t_logits_green[0], dim=-1).cpu().numpy()
            p_green_under_green = float(green_t_probs[green_slot]) if green_slot > 0 else 0.0
            p_red_under_green = float(green_t_probs[red_slot]) if green_slot > 0 else 0.0

        # Same layout and token count, with arbitrary nonreferential codes.
        control_probs = []
        with torch.no_grad():
            for word in ("xxx", "zzz"):
                ids = torch.tensor([prompts[word]], dtype=torch.long, device=brain.device)
                _, logits, _ = brain.forward_prefix_and_text(batch, ids)
                control_probs.append(float(F.softmax(logits[0], dim=-1)[red_slot]))
        nonsense_deltas.append(abs(control_probs[0]-control_probs[1]))

        # Counterfactual causal language shift holding sequence layout and prompt frame constant
        cf_delta_red = p_red_under_red - p_red_under_green
        cf_delta_green = p_green_under_green - p_green_under_red
        red_deltas.append(cf_delta_red)
        green_deltas.append(cf_delta_green)

        if cf_delta_red > 0.0:
            red_shift_successes += 1
        if cf_delta_green > 0.0:
            green_shift_successes += 1

        if int(np.argmax(red_t_probs)) == red_slot:
            red_target_successes += 1
        if int(np.argmax(green_t_probs)) == green_slot:
            green_target_successes += 1

    mean_d_red = float(np.mean(red_deltas))
    mean_d_green = float(np.mean(green_deltas))
    red_rate = red_shift_successes / num_trials
    green_rate = green_shift_successes / num_trials

    return {
        "evaluation_split": "fresh_seed_synthetic; no reserved compositional holdout",
        "prompt_token_lengths": lengths,
        "mean_absolute_nonsense_delta_p_red": round(float(np.mean(nonsense_deltas)), 4),
        "num_trials": num_trials,
        "mean_delta_p_red": round(mean_d_red, 4),
        "mean_delta_p_green": round(mean_d_green, 4),
        "red_shift_rate": round(red_rate, 4),
        "green_shift_rate": round(green_rate, 4),
        "red_target_accuracy": round(red_target_successes / num_trials, 4),
        "green_target_accuracy": round(green_target_successes / num_trials, 4),
        "overall_language_causal_rate": round((red_rate + green_rate) / 2.0, 4),
    }


def train_mvp010_bridge(
    base_checkpoint_path: str | Path = "checkpoints/grounding/childes_mvp07b_bridge.pt",
    output_checkpoint_path: str | Path = "checkpoints/grounding/childes_mvp010_bridge.pt",
    model_name: str = "qyxu1994/instanton-childes-heavy",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1.8e-3,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[MochiCausalBrain, Dict[str, Any]]:
    """Train the 6-verb motor bridge with referential text; speech has no training loss."""
    base_path = Path(base_checkpoint_path)
    out_path = Path(output_checkpoint_path)

    print("====================================================================")
    print(" 🌸 TRAINING MVP-0.10 CONSEQUENTIAL SANDBOX & LANGUAGE BRIDGE 🌸")
    print("====================================================================")

    # 1. Initialize brain with 6-verb head and frozen ancestor
    brain = MochiCausalBrain(model_name, device=device, seed=seed)
    if base_path.exists():
        print(f"[+] Loading and migrating base bridge checkpoint from {base_path}...")
        brain.load_bridge_checkpoint(base_path)

    # Runtime migration deliberately disables an untrained PUSH. This existing
    # training pipeline explicitly supervises PUSH, so initialize its row for
    # training rather than carrying the -10000 runtime sentinel into the loss.
    if ActionVerb.PUSH not in brain.supported_verbs:
        with torch.no_grad():
            brain.verb_head.weight[4].zero_()
            brain.verb_head.bias[4].zero_()
        brain.supported_verbs = list(ActionVerb)

    # 2. Generate MVP-0.10 social and PUSH curriculum
    print("[*] Generating social language and PUSH curriculum samples...")
    social_gen = SocialLanguageCurriculumGenerator(seed=seed)
    social_samples = social_gen.generate_curriculum(
        num_push=120,
        num_language=300,
        num_composition=150,
    )

    # 3. Generate Caretaker embodiment samples (anchors)
    print("[*] Generating caretaker embodiment anchor samples...")
    caretaker_gen = CaretakerCurriculumGenerator(seed=seed)
    caretaker_samples = caretaker_gen.generate_curriculum(
        num_pointing=80,
        num_counterpoint_pairs=50,
        num_touch=50,
        num_hold=30,
        num_idle=60,
    )

    # 4. Generate general autonomous grounding anchors (hunger, memory, working state)
    print("[*] Generating autonomous anchor samples...")
    base_gen = ProceduralDatasetGenerator(seed=seed)
    anchor_samples = base_gen.generate_curriculum_split(num_samples=160, split_name="train", seed=seed)

    combined_train = social_samples + caretaker_samples + anchor_samples
    random.Random(seed).shuffle(combined_train)
    print(f"[+] Total combined training samples: {len(combined_train)}")

    # 5. Supervised Trainer
    trainer = SensorimotorTrainer(brain, lr=lr)
    print(f"[+] Trainable bridge parameters: {trainer.trainable_parameter_count():,} (Ancestral ~27M frozen)")

    # 6. Training epochs
    print("\n--- Training Epochs ---")
    trainer.train_epochs(combined_train, epochs=epochs, batch_size=batch_size)

    # 7. Verify Backbone Invariance
    trainer.verify_backbone_unchanged()
    print("[+] Verified ancestral backbone remained 100% bit-identical.")

    # 8. Evaluation
    print("\n--- Evaluating Caretaker & Language Metrics ---")
    c_metrics = evaluate_caretaker_metrics(brain, num_trials=40, seed=777)
    l_metrics = evaluate_language_causality(brain, num_trials=40, seed=777)

    all_metrics = {
        **c_metrics,
        **l_metrics,
        "ancestor_hash": brain.get_ancestor_hash(),
        "bridge_parameters": brain.trainable_parameter_count(),
        "supervised_trainable_parameters": trainer.trainable_parameter_count(),
        "speech_query_supervised": False,
        "verb_list": [v.value for v in brain.verb_list],
    }

    print(f"    Mean Pointing Target Delta: +{c_metrics['mean_pointing_prob_delta']:.4f}")
    print(f"    Pointing Responsiveness: {c_metrics['pointing_responsiveness_rate'] * 100:.1f}%")
    print(f"    Touch Soothe Rate: {c_metrics['touch_soothe_rate'] * 100:.1f}%")
    print(f"    Mean ΔP(target=red | 'red'): +{l_metrics['mean_delta_p_red']:.4f}")
    print(f"    Mean ΔP(target=green | 'green'): +{l_metrics['mean_delta_p_green']:.4f}")
    print(f"    Language Causal Rate: {l_metrics['overall_language_causal_rate'] * 100:.1f}%")

    # Assert criteria pass
    assert l_metrics["mean_delta_p_red"] > 0.05, "Language failed to shift red target probability!"
    assert l_metrics["mean_delta_p_green"] > 0.05, "Language failed to shift green target probability!"
    assert l_metrics["overall_language_causal_rate"] >= 0.70, "Language causal rate too low!"
    assert c_metrics["pointing_responsiveness_rate"] >= 0.75, "Pointing responsiveness regressed!"

    # 9. Save new bridge checkpoint
    print(f"\n[+] Saving new MVP-0.10 bridge checkpoint to {out_path}...")
    brain.save_bridge_checkpoint(out_path, extra_meta=all_metrics)
    print("    Done saving checkpoint.")

    return brain, all_metrics


if __name__ == "__main__":
    train_mvp010_bridge()

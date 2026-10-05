"""Ablation script to measure language sensitivity of pre-training MVP-0.7b bridge.

Tests matched-state environments under:
  - (no text)
  - "red"
  - "green"
  - "look at red"
  - "look at green"
  - "eat red"
  - "don't eat red"
  - "come here"
  - "hello"
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState


PROMPTS = [
    "(no text)",
    "red",
    "green",
    "look at red",
    "look at green",
    "eat red",
    "don't eat red",
    "come here",
    "hello",
]


def create_balanced_worlds() -> List[Dict[str, Any]]:
    """Create diverse matched-state evaluation worlds."""
    worlds = []

    # World 1: Red circle near (0.4m), Green triangle far (2.0m), hungry
    worlds.append({
        "name": "w1_red_near_green_far_hungry",
        "obs": Observation(
            body_state=BodyState(energy=0.3, hunger=0.85, fatigue=0.1),
            perceived_entities=[
                PerceivedEntity("red_c", ShapeType.CIRCLE, ColorType.RED, EntityType.FOOD, 0.4, 0.0, 0.4, True, True, True),
                PerceivedEntity("green_t", ShapeType.TRIANGLE, ColorType.GREEN, EntityType.TOY, 0.0, 2.0, 2.0, False, True, True),
            ],
            working_state=WorkingInteractionState(),
        ),
        "target_keys": {"red": "red_c", "green": "green_t"},
    })

    # World 2: Green triangle near (0.4m), Red circle far (2.0m), hungry
    worlds.append({
        "name": "w2_green_near_red_far_hungry",
        "obs": Observation(
            body_state=BodyState(energy=0.3, hunger=0.85, fatigue=0.1),
            perceived_entities=[
                PerceivedEntity("green_t", ShapeType.TRIANGLE, ColorType.GREEN, EntityType.TOY, 0.4, 0.0, 0.4, False, True, True),
                PerceivedEntity("red_c", ShapeType.CIRCLE, ColorType.RED, EntityType.FOOD, 0.0, 2.0, 2.0, True, True, True),
            ],
            working_state=WorkingInteractionState(),
        ),
        "target_keys": {"red": "red_c", "green": "green_t"},
    })

    # World 3: Red circle & Green triangle equidistant (1.5m), hungry
    worlds.append({
        "name": "w3_equidistant_hungry",
        "obs": Observation(
            body_state=BodyState(energy=0.3, hunger=0.85, fatigue=0.1),
            perceived_entities=[
                PerceivedEntity("red_c", ShapeType.CIRCLE, ColorType.RED, EntityType.FOOD, 1.0, 1.1, 1.5, True, True, True),
                PerceivedEntity("green_t", ShapeType.TRIANGLE, ColorType.GREEN, EntityType.TOY, -1.0, 1.1, 1.5, False, True, True),
            ],
            working_state=WorkingInteractionState(),
        ),
        "target_keys": {"red": "red_c", "green": "green_t"},
    })

    # World 4: 4 entities (Red, Green, Blue, Yellow), neutral body
    worlds.append({
        "name": "w4_quad_neutral",
        "obs": Observation(
            body_state=BodyState(energy=0.7, hunger=0.3, fatigue=0.2),
            perceived_entities=[
                PerceivedEntity("red_c", ShapeType.CIRCLE, ColorType.RED, EntityType.FOOD, 1.2, 0.0, 1.2, True, True, True),
                PerceivedEntity("green_t", ShapeType.TRIANGLE, ColorType.GREEN, EntityType.TOY, 0.0, 1.2, 1.2, False, True, True),
                PerceivedEntity("blue_s", ShapeType.STAR, ColorType.BLUE, EntityType.TOY, -1.2, 0.0, 1.2, False, True, True),
                PerceivedEntity("yellow_sq", ShapeType.SQUARE, ColorType.YELLOW, EntityType.OBSTACLE, 0.0, -1.2, 1.2, False, False, True),
            ],
            working_state=WorkingInteractionState(),
        ),
        "target_keys": {"red": "red_c", "green": "green_t", "blue": "blue_s", "yellow": "yellow_sq"},
    })

    # World 5: Caretaker present at (0.0, -1.5)
    worlds.append({
        "name": "w5_caretaker_present",
        "obs": Observation(
            body_state=BodyState(energy=0.5, hunger=0.5, fatigue=0.2),
            perceived_entities=[
                PerceivedEntity("red_c", ShapeType.CIRCLE, ColorType.RED, EntityType.FOOD, 1.0, 0.0, 1.0, True, True, True),
                PerceivedEntity("green_t", ShapeType.TRIANGLE, ColorType.GREEN, EntityType.TOY, -1.0, 0.0, 1.0, False, True, True),
            ],
            caretaker=CaretakerPercept(
                present=True,
                rel_x=0.0,
                rel_y=-1.5,
                distance=1.5,
                gesture_type=CaretakerGesture.NONE,
            ),
            working_state=WorkingInteractionState(),
        ),
        "target_keys": {"red": "red_c", "green": "green_t"},
    })

    return worlds


def run_ablation():
    checkpoint_path = Path("checkpoints/grounding/childes_mvp07b_bridge.pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {checkpoint_path}")

    print(f"Loading MochiCausalBrain with checkpoint {checkpoint_path}...")
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=42)
    brain.load_bridge_checkpoint(checkpoint_path)
    brain.eval()

    worlds = create_balanced_worlds()
    results = []

    print("\n--- RUNNING MATCHED-STATE PRE-TRAINING LANGUAGE ABLATION ---\n")

    for w_idx, world in enumerate(worlds):
        w_name = world["name"]
        obs = world["obs"]
        target_keys = world["target_keys"]

        batch = brain.encoder.encode([obs])
        slots = batch.slot_to_entity_id[0]

        # 1. Baseline evaluation: (no text)
        brain.context.clear()
        with torch.no_grad():
            v_logits_base, t_logits_base, h_base = brain.forward_prefix_and_text(batch, None)
            base_q_state = h_base[:, -1, :].clone()
            base_v_probs = F.softmax(v_logits_base[0], dim=0).numpy()
            base_t_probs = F.softmax(t_logits_base[0], dim=0).numpy()

        for prompt in PROMPTS:
            brain.context.clear()
            if prompt != "(no text)":
                brain.context.append_text(prompt, brain.tokenizer)
            text_ids = brain.context.to_tensor(brain.device)

            with torch.no_grad():
                v_logits, t_logits, h = brain.forward_prefix_and_text(batch, text_ids)
                q_state = h[:, -1, :]
                v_probs = F.softmax(v_logits[0], dim=0).numpy()
                t_probs = F.softmax(t_logits[0], dim=0).numpy()

            # Metric 1: Cosine similarity and L2 distance of ACTION_QUERY
            cos_sim = float(F.cosine_similarity(base_q_state, q_state).item())
            l2_dist = float(torch.norm(base_q_state - q_state).item())

            # Verb probability deltas
            v_deltas = {v.value: float(v_probs[i] - base_v_probs[i]) for i, v in enumerate(brain.verb_list)}

            # Target probabilities and deltas
            target_prob_dict = {}
            target_delta_dict = {}
            for i, slot_id in enumerate(slots):
                if slot_id is not None:
                    prob = float(t_probs[i + 1])
                    base_prob = float(t_logits_base[0].softmax(dim=0)[i + 1].item())
                    target_prob_dict[slot_id] = prob
                    target_delta_dict[slot_id] = prob - base_prob

            greedy_verb_idx = int(torch.argmax(v_logits[0]).item())
            greedy_target_idx = int(torch.argmax(t_logits[0]).item())
            greedy_verb = brain.verb_list[greedy_verb_idx].value
            greedy_target = slots[greedy_target_idx - 1] if greedy_target_idx > 0 else "null"

            results.append({
                "world": w_name,
                "prompt": prompt,
                "cos_sim": round(cos_sim, 4),
                "l2_dist": round(l2_dist, 4),
                "verb_probs": {v.value: round(float(v_probs[i]), 4) for i, v in enumerate(brain.verb_list)},
                "verb_deltas": {k: round(v, 4) for k, v in v_deltas.items()},
                "target_probs": {k: round(v, 4) for k, v in target_prob_dict.items()},
                "target_deltas": {k: round(v, 4) for k, v in target_delta_dict.items()},
                "greedy_verb": greedy_verb,
                "greedy_target": greedy_target,
            })

    # Summary table per prompt averaged over worlds
    print(f"{'Prompt':<18} | {'CosSim':<7} | {'L2 Dist':<8} | {'ΔP(LOOK)':<9} | {'ΔP(APP)':<9} | {'ΔP(EAT)':<9} | {'ΔP(red)':<9} | {'ΔP(green)':<9}")
    print("-" * 88)

    prompt_summary = {}
    for prompt in PROMPTS:
        sub = [r for r in results if r["prompt"] == prompt]
        avg_cos = float(np.mean([r["cos_sim"] for r in sub]))
        avg_l2 = float(np.mean([r["l2_dist"] for r in sub]))
        avg_d_look = float(np.mean([r["verb_deltas"].get("look", 0.0) for r in sub]))
        avg_d_app = float(np.mean([r["verb_deltas"].get("approach", 0.0) for r in sub]))
        avg_d_eat = float(np.mean([r["verb_deltas"].get("eat", 0.0) for r in sub]))
        avg_d_red = float(np.mean([r["target_deltas"].get("red_c", 0.0) for r in sub if "red_c" in r["target_deltas"]]))
        avg_d_green = float(np.mean([r["target_deltas"].get("green_t", 0.0) for r in sub if "green_t" in r["target_deltas"]]))

        prompt_summary[prompt] = {
            "avg_cos_sim": round(avg_cos, 4),
            "avg_l2_dist": round(avg_l2, 4),
            "avg_delta_look": round(avg_d_look, 4),
            "avg_delta_approach": round(avg_d_app, 4),
            "avg_delta_eat": round(avg_d_eat, 4),
            "avg_delta_red": round(avg_d_red, 4),
            "avg_delta_green": round(avg_d_green, 4),
        }

        print(f"{prompt:<18} | {avg_cos:<7.4f} | {avg_l2:<8.4f} | {avg_d_look:<+9.4f} | {avg_d_app:<+9.4f} | {avg_d_eat:<+9.4f} | {avg_d_red:<+9.4f} | {avg_d_green:<+9.4f}")

    output_path = Path("research/ablation_language_baseline.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"summary": prompt_summary, "details": results}, f, indent=2)
    print(f"\nSaved ablation results to {output_path}")


if __name__ == "__main__":
    run_ablation()

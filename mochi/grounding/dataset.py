"""Procedural dataset generation for frozen-ancestor sensorimotor grounding."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.memory.engram import (
    ConsolidationState,
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState


@dataclass
class GroundingSample:
    """Structured supervised example for frozen-ancestor sensorimotor training."""

    sample_id: str
    curriculum_family: str
    world_seed: int
    observation: Observation
    retrieved_memories: List[Engram]
    target_verb: ActionVerb
    target_slot: int  # 0 for null target, 1..N for entity slot index
    target_id: Optional[str]
    teacher_reason: str
    dialogue_text: Optional[str] = None
    dialogue_token_ids: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "curriculum_family": self.curriculum_family,
            "world_seed": self.world_seed,
            "observation": self.observation.to_dict(),
            "retrieved_memories": [m.to_dict() for m in self.retrieved_memories],
            "target_verb": self.target_verb.value,
            "target_slot": self.target_slot,
            "target_id": self.target_id,
            "teacher_reason": self.teacher_reason,
            "dialogue_text": self.dialogue_text,
            "dialogue_token_ids": self.dialogue_token_ids,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GroundingSample:
        obs = Observation.from_dict(data["observation"])
        mems = [Engram.from_dict(m) for m in data.get("retrieved_memories", [])]
        return cls(
            sample_id=data["sample_id"],
            curriculum_family=data["curriculum_family"],
            world_seed=data["world_seed"],
            observation=obs,
            retrieved_memories=mems,
            target_verb=ActionVerb(data["target_verb"]),
            target_slot=data["target_slot"],
            target_id=data.get("target_id"),
            teacher_reason=data.get("teacher_reason", ""),
            dialogue_text=data.get("dialogue_text"),
            dialogue_token_ids=data.get("dialogue_token_ids"),
        )


class ProceduralDatasetGenerator:
    """Generates balanced, procedural worlds with randomized appearance->outcome mappings."""

    COMPOSITIONAL_TRAIN_PAIRS = [
        (ShapeType.CIRCLE, ColorType.RED),
        (ShapeType.SQUARE, ColorType.BLUE),
        (ShapeType.STAR, ColorType.GREEN),
        (ShapeType.TRIANGLE, ColorType.YELLOW),
        (ShapeType.CIRCLE, ColorType.BLUE),
        (ShapeType.SQUARE, ColorType.GREEN),
    ]

    COMPOSITIONAL_TEST_PAIRS = [
        (ShapeType.CIRCLE, ColorType.YELLOW),
        (ShapeType.SQUARE, ColorType.RED),
        (ShapeType.STAR, ColorType.BLUE),
        (ShapeType.TRIANGLE, ColorType.GREEN),
    ]

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.teacher = InformationLimitedTeacher()
        self.encoder = SensoryEncoder(max_entities=8)

    def _make_entity(
        self,
        eid: str,
        shape: ShapeType,
        color: ColorType,
        rel_x: float,
        rel_y: float,
    ) -> PerceivedEntity:
        dist = (rel_x**2 + rel_y**2) ** 0.5
        return PerceivedEntity(
            id=eid,
            shape=shape,
            color=color,
            entity_type=EntityType.TOY,  # Neural inputs never see entity_type
            rel_x=round(rel_x, 3),
            rel_y=round(rel_y, 3),
            distance=round(dist, 3),
            is_edible=False,
            is_movable=True,
            is_inspectable=True,
        )

    def _make_engram(
        self,
        entity: PerceivedEntity,
        outcome_type: str,
        engram_id: str,
    ) -> Engram:
        """Create an engram recording an earlier experience with a matching entity."""
        features = build_perceptual_features(entity)
        body_before = {"energy": 0.4, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5}

        if outcome_type == "useful":
            outcome = {"delta_energy": 0.3, "delta_hunger": -0.5, "reward": 1.0}
        elif outcome_type == "harmful":
            outcome = {"delta_energy": -0.2, "delta_hunger": 0.1, "reward": -1.0}
        else:
            outcome = {"delta_energy": 0.0, "delta_hunger": 0.0, "reward": 0.0}

        obs_dummy = Observation(
            body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.5),
            perceived_entities=[entity],
        )
        key = build_retrieval_key(obs_dummy, target_entity=entity)

        content = EngramContent(
            perceptual_features=features,
            body_state_before=body_before,
            action_verb="EAT",
            outcome_delta=outcome,
            target_id=entity.id,
        )
        metadata = EngramMetadata(
            timestamp=1,
            salience=0.8 if outcome_type != "neutral" else 0.2,
            strength=0.9,
            consolidation_state=ConsolidationState.CONSOLIDATED,
        )
        return Engram.create(key=key, content=content, metadata=metadata, engram_id=engram_id)

    def generate_curriculum_split(
        self,
        num_samples: int,
        split_name: str = "train",
        seed: Optional[int] = None,
    ) -> List[GroundingSample]:
        """Generate a balanced split across all 6 curriculum families."""
        if seed is not None:
            self.rng = random.Random(seed)

        samples: List[GroundingSample] = []
        is_compositional_eval = (split_name == "compositional_eval")

        families = [
            "body_conditioned",
            "geometry_sequencing",
            "memory_conditioned",
            "distractor_robustness",
            "compositional_held_out" if is_compositional_eval else "standard_exploration",
            "counterfactual",
        ]

        per_family = max(1, num_samples // len(families))
        sample_counter = 0

        for family in families:
            for _ in range(per_family):
                sample_counter += 1
                sid = f"{split_name}_{family}_{sample_counter:04d}"
                w_seed = self.rng.randint(10000, 99999)
                self.teacher.reset()

                # Select shape/color pool based on split
                if family == "compositional_held_out" or is_compositional_eval:
                    pool = self.COMPOSITIONAL_TEST_PAIRS
                else:
                    pool = self.COMPOSITIONAL_TRAIN_PAIRS

                shape, color = self.rng.choice(pool)
                working: Optional[WorkingInteractionState] = None

                # Construct scenario according to curriculum family
                if family == "geometry_sequencing":
                    # Same object appearance, varying distance (near vs far)
                    is_near = self.rng.random() < 0.5
                    dist = 0.5 if is_near else 2.5
                    body = BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.3)
                    ent = self._make_entity("e1", shape, color, dist, 0.0)
                    entities = [ent]
                    # Give memory that this object is useful
                    mem = self._make_engram(ent, "useful", "eng_1")
                    memories = [mem]

                elif family == "body_conditioned":
                    # Same entity & memory, different body states (hungry vs fatigue vs satiated)
                    cond = self.rng.choice(["hungry", "fatigued", "satiated"])
                    if cond == "hungry":
                        body = BodyState(energy=0.3, hunger=0.9, fatigue=0.1, curiosity=0.2)
                    elif cond == "fatigued":
                        body = BodyState(energy=0.2, hunger=0.5, fatigue=0.95, curiosity=0.1)
                    else:
                        body = BodyState(energy=0.9, hunger=0.1, fatigue=0.0, curiosity=0.8)

                    ent = self._make_entity("e1", shape, color, 0.5, 0.0)
                    entities = [ent]
                    mem = self._make_engram(ent, "useful", "eng_1")
                    memories = [mem]

                elif family == "memory_conditioned":
                    # Same entity and hunger, different memories (useful vs harmful vs none)
                    cond = self.rng.choice(["useful", "harmful", "none"])
                    body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.3)
                    ent = self._make_entity("e1", shape, color, 0.5, 0.0)
                    entities = [ent]
                    if cond == "useful":
                        memories = [self._make_engram(ent, "useful", "eng_pos")]
                    elif cond == "harmful":
                        memories = [self._make_engram(ent, "harmful", "eng_neg")]
                    else:
                        memories = []

                elif family == "distractor_robustness":
                    # Several entities; only one matches memory
                    body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.3)
                    target_dist = round(self.rng.uniform(0.5, 2.5), 3)
                    target_ent = self._make_entity("target", shape, color, target_dist, 0.0)
                    # Add 1 to 3 distractor entities with different shapes/colors
                    other_pool = [p for p in pool if p != (shape, color)]
                    distractors = []
                    for d_idx in range(self.rng.randint(1, 3)):
                        d_shape, d_color = self.rng.choice(other_pool)
                        d_dist = round(self.rng.uniform(0.5, 3.5), 3)
                        d_y = round(self.rng.uniform(-1.0, 1.0), 3)
                        distractors.append(
                            self._make_entity(f"dist_{d_idx}", d_shape, d_color, d_dist, d_y)
                        )
                    entities = [target_ent] + distractors
                    self.rng.shuffle(entities)  # SHUFFLE LIST ORDER TO PREVENT SHORTCUTS
                    memories = [self._make_engram(target_ent, "useful", "eng_target")]

                elif family in ("compositional_held_out", "standard_exploration"):
                    # Unknown entity: covers distant approach, contact uninspected (LOOK), and contact inspected (EAT)
                    explore_mode = self.rng.choice(["distant", "contact_uninspected", "contact_inspected"])
                    body = BodyState(energy=0.5, hunger=0.75, fatigue=0.1, curiosity=0.6)
                    if explore_mode == "distant":
                        dist = round(self.rng.uniform(0.6, 2.8), 3)
                        ent = self._make_entity("e1", shape, color, dist, 0.0)
                        working = WorkingInteractionState(contact_state=False)
                    elif explore_mode == "contact_uninspected":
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
                    entities = [ent]
                    memories = []

                else:  # counterfactual
                    # Memory contrast pair
                    body = BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.2)
                    ent = self._make_entity("e1", shape, color, 0.5, 0.0)
                    entities = [ent]
                    is_pos = self.rng.random() < 0.5
                    mem_type = "useful" if is_pos else "harmful"
                    memories = [self._make_engram(ent, mem_type, f"eng_{mem_type}")]

                if working is None:
                    working = WorkingInteractionState(contact_state=any(e.distance <= 0.25 for e in entities))

                obs = Observation(body_state=body, perceived_entities=entities, working_state=working)

                # Query information-limited teacher
                target_action, teacher_meta = self.teacher.decide(obs, memories)

                # Determine target slot index (0 for null, 1..N for entity slot index)
                # strictly aligned with SensoryEncoder's distance-sorted slot representation
                enc_batch = self.encoder.encode([obs])
                slots = enc_batch.slot_to_entity_id[0]
                target_slot = 0
                if target_action.target_id is not None and target_action.target_id in slots:
                    target_slot = slots.index(target_action.target_id) + 1

                sample = GroundingSample(
                    sample_id=sid,
                    curriculum_family=family,
                    world_seed=w_seed,
                    observation=obs,
                    retrieved_memories=memories,
                    target_verb=target_action.verb,
                    target_slot=target_slot,
                    target_id=target_action.target_id,
                    teacher_reason=teacher_meta.get("reason", ""),
                )
                samples.append(sample)

        return samples

    def generate_benchmark_suite(
        self,
        output_dir: str | Path,
        num_train: int = 600,
        num_eval: int = 150,
    ) -> Dict[str, Path]:
        """Generate and persist train, val, test, compositional, and counterfactual datasets."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        splits = {
            "train": self.generate_curriculum_split(num_train, split_name="train", seed=10001),
            "val": self.generate_curriculum_split(num_eval, split_name="val", seed=20001),
            "test": self.generate_curriculum_split(num_eval, split_name="test", seed=30001),
            "compositional_test": self.generate_curriculum_split(
                num_eval, split_name="compositional_eval", seed=40001
            ),
            "counterfactual_test": self.generate_curriculum_split(
                num_eval, split_name="counterfactual", seed=50001
            ),
        }

        paths = {}
        manifest = {"split_counts": {}, "manifest_version": "1.0"}
        for name, data in splits.items():
            p = out_path / f"{name}.jsonl"
            self.save_jsonl(data, p)
            paths[name] = p
            manifest["split_counts"][name] = len(data)

        manifest_path = out_path / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return paths

    @staticmethod
    def save_jsonl(samples: List[GroundingSample], filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s.to_dict()) + "\n")

    @staticmethod
    def load_jsonl(filepath: str | Path) -> List[GroundingSample]:
        path = Path(filepath)
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(GroundingSample.from_dict(json.loads(line)))
        return samples


def compute_dataset_statistics(samples: List[GroundingSample]) -> Dict[str, Any]:
    """Compute rich breakdown statistics across grounding samples."""
    total = len(samples)
    if total == 0:
        return {"total_samples": 0}

    verb_counts: Dict[str, int] = {}
    family_counts: Dict[str, int] = {}
    target_slot_counts: Dict[int, int] = {}
    mem_counts = {"with_memory": 0, "without_memory": 0}
    total_entities = 0

    for s in samples:
        v = s.target_verb.value
        verb_counts[v] = verb_counts.get(v, 0) + 1

        fam = s.curriculum_family
        family_counts[fam] = family_counts.get(fam, 0) + 1

        slot = s.target_slot
        target_slot_counts[slot] = target_slot_counts.get(slot, 0) + 1

        if s.retrieved_memories:
            mem_counts["with_memory"] += 1
        else:
            mem_counts["without_memory"] += 1

        total_entities += len(s.observation.perceived_entities)

    return {
        "total_samples": total,
        "verb_distribution": {
            k: {"count": v, "pct": round(v / total * 100, 1)}
            for k, v in sorted(verb_counts.items())
        },
        "family_distribution": {
            k: {"count": v, "pct": round(v / total * 100, 1)}
            for k, v in sorted(family_counts.items())
        },
        "target_slot_distribution": {
            k: {"count": v, "pct": round(v / total * 100, 1)}
            for k, v in sorted(target_slot_counts.items())
        },
        "memory_distribution": {
            k: {"count": v, "pct": round(v / total * 100, 1)}
            for k, v in mem_counts.items()
        },
        "avg_entities_per_sample": round(total_entities / total, 2),
    }

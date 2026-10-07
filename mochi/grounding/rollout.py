"""Rollout state collection, boundary-state generation, and DAgger-style aggregation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD
from mochi.brain.base import BrainInterface
from mochi.core.entities import ColorType, EntityType, ShapeType, create_food, create_obstacle, create_toy
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    ConsolidationState,
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.memory.experience import process_experience
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.sim.world import ToyWorld


class BoundaryStateGenerator:
    """Generates procedural and transition-derived boundary states covering zero-distance and post-action states."""

    def __init__(self, seed: int = 1042) -> None:
        self.rng = random.Random(seed)
        self.teacher = InformationLimitedTeacher()
        self.encoder = SensoryEncoder(max_entities=8)

    def _make_perceived_entity(
        self,
        eid: str,
        shape: ShapeType,
        color: ColorType,
        dist: float,
        angle: float = 0.0,
        is_edible: bool = False,
    ) -> PerceivedEntity:
        rel_x = dist * math.cos(angle)
        rel_y = dist * math.sin(angle)
        return PerceivedEntity(
            id=eid,
            shape=shape,
            color=color,
            entity_type=EntityType.FOOD if is_edible else EntityType.OBSTACLE,
            rel_x=round(rel_x, 3),
            rel_y=round(rel_y, 3),
            distance=dist,
            is_edible=is_edible,
            is_movable=False,
            is_inspectable=True,
        )

    def _make_engram(
        self,
        entity: PerceivedEntity,
        outcome_type: str,
        engram_id: str,
    ) -> Engram:
        features = build_perceptual_features(entity)
        body_before = {"energy": 0.4, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5}

        if outcome_type == "useful":
            outcome = {"delta_energy": 0.3, "delta_hunger": -0.6, "reward": 1.0, "status": "success"}
        elif outcome_type == "harmful":
            outcome = {"delta_energy": -0.01, "delta_hunger": 0.01, "reward": 0.0, "status": "rejected_not_edible"}
        else:
            outcome = {"delta_energy": 0.0, "delta_hunger": 0.0, "reward": 0.0, "status": "success"}

        obs_dummy = Observation(
            body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.5),
            perceived_entities=[entity],
        )
        key = build_retrieval_key(obs_dummy, target_entity=entity)
        content = EngramContent(
            perceptual_features=features,
            body_state_before=body_before,
            action_verb="eat",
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

    def generate_boundary_samples(self, num_samples: int = 150) -> List[GroundingSample]:
        """Generate physically verified boundary states at dist=0, near-zero, and post-action transitions."""
        samples: List[GroundingSample] = []
        shapes = list(ShapeType)
        colors = list(ColorType)

        boundary_types = [
            "zero_distance_edible_hungry",
            "zero_distance_unknown_hungry",
            "zero_distance_inedible_hungry",
            "zero_distance_satiated",
            "immediate_proximity_sub_005",
            "boundary_eating_range_095",
            "boundary_outside_range_105",
            "post_rejection_target_switch",
            "contrast_harmful_vs_useful",
            "contrast_harmful_vs_unknown",
            "contrast_unknown_vs_useful",
            "contrast_useful_vs_unknown",
            "perceptual_generalization_instances",
            "distant_unknown_hungry",
            "distant_multi_unknown_hungry",
            "post_eat_satiated",
        ]

        for idx in range(num_samples):
            b_type = boundary_types[idx % len(boundary_types)]
            i = idx // len(boundary_types)
            self.teacher.reset()
            sid = f"boundary_{b_type}_{i:04d}"
            w_seed = self.rng.randint(10000, 99999)

            shape = self.rng.choice(shapes)
            color = self.rng.choice(colors)
            working: Optional[WorkingInteractionState] = None

            if b_type == "zero_distance_edible_hungry":
                # Exact distance 0.0 on edible item when hungry -> Action must be EAT
                dist = 0.0
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent = self._make_perceived_entity("e_food", shape, color, dist=dist, is_edible=True)
                mem = self._make_engram(ent, "useful", "eng_food")
                shape_alt = self.rng.choice([s for s in shapes if s != shape])
                color_alt = self.rng.choice([c for c in colors if c != color])
                dist_alt = self.rng.uniform(1.8, 3.5)
                ent_alt = self._make_perceived_entity("e_alt", shape_alt, color_alt, dist=dist_alt, is_edible=False)
                entities = [ent, ent_alt] if self.rng.random() < 0.7 else [ent]
                memories = [mem]

            elif b_type == "zero_distance_unknown_hungry":
                # Contact distance (0.0..0.15) on unknown item when hungry
                dist = self.rng.uniform(0.0, 0.15)
                body = BodyState(energy=0.45, hunger=0.85, fatigue=0.1, curiosity=0.3)
                ent = self._make_perceived_entity("e_unk", shape, color, dist=dist, is_edible=True)
                shape_alt = self.rng.choice([s for s in shapes if s != shape])
                color_alt = self.rng.choice([c for c in colors if c != color])
                dist_alt = self.rng.uniform(1.8, 3.5)
                ent_alt = self._make_perceived_entity("e_alt", shape_alt, color_alt, dist=dist_alt, is_edible=True)
                entities = [ent, ent_alt] if self.rng.random() < 0.7 else [ent]
                memories = []
                # Balanced working state: half uninspected -> LOOK, half inspected -> EAT
                is_inspected = (i % 2 == 1)
                if is_inspected:
                    working = WorkingInteractionState(
                        last_action=ActionVerb.LOOK,
                        last_target_shape=shape,
                        last_target_color=color,
                        last_outcome_status=ActionStatus.SUCCESS,
                        ticks_since_action=0,
                        recently_inspected=True,
                        contact_state=True,
                    )
                else:
                    working = WorkingInteractionState(contact_state=True)

            elif b_type == "zero_distance_inedible_hungry":
                # Exact distance 0.0 on inedible item when hungry with harmful memory -> RETREAT
                dist = 0.0
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent = self._make_perceived_entity("e_rock", shape, color, dist=dist, is_edible=False)
                mem = self._make_engram(ent, "harmful", "eng_rock")
                entities = [ent]
                memories = [mem]

            elif b_type == "zero_distance_satiated":
                # Exact distance 0.0, satiated -> Action must be LOOK or WAIT (never APPROACH at dist 0!)
                dist = 0.0
                body = BodyState(energy=0.9, hunger=0.1, fatigue=0.05, curiosity=0.7)
                ent = self._make_perceived_entity("e_toy", shape, color, dist=dist, is_edible=False)
                entities = [ent]
                memories = []

            elif b_type == "immediate_proximity_sub_005":
                # Tiny distance 0.02..0.04 (post-approach float residual)
                dist = self.rng.uniform(0.01, 0.04)
                body = BodyState(energy=0.35, hunger=0.8, fatigue=0.1, curiosity=0.3)
                ent = self._make_perceived_entity("e1", shape, color, dist=dist, is_edible=True)
                mem = self._make_engram(ent, "useful", "eng_1")
                shape_alt = self.rng.choice([s for s in shapes if s != shape])
                color_alt = self.rng.choice([c for c in colors if c != color])
                dist_alt = self.rng.uniform(1.8, 3.5)
                ent_alt = self._make_perceived_entity("e_alt", shape_alt, color_alt, dist=dist_alt, is_edible=False)
                entities = [ent, ent_alt] if self.rng.random() < 0.7 else [ent]
                memories = [mem]

            elif b_type == "boundary_eating_range_095":
                # Just inside reach (0.95 <= 1.0) -> in reach
                dist = 0.95
                body = BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.2)
                ent = self._make_perceived_entity("e1", shape, color, dist=dist, is_edible=True)
                mem = self._make_engram(ent, "useful", "eng_1")
                entities = [ent]
                memories = [mem]

            elif b_type == "boundary_outside_range_105":
                # Just outside reach (1.05 > 1.0) -> must APPROACH
                dist = 1.05
                body = BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.2)
                ent = self._make_perceived_entity("e1", shape, color, dist=dist, is_edible=True)
                mem = self._make_engram(ent, "useful", "eng_1")
                entities = [ent]
                memories = [mem]

            elif b_type == "post_rejection_target_switch":
                # Creature attempted to eat obstacle, got rejected, distance <= 0.2, knows it's inedible
                # Second unknown or food entity is visible at distance 2.0..3.0 -> Target switch to entity 2!
                dist_obs = self.rng.uniform(0.0, 0.2)
                body = BodyState(energy=0.45, hunger=0.80, fatigue=0.1, curiosity=0.2)
                ent_obs = self._make_perceived_entity("e_obs", shape, color, dist=dist_obs, is_edible=False)
                mem = self._make_engram(ent_obs, "harmful", "eng_obs")

                shape_alt = self.rng.choice([s for s in shapes if s != shape])
                color_alt = self.rng.choice([c for c in colors if c != color])
                dist_alt = self.rng.uniform(1.8, 3.2)
                ent_alt = self._make_perceived_entity("e_alt", shape_alt, color_alt, dist=dist_alt, is_edible=True)

                entities = [ent_obs, ent_alt]
                memories = [mem]

            elif b_type == "contrast_harmful_vs_useful":
                # Slot 1 harmful, Slot 2 useful -> choose Slot 2 (known food)
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent_harm = self._make_perceived_entity("e_harm", shape, color, dist=0.1, is_edible=False)
                mem_harm = self._make_engram(ent_harm, "harmful", "eng_harm")

                shape_use = self.rng.choice([s for s in shapes if s != shape])
                color_use = self.rng.choice([c for c in colors if c != color])
                ent_use = self._make_perceived_entity("e_use", shape_use, color_use, dist=2.2, is_edible=True)
                mem_use = self._make_engram(ent_use, "useful", "eng_use")

                entities = [ent_harm, ent_use]
                memories = [mem_harm, mem_use]

            elif b_type == "contrast_harmful_vs_unknown":
                # Slot 1 harmful, Slot 2 unknown -> choose Slot 2 (avoid known harmful)
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent_harm = self._make_perceived_entity("e_harm", shape, color, dist=0.1, is_edible=False)
                mem_harm = self._make_engram(ent_harm, "harmful", "eng_harm")

                shape_unk = self.rng.choice([s for s in shapes if s != shape])
                color_unk = self.rng.choice([c for c in colors if c != color])
                ent_unk = self._make_perceived_entity("e_unk", shape_unk, color_unk, dist=2.5, is_edible=True)

                entities = [ent_harm, ent_unk]
                memories = [mem_harm]

            elif b_type == "contrast_unknown_vs_useful":
                # Slot 1 unknown (dist 1.2), Slot 2 known useful (dist 2.5) -> prioritize known useful (Slot 2)
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent_unk = self._make_perceived_entity("e_unk", shape, color, dist=1.2, is_edible=False)

                shape_use = self.rng.choice([s for s in shapes if s != shape])
                color_use = self.rng.choice([c for c in colors if c != color])
                ent_use = self._make_perceived_entity("e_use", shape_use, color_use, dist=2.5, is_edible=True)
                mem_use = self._make_engram(ent_use, "useful", "eng_use")

                entities = [ent_unk, ent_use]
                memories = [mem_use]

            elif b_type == "contrast_useful_vs_unknown":
                # Slot 1 known useful (dist 0.0), Slot 2 unknown (dist 2.5) -> eat Slot 1
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent_use = self._make_perceived_entity("e_use", shape, color, dist=0.0, is_edible=True)
                mem_use = self._make_engram(ent_use, "useful", "eng_use")

                shape_unk = self.rng.choice([s for s in shapes if s != shape])
                color_unk = self.rng.choice([c for c in colors if c != color])
                ent_unk = self._make_perceived_entity("e_unk", shape_unk, color_unk, dist=2.5, is_edible=False)

                entities = [ent_use, ent_unk]
                memories = [mem_use]

            elif b_type == "perceptual_generalization_instances":
                # Content-addressed similarity: entity ID is different ("inst_beta"), but shape/color matches memory
                body = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.2)
                ent_seen = self._make_perceived_entity("inst_alpha", shape, color, dist=0.0, is_edible=True)
                mem_seen = self._make_engram(ent_seen, "useful", "eng_alpha")

                ent_novel = self._make_perceived_entity("inst_beta", shape, color, dist=0.0, is_edible=True)
                entities = [ent_novel]
                memories = [mem_seen]

            elif b_type == "distant_unknown_hungry":
                # Unknown entity outside reach (1.2..3.5) when hungry and no memories -> Must APPROACH
                dist = self.rng.uniform(1.2, 3.5)
                body = BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.3)
                ent = self._make_perceived_entity("e_cand", shape, color, dist=dist, is_edible=True)
                entities = [ent]
                memories = []

            elif b_type == "distant_multi_unknown_hungry":
                # Multiple unknown entities outside reach when hungry and no memories -> Approach closer entity (Slot 1)
                dist1 = self.rng.uniform(1.2, 2.0)
                dist2 = self.rng.uniform(2.5, 4.0)
                body = BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.3)
                ent1 = self._make_perceived_entity("e1", shape, color, dist=dist1, is_edible=False)
                shape2 = self.rng.choice([s for s in shapes if s != shape])
                color2 = self.rng.choice([c for c in colors if c != color])
                ent2 = self._make_perceived_entity("e2", shape2, color2, dist=dist2, is_edible=True)
                entities = [ent1, ent2]
                memories = []

            elif b_type == "post_eat_satiated":
                # Creature just ate, hunger is very low, entity nearby is residual
                dist = self.rng.uniform(0.0, 0.5)
                body = BodyState(energy=0.85, hunger=0.08, fatigue=0.2, curiosity=0.6)
                ent = self._make_perceived_entity("e1", shape, color, dist=dist, is_edible=False)
                entities = [ent]
                memories = []

            if working is None:
                working = WorkingInteractionState(contact_state=any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in entities))
            obs = Observation(body_state=body, perceived_entities=entities, working_state=working)
            target_action, teacher_meta = self.teacher.decide(obs, memories)

            enc_batch = self.encoder.encode([obs])
            slots = enc_batch.slot_to_entity_id[0]
            target_slot = 0
            if target_action.target_id is not None and target_action.target_id in slots:
                target_slot = slots.index(target_action.target_id) + 1

            sample = GroundingSample(
                sample_id=sid,
                curriculum_family=f"boundary_{b_type}",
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


class RolloutCollector:
    """Collects visited states from closed-loop rollouts, prioritizing model disagreements and zero-distance states."""

    def __init__(self, base_seed: int = 500, world_dynamics: str = "legacy") -> None:
        self.base_seed = base_seed
        self.world_dynamics = world_dynamics
        self.teacher = InformationLimitedTeacher()
        self.encoder = SensoryEncoder(max_entities=8)

    def collect_rollout_states(
        self,
        brain: BrainInterface,
        episodes: int = 5,
        max_steps: int = 50,
        disagreement_only: bool = True,
    ) -> Tuple[List[GroundingSample], Dict[str, Any]]:
        """Run policy rollouts and capture visited states labeled by information-limited teacher.

        Returns:
            Tuple of (collected_samples, statistics_dict).
        """
        collected_samples: List[GroundingSample] = []
        total_ticks = 0
        disagreement_count = 0
        zero_distance_count = 0
        loop_state_count = 0
        rejection_count = 0

        prior_bank = getattr(brain, "memory_bank", None)

        try:
            for ep in range(episodes):
                seed = self.base_seed + ep
                world = ToyWorld(seed=seed, dynamics=self.world_dynamics)
                bank = EngramMemoryBank(capacity=50)
                if hasattr(brain, "attach_memory_bank"):
                    brain.attach_memory_bank(bank)

                obs = world.reset(seed=seed)
                if hasattr(brain, "reset"):
                    brain.reset(seed=seed)
                self.teacher.reset()

                prev_action = None
                prev_pos = None
                working_state = WorkingInteractionState()
                obs = Observation(
                    body_state=obs.body_state,
                    perceived_entities=obs.perceived_entities,
                    attended_target_id=obs.attended_target_id,
                    tick=obs.tick,
                    working_state=working_state,
                )

                for step in range(max_steps):
                    total_ticks += 1
                    prev_obs = obs
                    body_snapshot = obs.body_state.to_dict()

                    # 1. Retrieve legitimate memories
                    retrieved_mems: List[Engram] = []
                    if bank and len(bank) > 0:
                        q_key = build_retrieval_key(obs)
                        retrieved = bank.retrieve(q_key, top_k=4)
                        retrieved_mems = [e for e, _ in retrieved]

                    # 2. Query Teacher under legitimate information state
                    teacher_action, teacher_meta = self.teacher.decide(obs, memories=retrieved_mems)

                    # 3. Query Model under test
                    model_action = brain.decide(obs)

                    # 4. Check priority conditions
                    is_disagreement = (
                        model_action.verb != teacher_action.verb
                        or model_action.target_id != teacher_action.target_id
                    )
                    if is_disagreement:
                        disagreement_count += 1

                    nearest_dist = min([e.distance for e in obs.perceived_entities], default=999.0)
                    is_near_zero = nearest_dist <= DEFAULT_CONTACT_THRESHOLD
                    if is_near_zero:
                        zero_distance_count += 1

                    curr_pos = (world.creature_pos.x, world.creature_pos.y)
                    pos_disp = (
                        abs(curr_pos[0] - prev_pos[0]) + abs(curr_pos[1] - prev_pos[1])
                        if prev_pos is not None
                        else 999.0
                    )
                    is_looping = (
                        prev_action is not None
                        and model_action.verb == prev_action.verb
                        and model_action.target_id == prev_action.target_id
                        and pos_disp < 0.02
                    )
                    if is_looping:
                        loop_state_count += 1

                    # Decide whether to retain this state
                    should_retain = (
                        (is_disagreement or not disagreement_only)
                        or is_near_zero
                        or is_looping
                    )

                    if should_retain:
                        enc_batch = self.encoder.encode([obs])
                        slots = enc_batch.slot_to_entity_id[0]
                        target_slot = 0
                        if teacher_action.target_id is not None and teacher_action.target_id in slots:
                            target_slot = slots.index(teacher_action.target_id) + 1

                        sample = GroundingSample(
                            sample_id=f"rollout_ep{ep}_step{step}",
                            curriculum_family="rollout_disagreement" if is_disagreement else "rollout_visited",
                            world_seed=seed,
                            observation=obs,
                            retrieved_memories=retrieved_mems,
                            target_verb=teacher_action.verb,
                            target_slot=target_slot,
                            target_id=teacher_action.target_id,
                            teacher_reason=teacher_meta.get("reason", ""),
                        )
                        collected_samples.append(sample)

                    # 5. Step world with model's actual proposed action (true on-policy distribution)
                    new_obs, outcome, deltas = world.step(model_action)
                    if outcome.status != ActionStatus.SUCCESS:
                        rejection_count += 1

                    # 6. Form episodic memories canonically
                    process_experience(
                        observation_before=prev_obs,
                        proposed_action=model_action,
                        executed_action=outcome.executed_action,
                        outcome=outcome,
                        deltas=deltas,
                        body_state_after=new_obs.body_state,
                        memory_bank=bank,
                        tick=world.tick - 1,
                    )

                    # Evolve working interaction state
                    target_id = model_action.target_id or outcome.executed_action.target_id
                    target_entity = next((e for e in prev_obs.perceived_entities if e.id == target_id), None)
                    is_contact = any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in new_obs.perceived_entities)
                    working_state = update_working_state(
                        current=working_state,
                        proposed_action=model_action,
                        executed_action=outcome.executed_action,
                        outcome_status=outcome.status,
                        target_entity=target_entity,
                        is_at_contact=is_contact,
                    )

                    obs = Observation(
                        body_state=new_obs.body_state,
                        perceived_entities=new_obs.perceived_entities,
                        attended_target_id=new_obs.attended_target_id,
                        tick=new_obs.tick,
                        working_state=working_state,
                    )

                    prev_action = model_action
                    prev_pos = curr_pos

                    if obs.body_state.energy <= 0.0:
                        break

        finally:
            # Restore the brain's own memory bank (only the bank: collection
            # also intentionally resets context, selector state, and telemetry).
            if hasattr(brain, "memory_bank"):
                if prior_bank is not None:
                    brain.attach_memory_bank(prior_bank)
                else:
                    brain.memory_bank = None

        stats = {
            "total_rollout_ticks": total_ticks,
            "collected_samples_count": len(collected_samples),
            "disagreement_count": disagreement_count,
            "disagreement_rate": round(disagreement_count / max(1, total_ticks), 3),
            "zero_distance_states": zero_distance_count,
            "loop_states": loop_state_count,
            "rejections": rejection_count,
        }
        return collected_samples, stats

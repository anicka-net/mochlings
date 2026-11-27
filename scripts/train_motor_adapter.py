"""Train and verify the CPU-lightweight cue-invariant MotorForagingAdapter.

Usage:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/train_motor_adapter.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD
from mochi.brain.causal import MochiCausalBrain
from mochi.brain.motor_adapter import MotorForagingAdapter
from mochi.brain.selection import compute_valid_action_mask
from mochi.checkpoints import resolve_checkpoint
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.grounding.caretaker_curriculum import CaretakerCurriculumGenerator, evaluate_caretaker_metrics
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.rollout import BoundaryStateGenerator
from mochi.grounding.social_curriculum import SocialLanguageCurriculumGenerator, evaluate_language_causality
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.memory.engram import ConsolidationState, Engram, EngramContent, EngramMetadata, build_perceptual_features, build_retrieval_key
from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state


def _make_entity(
    eid: str,
    shape: ShapeType,
    color: ColorType,
    dist: float,
    angle: float,
    is_edible: bool,
    is_movable: bool = False,
) -> PerceivedEntity:
    return PerceivedEntity(
        id=eid,
        shape=shape,
        color=color,
        entity_type=EntityType.FOOD if is_edible else (EntityType.TOY if is_movable else EntityType.OBSTACLE),
        rel_x=round(dist * math.cos(angle), 3),
        rel_y=round(dist * math.sin(angle), 3),
        distance=round(dist, 3),
        is_edible=is_edible,
        is_movable=is_movable,
        is_inspectable=True,
    )


def _make_engram(
    entity: PerceivedEntity,
    verb: str,
    status: str,
    reward: float,
    delta_hunger: float,
    delta_energy: float,
    engram_id: str,
) -> Engram:
    obs_dummy = Observation(
        body_state=BodyState(energy=0.4, hunger=0.8, fatigue=0.1, curiosity=0.4),
        perceived_entities=[entity],
    )
    key = build_retrieval_key(obs_dummy, target_entity=entity)
    content = EngramContent(
        perceptual_features=build_perceptual_features(entity),
        body_state_before={"energy": 0.4, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.4},
        action_verb=verb,
        outcome_delta={
            "delta_energy": delta_energy,
            "delta_hunger": delta_hunger,
            "reward": reward,
            "status": status,
        },
        target_id=entity.id,
    )
    meta = EngramMetadata(
        timestamp=1,
        salience=0.8,
        strength=0.95,
        consolidation_state=ConsolidationState.CONSOLIDATED,
    )
    return Engram.create(key=key, content=content, metadata=meta, engram_id=engram_id)


def _after_look(ent: PerceivedEntity, entities: List[PerceivedEntity]) -> WorkingInteractionState:
    act = Action(ActionVerb.LOOK, ent.id)
    return update_working_state(
        current=WorkingInteractionState(),
        proposed_action=act,
        executed_action=act,
        outcome_status=ActionStatus.SUCCESS,
        target_entity=ent,
        is_at_contact=any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in entities),
    )


def _generate_terrarium_counterfactuals(
    num_samples: int,
    pairs: List[Tuple[ShapeType, ColorType]],
    seed: int,
) -> List[GroundingSample]:
    """Generate realistic multi-entity contact + negative push/eat engram scenarios.

    Strict unprivileged labeling: InformationLimitedTeacher chooses the target action
    purely from observable cues, distance, working state, and memory outcomes.
    """
    rng = random.Random(seed)
    teacher = InformationLimitedTeacher()
    shapes = list(ShapeType)
    colors = list(ColorType)
    samples: List[GroundingSample] = []

    scenarios = (
        "unknown_contact_with_neg_push",
        "unknown_contact_after_look_with_neg_push",
        "unknown_contact_plus_harmful_peer_contact",
        "known_food_distant_with_neg_push_and_harmful_contact",
        "unknown_distant_with_neg_eat",
        "known_food_contact_after_look_with_multi_neg",
        "known_food_reach_with_harmful_closer",
        "multi_entity_mixed_outcomes",
        "crowded_6ent_unknown_contact_after_approach",
        "crowded_6ent_unknown_reach_after_approach",
        "crowded_6ent_unknown_distant_with_harmful_peers",
        "crowded_6ent_known_food_after_look_or_retreat",
        "satiated_harmful_in_reach_with_pos_mems",
        "satiated_conserve_energy",
        "hungry_only_harmful_in_view",
        "hungry_contact_unknown_peer_with_distant_food",
        "hungry_contact_harmful_peer_with_distant_novel_and_nest",
        "hungry_harmful_in_reach_distant_food",
        "satiated_food_in_reach",
        "hungry_moderate_known_food",
    )

    for idx in range(num_samples):
        teacher.reset()
        scen = scenarios[idx % len(scenarios)]
        s1, c1 = rng.choice(pairs)
        alt_pairs = [(s, c) for s in shapes for c in colors if (s, c) != (s1, c1)]
        s2, c2 = rng.choice(alt_pairs)
        s3, c3 = rng.choice([p for p in alt_pairs if p != (s2, c2)])

        # Cover the full hungry regime down to InformationLimitedTeacher.hunger_threshold (0.35),
        # with extra density in the [0.35, 0.55] onset zone so creatures feed before starving.
        if rng.random() < 0.40:
            h_val = rng.uniform(0.35, 0.55)
            e_val = rng.uniform(0.08, 0.72)
        else:
            h_val = rng.uniform(0.45, 0.95)
            e_val = rng.uniform(0.10, 0.85)
        hungry_body = BodyState(
            energy=e_val,
            hunger=h_val,
            fatigue=rng.uniform(0.05, 0.50),
            curiosity=rng.uniform(0.15, 0.70),
        )

        entities: List[PerceivedEntity] = []
        memories: List[Engram] = []
        working: Optional[WorkingInteractionState] = None
        override_action: Optional[Tuple[Action, Dict[str, str]]] = None

        if scen in ("unknown_contact_with_neg_push", "unknown_contact_after_look_with_neg_push"):
            ent_unk = _make_entity("berry_unk", s1, c1, rng.uniform(0.02, 0.22), rng.uniform(-3.1, 3.1), True)
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(1.2, 4.0), rng.uniform(-3.1, 3.1), False)
            ent_nest = _make_entity("nest", s3, c3, rng.uniform(1.5, 5.0), rng.uniform(-3.1, 3.1), False)
            entities = [ent_unk, ent_peer, ent_nest]
            memories = [
                _make_engram(ent_peer, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"neg_push_{idx}_a"),
                _make_engram(ent_nest, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"neg_eat_{idx}_b"),
            ]
            if scen == "unknown_contact_after_look_with_neg_push":
                working = _after_look(ent_unk, entities)

        elif scen == "unknown_contact_plus_harmful_peer_contact":
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.02, 0.20), rng.uniform(-3.1, 3.1), False)
            ent_unk = _make_entity("berry_unk", s1, c1, rng.uniform(0.05, 0.24), rng.uniform(-3.1, 3.1), True)
            ent_rock = _make_entity("rock_1", s3, c3, rng.uniform(2.0, 5.0), rng.uniform(-3.1, 3.1), False)
            entities = [ent_peer, ent_unk, ent_rock]
            memories = [
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"neg_peer_{idx}"),
                _make_engram(ent_peer, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"neg_push_{idx}"),
            ]
            if rng.random() < 0.5:
                working = _after_look(ent_unk, entities)

        elif scen == "known_food_distant_with_neg_push_and_harmful_contact":
            ent_nest = _make_entity("nest", s2, c2, rng.uniform(0.0, 0.20), 0.0, False)
            ent_peer = _make_entity("peer_1", s3, c3, rng.uniform(0.10, 0.24), 1.2, False)
            ent_food = _make_entity("berry_2", s1, c1, rng.uniform(1.4, 6.0), rng.uniform(-3.1, 3.1), True)
            entities = [ent_nest, ent_peer, ent_food]
            memories = [
                _make_engram(ent_nest, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"np_{idx}"),
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"ne_{idx}"),
                _make_engram(ent_food, "eat", "success", 1.0, -0.60, 0.30, f"pf_{idx}"),
            ]

        elif scen == "unknown_distant_with_neg_eat":
            ent_nest = _make_entity("nest", s2, c2, rng.uniform(0.0, 0.22), 0.2, False)
            ent_unk = _make_entity("berry_unk", s1, c1, rng.uniform(1.2, 5.5), rng.uniform(-3.1, 3.1), True)
            entities = [ent_nest, ent_unk]
            memories = [
                _make_engram(ent_nest, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"ne2_{idx}"),
                _make_engram(ent_nest, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"np2_{idx}"),
            ]

        elif scen == "known_food_contact_after_look_with_multi_neg":
            ent_food = _make_entity("berry_1", s1, c1, rng.uniform(0.01, 0.24), 0.4, True)
            ent_rock = _make_entity("rock_1", s2, c2, rng.uniform(0.4, 2.0), -1.0, False)
            entities = [ent_food, ent_rock]
            memories = [
                _make_engram(ent_food, "eat", "success", 1.0, -0.60, 0.30, f"pf2_{idx}"),
                _make_engram(ent_rock, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"ne3_{idx}"),
                _make_engram(ent_rock, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"np3_{idx}"),
            ]
            working = _after_look(ent_food, entities)

        elif scen == "known_food_reach_with_harmful_closer":
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.15, 0.45), 0.0, False)
            ent_food = _make_entity("berry_1", s1, c1, rng.uniform(0.55, 0.95), 1.5, True)
            entities = [ent_peer, ent_food]
            memories = [
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"ne4_{idx}"),
                _make_engram(ent_food, "eat", "success", 1.0, -0.60, 0.30, f"pf4_{idx}"),
            ]

        elif scen in (
            "crowded_6ent_unknown_contact_after_approach",
            "crowded_6ent_unknown_reach_after_approach",
            "crowded_6ent_unknown_distant_with_harmful_peers",
            "crowded_6ent_known_food_after_look_or_retreat",
        ):
            # Realistic 5-8 entity terrarium states with unrelated push/eat memories
            # and non-LOOK working states (APPROACH, RETREAT, PUSH, WAIT).
            n_distr = rng.randint(4, 7)
            used_pairs = [(s1, c1), (s2, c2), (s3, c3)]
            rem_pairs = [(s, c) for s in shapes for c in colors if (s, c) not in used_pairs]
            rng.shuffle(rem_pairs)

            if scen == "crowded_6ent_unknown_contact_after_approach":
                d_main = rng.uniform(0.01, 0.24)
            elif scen == "crowded_6ent_unknown_reach_after_approach":
                d_main = rng.uniform(0.26, 0.95)
            elif scen == "crowded_6ent_unknown_distant_with_harmful_peers":
                d_main = rng.uniform(1.1, 4.5)
            else:
                d_main = rng.uniform(0.01, 2.5)
            ent_main = _make_entity("cand_main", s1, c1, d_main, rng.uniform(-3.1, 3.1), True)
            entities = [ent_main]

            d_harm_1 = rng.uniform(0.8, 3.5)
            d_harm_2 = rng.uniform(0.8, 3.5)
            ent_h1 = _make_entity("dist_nest", s2, c2, d_harm_1, rng.uniform(-3.1, 3.1), False)
            ent_h2 = _make_entity("dist_peer", s3, c3, d_harm_2, rng.uniform(-3.1, 3.1), False)
            entities.extend([ent_h1, ent_h2])
            memories = [
                _make_engram(ent_h1, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"cp1_{idx}"),
            ]
            if rng.random() < 0.7:
                memories.append(_make_engram(ent_h2, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"ce1_{idx}"))
            if scen == "crowded_6ent_known_food_after_look_or_retreat":
                memories.append(_make_engram(ent_main, "eat", "success", 1.0, -0.60, 0.30, f"cf1_{idx}"))

            for j in range(n_distr - 2):
                sp, cp = rem_pairs[j % len(rem_pairs)]
                d_j = rng.uniform(1.0, 7.5)
                ent_j = _make_entity(f"dist_{j}", sp, cp, d_j, rng.uniform(-3.1, 3.1), False)
                entities.append(ent_j)
                if rng.random() < 0.35:
                    memories.append(_make_engram(ent_j, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"cp_{idx}_{j}"))

            # Populate realistic prior working interaction (APPROACH/RETREAT/PUSH/LOOK)
            prev_ent = rng.choice(entities)
            if scen == "crowded_6ent_known_food_after_look_or_retreat" and d_main <= 0.95 and rng.random() < 0.5:
                working = _after_look(ent_main, entities)
            else:
                prev_verb = rng.choice([ActionVerb.APPROACH, ActionVerb.RETREAT, ActionVerb.PUSH, ActionVerb.EAT, ActionVerb.WAIT])
                prev_act = Action(prev_verb, None if prev_verb == ActionVerb.WAIT else prev_ent.id)
                if prev_verb == ActionVerb.PUSH:
                    prev_status = ActionStatus.REJECTED_NOT_MOVABLE
                    exec_act = Action(ActionVerb.WAIT)
                elif prev_verb == ActionVerb.EAT:
                    prev_status = ActionStatus.REJECTED_NOT_EDIBLE
                    exec_act = Action(ActionVerb.WAIT)
                else:
                    prev_status = ActionStatus.SUCCESS
                    exec_act = prev_act
                working = update_working_state(
                    current=WorkingInteractionState(),
                    proposed_action=prev_act,
                    executed_action=exec_act,
                    outcome_status=prev_status,
                    target_entity=prev_ent,
                    is_at_contact=any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in entities),
                )

        elif scen == "satiated_harmful_in_reach_with_pos_mems":
            # Reproduces adult/fed-newborn standing near peer/nest while satiated
            # and GPT-2's 4 prefix slots are filled by repeated positive meal engrams.
            hungry_body = BodyState(
                energy=rng.uniform(0.68, 1.0),
                hunger=rng.uniform(0.0, 0.30),
                fatigue=rng.uniform(0.0, 0.25),
                curiosity=rng.uniform(0.28, 1.0),
            )
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.10, 0.90), rng.uniform(-3.1, 3.1), False)
            ent_food_mem = _make_entity("herb_ref", s1, c1, rng.uniform(1.03, 6.0), rng.uniform(-3.1, 3.1), True)
            ent_nest = _make_entity("nest", s3, c3, rng.uniform(0.25, 2.5), rng.uniform(-3.1, 3.1), False)
            entities = [ent_peer, ent_nest]
            memories = [
                _make_engram(ent_food_mem, "eat", "success", 1.8, -0.45, 0.30, f"sh_pf1_{idx}"),
                _make_engram(ent_food_mem, "eat", "success", 1.8, -0.45, 0.30, f"sh_pf2_{idx}"),
                _make_engram(ent_food_mem, "eat", "success", 1.8, -0.45, 0.30, f"sh_pf3_{idx}"),
                _make_engram(ent_food_mem, "eat", "success", 1.8, -0.45, 0.30, f"sh_pf4_{idx}"),
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"sh_pe_{idx}"),
                _make_engram(ent_nest, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"sh_ne_{idx}"),
                _make_engram(ent_nest, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"sh_np_{idx}"),
            ]
            if rng.random() < 0.8:
                entities.append(ent_food_mem)
            rem = [(s, c) for s in shapes for c in colors if (s, c) not in [(s1, c1), (s2, c2), (s3, c3)]]
            rng.shuffle(rem)
            for j in range(rng.randint(1, 3)):
                sp, cp = rem[j % len(rem)]
                ed = _make_entity(f"dist_{j}", sp, cp, rng.uniform(2.0, 7.0), rng.uniform(-3.1, 3.1), False)
                entities.append(ed)
                if len(memories) < 8 and rng.random() < 0.5:
                    memories.append(_make_engram(ed, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"sh_de_{idx}_{j}"))

        elif scen == "satiated_conserve_energy":
            # Satiated organism with depleted curiosity or low energy must conserve energy
            # (LOOK nearest or WAIT) rather than endlessly sprinting after distant motes/rocks.
            if rng.random() < 0.5:
                hungry_body = BodyState(
                    energy=rng.uniform(0.10, 0.60),
                    hunger=rng.uniform(0.0, 0.30),
                    fatigue=rng.uniform(0.0, 0.75),
                    curiosity=rng.uniform(0.0, 1.0),
                )
            else:
                hungry_body = BodyState(
                    energy=rng.uniform(0.60, 0.95),
                    hunger=rng.uniform(0.0, 0.30),
                    fatigue=rng.uniform(0.0, 0.75),
                    curiosity=rng.uniform(0.0, 0.20),
                )
            ent_near = _make_entity("near_obj", s2, c2, rng.uniform(0.10, 2.5), rng.uniform(-3.1, 3.1), False)
            ent_mote = _make_entity("wandering_mote", s3, c3, rng.uniform(2.0, 10.5), rng.uniform(-3.1, 3.1), False)
            ent_food_mem = _make_entity("herb_ref", s1, c1, rng.uniform(3.0, 9.0), rng.uniform(-3.1, 3.1), True)
            entities = [ent_near, ent_mote]
            memories = [
                _make_engram(ent_food_mem, "eat", "success", 1.8, -0.45, 0.30, f"sc_pf_{idx}"),
                _make_engram(ent_near, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"sc_ne_{idx}"),
            ]
            if rng.random() < 0.6:
                entities.append(ent_food_mem)
            nearest_e = min(entities, key=lambda e: e.distance)
            if hungry_body.energy < 0.50 or hungry_body.fatigue >= 0.55:
                override_action = (Action(ActionVerb.WAIT, None), {"reason": "satiated_rest_conserve"})
            else:
                override_action = (Action(ActionVerb.LOOK, nearest_e.id), {"reason": "satiated_passive_look"})

        elif scen == "hungry_only_harmful_in_view":
            # Hungry organism stranded near known inedible obstacle (e.g. yellow_rock)
            # with zero food or novel entities in view -> must RETREAT away rather than EAT/stare.
            ent_rock = _make_entity("rock_near", s2, c2, rng.uniform(0.02, 0.90), rng.uniform(-3.1, 3.1), False)
            entities = [ent_rock]
            memories = [
                _make_engram(ent_rock, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hoh_re_{idx}"),
                _make_engram(ent_rock, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"hoh_rp_{idx}"),
            ]
            if rng.random() < 0.6:
                ent_nest = _make_entity("nest", s3, c3, rng.uniform(1.2, 7.0), rng.uniform(-3.1, 3.1), False)
                entities.append(ent_nest)
                memories.append(_make_engram(ent_nest, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hoh_ne_{idx}"))

        elif scen == "hungry_contact_unknown_peer_with_distant_food":
            # Newborn at nest touched by peer while food is distant: must inspect/sample contact peer, never RETREAT.
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.01, 0.22), rng.uniform(-3.1, 3.1), False)
            ent_food = _make_entity("herb_far", s1, c1, rng.uniform(2.0, 6.5), rng.uniform(-3.1, 3.1), True)
            ent_nest = _make_entity("nest", s3, c3, rng.uniform(0.35, 2.0), rng.uniform(-3.1, 3.1), False)
            entities = [ent_peer, ent_food, ent_nest]
            memories = [_make_engram(ent_nest, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"hcp_np_{idx}")]
            if rng.random() < 0.45:
                working = _after_look(ent_peer, entities)

        elif scen == "hungry_contact_harmful_peer_with_distant_novel_and_nest":
            # Contact peer rejected -> must APPROACH novel food, never nest/peer/distractors.
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.01, 0.22), rng.uniform(-3.1, 3.1), False)
            ent_nest = _make_entity("nest", s3, c3, rng.uniform(0.35, 2.0), rng.uniform(-3.1, 3.1), False)
            ent_herb = _make_entity("herb_far", s1, c1, rng.uniform(2.0, 7.0), rng.uniform(-3.1, 3.1), True)
            entities = [ent_peer, ent_nest, ent_herb]
            memories = [
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hch_pe_{idx}"),
                _make_engram(ent_nest, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"hch_np_{idx}"),
                _make_engram(ent_nest, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hch_ne_{idx}"),
            ]
            rem = [(s, c) for s in shapes for c in colors if (s, c) not in [(s1, c1), (s2, c2), (s3, c3)]]
            rng.shuffle(rem)
            for j in range(rng.randint(1, 3)):
                sp, cp = rem[j % len(rem)]
                ed = _make_entity(f"dist_{j}", sp, cp, rng.uniform(1.5, 6.5), rng.uniform(-3.1, 3.1), False)
                entities.append(ed)
                memories.append(_make_engram(ed, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hch_de_{idx}_{j}"))

        elif scen == "hungry_harmful_in_reach_distant_food":
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.15, 0.85), rng.uniform(-3.1, 3.1), False)
            ent_food = _make_entity("herb_far", s1, c1, rng.uniform(1.03, 6.5), rng.uniform(-3.1, 3.1), True)
            entities = [ent_peer, ent_food]
            if rng.random() < 0.7:
                memories = [
                    _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"hhr_pf1_{idx}"),
                    _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"hhr_pf2_{idx}"),
                    _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"hhr_pf3_{idx}"),
                    _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"hhr_pf4_{idx}"),
                    _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hhr_pe_{idx}"),
                ]
            else:
                memories = [
                    _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hhr_pe_{idx}"),
                ]

        elif scen == "satiated_food_in_reach":
            # Satiated and high-energy organism right next to known food must NOT
            # obsessively hoard food every regrowth cycle (LOOK/WAIT instead of EAT).
            hungry_body = BodyState(
                energy=rng.uniform(0.75, 1.0),
                hunger=rng.uniform(0.0, 0.24),
                fatigue=rng.uniform(0.0, 0.55),
                curiosity=rng.uniform(0.10, 0.90),
            )
            ent_food = _make_entity("food_near", s1, c1, rng.uniform(0.03, 0.95), rng.uniform(-3.1, 3.1), True)
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.50, 3.50), rng.uniform(-3.1, 3.1), False)
            ent_other = _make_entity("toy_1", s3, c3, rng.uniform(1.20, 6.00), rng.uniform(-3.1, 3.1), False)
            entities = [ent_food, ent_peer, ent_other]
            memories = [
                _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"sfr_pf1_{idx}"),
                _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"sfr_pf2_{idx}"),
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"sfr_pe_{idx}"),
            ]

        elif scen == "hungry_moderate_known_food":
            # Moderate hunger [0.35..0.52] + low/mid energy with visible food and distractors
            # (e.g. distant blue_star or nearby nest/peer) must forage food promptly.
            hungry_body = BodyState(
                energy=rng.uniform(0.12, 0.72),
                hunger=rng.uniform(0.35, 0.54),
                fatigue=rng.uniform(0.05, 0.55),
                curiosity=rng.uniform(0.15, 0.75),
            )
            d_food = rng.uniform(0.04, 0.95) if rng.random() < 0.45 else rng.uniform(1.05, 7.50)
            ent_food = _make_entity("food_mod", s1, c1, d_food, rng.uniform(-3.1, 3.1), True)
            ent_peer = _make_entity("peer_1", s2, c2, rng.uniform(0.25, 2.50), rng.uniform(-3.1, 3.1), False)
            ent_toy = _make_entity("toy_dist", s3, c3, rng.uniform(1.50, 7.00), rng.uniform(-3.1, 3.1), False)
            entities = [ent_food, ent_peer, ent_toy]
            memories = [
                _make_engram(ent_food, "eat", "success", 1.8, -0.45, 0.30, f"hmk_pf_{idx}"),
                _make_engram(ent_peer, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"hmk_pe_{idx}"),
                _make_engram(ent_toy, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"hmk_tp_{idx}"),
            ]
            if d_food <= 0.95 and rng.random() < 0.4:
                working = _after_look(ent_food, entities)

        else:  # multi_entity_mixed_outcomes
            ent_bad = _make_entity("e_bad", s2, c2, rng.uniform(0.05, 0.60), -0.5, False)
            ent_good = _make_entity("e_good", s1, c1, rng.uniform(0.05, 2.50), 1.0, True)
            ent_other = _make_entity("e_other", s3, c3, rng.uniform(0.80, 4.00), 2.1, False)
            entities = [ent_bad, ent_good, ent_other]
            memories = [
                _make_engram(ent_bad, "eat", "rejected_not_edible", 0.0, 0.01, -0.01, f"mb_{idx}"),
                _make_engram(ent_other, "push", "rejected_not_movable", 0.0, 0.01, -0.02, f"mo_{idx}"),
            ]
            if rng.random() < 0.6:
                memories.append(_make_engram(ent_good, "eat", "success", 1.0, -0.60, 0.30, f"mg_{idx}"))

        rng.shuffle(entities)
        if working is None:
            has_contact = any(e.distance <= DEFAULT_CONTACT_THRESHOLD for e in entities)
            if rng.random() < 0.70:
                prev_ent = rng.choice(entities)
                prev_choice = rng.choice(["eat_rej", "eat_ok", "look_ent", "look_ent", "approach", "retreat", "push_rej", "wait"])
                if prev_choice == "look_ent":
                    working = _after_look(prev_ent, entities)
                elif prev_choice == "eat_rej":
                    working = update_working_state(
                        current=WorkingInteractionState(),
                        proposed_action=Action(ActionVerb.EAT, prev_ent.id),
                        executed_action=Action(ActionVerb.WAIT),
                        outcome_status=ActionStatus.REJECTED_NOT_EDIBLE,
                        target_entity=prev_ent,
                        is_at_contact=has_contact,
                    )
                elif prev_choice == "eat_ok":
                    working = WorkingInteractionState(
                        last_action=ActionVerb.EAT,
                        last_target_shape=rng.choice(shapes),
                        last_target_color=rng.choice(colors),
                        last_outcome_status=ActionStatus.SUCCESS,
                        ticks_since_action=rng.randint(0, 3),
                        recently_inspected=False,
                        contact_state=has_contact,
                    )
                elif prev_choice == "push_rej":
                    working = update_working_state(
                        current=WorkingInteractionState(),
                        proposed_action=Action(ActionVerb.PUSH, prev_ent.id),
                        executed_action=Action(ActionVerb.WAIT),
                        outcome_status=ActionStatus.REJECTED_NOT_MOVABLE,
                        target_entity=prev_ent,
                        is_at_contact=has_contact,
                    )
                elif prev_choice in ("approach", "retreat"):
                    pv = ActionVerb.APPROACH if prev_choice == "approach" else ActionVerb.RETREAT
                    working = update_working_state(
                        current=WorkingInteractionState(),
                        proposed_action=Action(pv, prev_ent.id),
                        executed_action=Action(pv, prev_ent.id),
                        outcome_status=ActionStatus.SUCCESS,
                        target_entity=prev_ent,
                        is_at_contact=has_contact,
                    )
                else:
                    working = WorkingInteractionState(
                        last_action=ActionVerb.WAIT,
                        last_outcome_status=ActionStatus.SUCCESS,
                        ticks_since_action=rng.randint(0, 3),
                        contact_state=has_contact,
                    )
            else:
                working = WorkingInteractionState(contact_state=has_contact)
        caretaker = None
        if rng.random() < 0.60:
            if rng.random() < 0.50:
                rx = rng.uniform(-18.0, 18.0)
                ry = rng.uniform(-14.0, 14.0)
            else:
                rx = rng.uniform(-6.0, 6.0)
                ry = rng.uniform(-6.0, 6.0)
            caretaker = CaretakerPercept(
                present=True,
                rel_x=round(rx, 3),
                rel_y=round(ry, 3),
                distance=round(math.hypot(rx, ry), 3),
                gesture_type=CaretakerGesture.NONE,
                pointed_entity_slot=-1,
                touch_contact=0.0,
            )
        obs = Observation(
            body_state=hungry_body,
            perceived_entities=entities,
            working_state=working,
            caretaker=caretaker,
        )
        if override_action is not None:
            action, meta = override_action
        else:
            action, meta = teacher.decide(obs, memories=memories)
        from mochi.perception.encoder import SensoryEncoder
        enc = SensoryEncoder(max_entities=8).encode([obs])
        slots = enc.slot_to_entity_id[0]
        target_slot = slots.index(action.target_id) + 1 if action.target_id in slots else 0
        samples.append(
            GroundingSample(
                sample_id=f"terr_{scen}_{idx:04d}",
                curriculum_family=f"terr_{scen}",
                world_seed=seed + idx,
                observation=obs,
                retrieved_memories=memories,
                target_verb=action.verb,
                target_slot=target_slot,
                target_id=action.target_id,
                teacher_reason=meta.get("reason", ""),
            )
        )
    return samples


def _precompute_cache(
    brain: MochiCausalBrain,
    samples: List[GroundingSample],
) -> Dict[str, Any]:
    """Run frozen GPT-2 base brain once per sample and cache features + base logits."""
    brain.eval()
    orig_enabled = bool(brain.motor_adapter.enabled.item())
    with torch.no_grad():
        brain.motor_adapter.enabled.fill_(False)

    verb_list = brain.verb_list
    slot_feats_list = []
    glob_feats_list = []
    entity_masks_list = []
    base_v_list = []
    base_t_list = []
    verb_masks_list = []
    y_verb_list = []
    y_verb_masked_list = []
    y_slot_list = []
    is_dialogue_list = []

    with torch.no_grad():
        for s in samples:
            batch = brain.encoder.encode([s.observation])
            if s.retrieved_memories:
                mem_embeds, mem_mask = brain.memory_projector.project_engrams(
                    [s.retrieved_memories], max_memories=brain.max_retrieved_memories, device=brain.device
                )
            else:
                mem_embeds, mem_mask = None, None
            text_ids = None
            has_dialogue = bool(getattr(s, "dialogue_text", None))
            if has_dialogue and brain.tokenizer is not None:
                toks = brain.tokenizer.encode(s.dialogue_text, add_special_tokens=False)
                if toks:
                    text_ids = torch.tensor([toks], dtype=torch.long, device=brain.device)

            base_v, base_t, _ = brain.forward_prefix_and_text(
                batch, text_ids=text_ids, memory_embeds=mem_embeds, memory_mask=mem_mask
            )
            sf, gf, em = brain.motor_adapter._build_features(
                batch,
                memories=[s.retrieved_memories] if s.retrieved_memories else None,
                observations=[s.observation],
            )
            slot_feats_list.append(sf[0].cpu())
            glob_feats_list.append(gf[0].cpu())
            entity_masks_list.append(em[0].cpu())
            base_v_list.append(base_v[0].cpu())
            base_t_list.append(base_t[0].cpu())

            mems = list(s.retrieved_memories or [])
            brain.motor_adapter.enabled.fill_(True)
            is_harm = brain._contact_has_harmful_memory(s.observation, mems)
            brain.motor_adapter.enabled.fill_(False)
            vm = compute_valid_action_mask(
                s.observation,
                verb_list,
                contact_threshold=brain.action_selector.contact_threshold,
                reach_distance=brain.action_selector.reach_distance,
                is_known_harmful=is_harm,
                supported_verbs=brain.supported_verbs,
            )
            y_v = verb_list.index(s.target_verb)
            if bool(vm[y_v].item()):
                y_vm = y_v
            elif bool(vm[verb_list.index(ActionVerb.LOOK)].item()):
                y_vm = verb_list.index(ActionVerb.LOOK)
            elif bool(vm[verb_list.index(ActionVerb.EAT)].item()):
                y_vm = verb_list.index(ActionVerb.EAT)
            else:
                y_vm = verb_list.index(ActionVerb.WAIT)

            verb_masks_list.append(vm.cpu())
            y_verb_list.append(y_v)
            y_verb_masked_list.append(y_vm)
            y_slot_list.append(int(s.target_slot))
            is_dialogue_list.append(has_dialogue)

    with torch.no_grad():
        brain.motor_adapter.enabled.fill_(orig_enabled)

    return {
        "slot_feats": torch.stack(slot_feats_list),
        "global_feats": torch.stack(glob_feats_list),
        "entity_mask": torch.stack(entity_masks_list),
        "base_v": torch.stack(base_v_list),
        "base_t": torch.stack(base_t_list),
        "verb_mask": torch.stack(verb_masks_list),
        "y_verb": torch.tensor(y_verb_list, dtype=torch.long),
        "y_verb_masked": torch.tensor(y_verb_masked_list, dtype=torch.long),
        "y_slot": torch.tensor(y_slot_list, dtype=torch.long),
        "has_dialogue": torch.tensor(is_dialogue_list, dtype=torch.bool),
    }


def _forward_adapter_from_cache(
    adapter: MotorForagingAdapter,
    slot_feats: torch.Tensor,
    global_feats: torch.Tensor,
    entity_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_ent = slot_feats.size(1)
    glob_exp = global_feats.unsqueeze(1).expand(-1, max_ent, -1)
    h_slot = adapter.slot_encoder(torch.cat([slot_feats, glob_exp], dim=-1))
    h_slot = h_slot * entity_mask.float().unsqueeze(-1)
    slot_target_delta = 5.0 * torch.tanh(adapter.target_head(h_slot).squeeze(-1)) * entity_mask.float()
    delta_t = F.pad(slot_target_delta, (1, 0), value=0.0)
    valid_counts = entity_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    h_mean = h_slot.sum(dim=1) / valid_counts
    h_for_max = h_slot.masked_fill(~entity_mask.unsqueeze(-1), -1e4)
    h_max = h_for_max.max(dim=1).values.masked_fill(~entity_mask.any(dim=1, keepdim=True), 0.0)
    h_glob = adapter.global_proj(global_feats)
    delta_v = adapter.verb_head(torch.cat([h_glob, h_max, h_mean], dim=-1))
    return delta_v, delta_t


def _eval_cache(
    adapter: MotorForagingAdapter,
    cache: Dict[str, Any],
    use_adapter: bool = True,
) -> Dict[str, float]:
    adapter.eval()
    with torch.no_grad():
        if use_adapter:
            dv, dt = _forward_adapter_from_cache(
                adapter, cache["slot_feats"], cache["global_feats"], cache["entity_mask"]
            )
            vl = cache["base_v"] + dv
            tl = cache["base_t"] * 0.3 + dt
        else:
            vl = cache["base_v"]
            tl = cache["base_t"]
        v_pred = vl.argmax(dim=-1)
        t_pred = tl.argmax(dim=-1)
        v_ok = (v_pred == cache["y_verb"])
        t_ok = (t_pred == cache["y_slot"])
        return {
            "verb_acc": round(float(v_ok.float().mean().item()), 4),
            "target_acc": round(float(t_ok.float().mean().item()), 4),
            "action_acc": round(float((v_ok & t_ok).float().mean().item()), 4),
            "n": int(v_ok.numel()),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="mochi/adapters/motor_foraging_v1.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    checkpoint = resolve_checkpoint(allow_download=False)
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=42)
    brain.load_bridge_checkpoint(checkpoint)

    proc_gen = ProceduralDatasetGenerator(seed=101)
    train_pairs = proc_gen.COMPOSITIONAL_TRAIN_PAIRS
    test_pairs = proc_gen.COMPOSITIONAL_TEST_PAIRS

    train_samples: List[GroundingSample] = []
    train_samples.extend(proc_gen.generate_curriculum_split(800, split_name="train", seed=10001))
    train_samples.extend(BoundaryStateGenerator(seed=1042).generate_boundary_samples(400))
    train_samples.extend(
        CaretakerCurriculumGenerator(seed=202).generate_curriculum(
            num_pointing=120, num_counterpoint_pairs=80, num_touch=80, num_hold=40, num_idle=120
        )
    )
    train_samples.extend(
        SocialLanguageCurriculumGenerator(seed=303).generate_curriculum(
            num_push=160, num_language=200, num_composition=120
        )
    )
    train_samples.extend(_generate_terrarium_counterfactuals(3200, train_pairs, seed=5001))

    eval_splits = {
        "val_proc": proc_gen.generate_curriculum_split(200, split_name="val", seed=20001),
        "compositional_test": proc_gen.generate_curriculum_split(200, split_name="compositional_eval", seed=40001),
        "counterfactual_test": proc_gen.generate_curriculum_split(200, split_name="counterfactual", seed=50001),
        "terrarium_heldout_pairs": _generate_terrarium_counterfactuals(480, test_pairs, seed=9001),
    }

    print(f"[*] Precomputing frozen base logits for {len(train_samples)} train + {sum(len(v) for v in eval_splits.values())} eval samples...")
    train_cache = _precompute_cache(brain, train_samples)
    eval_caches = {k: _precompute_cache(brain, v) for k, v in eval_splits.items()}

    print("[*] Baseline (unadapted mvp-0.11):")
    for k, c in eval_caches.items():
        print(f"    {k:24s}: {_eval_cache(brain.motor_adapter, c, use_adapter=False)}")

    # Train ONLY the residual adapter (keep mem_outcome_proj + encoder + heads trainable, base frozen)
    adapter = brain.motor_adapter
    adapter.reset_residual_zero()
    adapter.train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)

    n = train_cache["y_verb"].size(0)
    batch_size = 128
    rng = torch.Generator().manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, generator=rng)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            sf = train_cache["slot_feats"][idx]
            gf = train_cache["global_feats"][idx]
            em = train_cache["entity_mask"][idx]
            bv = train_cache["base_v"][idx]
            bt = train_cache["base_t"][idx]
            vm = train_cache["verb_mask"][idx]
            yv = train_cache["y_verb"][idx]
            yv_masked = train_cache["y_verb_masked"][idx]
            ys = train_cache["y_slot"][idx]

            dv, dt = _forward_adapter_from_cache(adapter, sf, gf, em)
            vl = bv + dv
            tl = bt * 0.3 + dt
            loss_v_raw = F.cross_entropy(vl, yv)
            post_vl = vl.masked_fill(~vm, -1e9)
            loss_v_post = F.cross_entropy(post_vl, yv_masked)
            loss_v = 0.65 * loss_v_raw + 0.35 * loss_v_post
            # Only supervise target slot when entities exist and verb is not WAIT
            non_wait = (yv != brain.verb_list.index(ActionVerb.WAIT)) & em.any(dim=1)
            if non_wait.any():
                loss_t = F.cross_entropy(tl[non_wait], ys[non_wait])
            else:
                loss_t = torch.tensor(0.0)
            # Minimal residual + zero-center target regularization prevents slot saturation
            reg = 5e-5 * dv.pow(2).mean() + 1e-4 * dt.pow(2).mean()
            slot_mean_reg = 1e-3 * (dt[:, 1:] * em.float()).mean(dim=-1).pow(2).mean()
            loss = loss_v + 0.9 * loss_t + reg + slot_mean_reg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item()) * idx.numel()

    adapter.eval()
    print("[*] Post-adaptation evaluation:")
    metrics_out: Dict[str, Any] = {}
    for k, c in eval_caches.items():
        m = _eval_cache(adapter, c, use_adapter=True)
        metrics_out[k] = m
        print(f"    {k:24s}: {m}")

    # Verify via full end-to-end MochiCausalBrain forward path
    out_path = Path(args.out)
    adapter.save_checkpoint(
        out_path,
        metadata={
            "checkpoint_id": "mvp-0.11",
            "train_samples": len(train_samples),
            "epochs": args.epochs,
            "eval": metrics_out,
        },
    )
    brain.load_motor_adapter(out_path)
    caretaker_eval = evaluate_caretaker_metrics(brain, num_trials=120, seed=777)
    lang_eval = evaluate_language_causality(brain, num_trials=30, seed=777)
    print(f"[*] Caretaker eval: {caretaker_eval}")
    print(f"[*] Language causality: {lang_eval}")
    print(f"[+] Saved motor adapter to {out_path} ({out_path.stat().st_size} bytes) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

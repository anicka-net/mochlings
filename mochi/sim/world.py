"""Deterministic 2D physical world simulation for Project Mochi organisms."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator
from mochi.core.entities import (
    ColorType,
    Entity,
    EntityType,
    ShapeType,
    create_food,
    create_obstacle,
    create_toy,
)
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.perception.observation import Observation, PerceivedEntity


class ToyWorld:
    """Bounded, deterministic 2D continuous simulation environment."""

    def __init__(
        self,
        width: float = 20.0,
        height: float = 20.0,
        view_distance: float = 12.0,
        reach_distance: float = 1.0,
        move_speed: float = 1.5,
        dt: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.view_distance = view_distance
        self.reach_distance = reach_distance
        self.move_speed = move_speed
        self.dt = dt
        self.seed = seed
        self.rng = random.Random(seed)

        self.tick: int = 0
        self.creature_pos: Vec2D = Vec2D(width / 2.0, height / 2.0)
        self.creature_heading: float = 0.0  # radians
        self.body_state: BodyState = BodyState()
        self.physiology: PhysiologyEngine = PhysiologyEngine()
        self.entities: Dict[str, Entity] = {}
        self.inspected_entity_ids: set[str] = set()

        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset world state deterministically."""
        if seed is not None:
            self.seed = seed
        if self.seed is not None:
            self.rng = random.Random(self.seed)

        self.tick = 0
        self.creature_pos = Vec2D(self.width / 2.0, self.height / 2.0)
        self.creature_heading = 0.0
        self.body_state = BodyState()
        self.entities.clear()
        self.inspected_entity_ids.clear()

        self._spawn_default_entities()
        return self.get_observation()

    def _spawn_default_entities(self) -> None:
        """Populate initial structured entities deterministically."""
        self.entities["food_1"] = create_food(
            entity_id="food_1",
            position=Vec2D(self.creature_pos.x + 3.0, self.creature_pos.y + 1.0),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="sweet_berry",
        )
        self.entities["food_2"] = create_food(
            entity_id="food_2",
            position=Vec2D(self.creature_pos.x - 4.0, self.creature_pos.y + 2.5),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="crisp_melon",
        )
        self.entities["toy_1"] = create_toy(
            entity_id="toy_1",
            position=Vec2D(self.creature_pos.x + 1.5, self.creature_pos.y - 3.0),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="sparkle_ball",
        )
        self.entities["obs_1"] = create_obstacle(
            entity_id="obs_1",
            position=Vec2D(self.creature_pos.x - 2.0, self.creature_pos.y - 2.0),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="wooden_block",
        )

    def get_observation(self, attended_target_id: Optional[str] = None) -> Observation:
        """Construct grounded sensory observation within perceptual limits."""
        perceived: List[PerceivedEntity] = []

        for entity in self.entities.values():
            dist = self.creature_pos.distance_to(entity.position)
            if dist <= self.view_distance:
                rel_x = entity.position.x - self.creature_pos.x
                rel_y = entity.position.y - self.creature_pos.y
                perceived.append(
                    PerceivedEntity(
                        id=entity.id,
                        shape=entity.shape,
                        color=entity.color,
                        entity_type=entity.entity_type,
                        rel_x=rel_x,
                        rel_y=rel_y,
                        distance=dist,
                        is_edible=entity.affordances.is_edible,
                        is_movable=entity.affordances.is_movable,
                        is_inspectable=entity.affordances.is_inspectable,
                    )
                )

        return Observation(
            body_state=self.body_state,
            perceived_entities=perceived,
            attended_target_id=attended_target_id,
            tick=self.tick,
        )

    def step(self, proposed_action: Action) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Advance world simulation by one tick given a proposed action."""
        # 1. Action validation & safety clamp
        executed_action, status, reason = ActionValidator.validate_and_clamp(
            proposed=proposed_action,
            creature_pos=self.creature_pos,
            entities=self.entities,
            reach_distance=self.reach_distance,
            view_distance=self.view_distance,
        )

        nutrition_gained = 0.0
        displacement = 0.0
        reward = 0.0

        # 2. Physical execution of validated action
        if executed_action.verb == ActionVerb.APPROACH and executed_action.target_id:
            target = self.entities[executed_action.target_id]
            disp = target.position - self.creature_pos
            dist = disp.norm()
            step_dist = min(self.move_speed * self.dt, dist)
            if dist > 1e-6:
                step_vec = disp.normalized() * step_dist
                self.creature_pos = (self.creature_pos + step_vec).clamp(0.0, self.width, 0.0, self.height)
                self.creature_heading = self.creature_pos.angle_to(target.position)

        elif executed_action.verb == ActionVerb.RETREAT and executed_action.target_id:
            target = self.entities[executed_action.target_id]
            disp = self.creature_pos - target.position
            step_vec = disp.normalized() * (self.move_speed * self.dt)
            self.creature_pos = (self.creature_pos + step_vec).clamp(0.0, self.width, 0.0, self.height)

        elif executed_action.verb == ActionVerb.LOOK and executed_action.target_id:
            target = self.entities[executed_action.target_id]
            self.creature_heading = self.creature_pos.angle_to(target.position)
            self.inspected_entity_ids.add(executed_action.target_id)
            reward += 0.05  # small intrinsic reinforcement for perceptual curiosity

        elif executed_action.verb == ActionVerb.EAT and executed_action.target_id:
            target = self.entities[executed_action.target_id]
            nutrition_gained = target.affordances.nutrition
            reward += 1.0 + (nutrition_gained * 2.0)
            # Remove consumed food
            del self.entities[executed_action.target_id]

        elif executed_action.verb == ActionVerb.PUSH and executed_action.target_id:
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                disp = target.position - self.creature_pos
                push_dir = disp.normalized() if disp.norm() > 1e-6 else Vec2D(1.0, 0.0)
                push_dist = 0.8
                new_pos = (target.position + push_dir * push_dist).clamp(0.0, self.width, 0.0, self.height)
                displacement = target.position.distance_to(new_pos)
                target.position = new_pos
                reward += 0.15

        # 3. Novel stimuli count for curiosity drive
        novel_count = 0
        for e_id in self.entities:
            dist = self.creature_pos.distance_to(self.entities[e_id].position)
            if dist <= self.view_distance and e_id not in self.inspected_entity_ids:
                novel_count += 1

        # 4. Physiology engine step
        self.body_state, deltas = self.physiology.step(
            current=self.body_state,
            action_verb=executed_action.verb.value,
            nutrition_gained=nutrition_gained,
            novel_stimuli_count=novel_count,
        )

        # 5. Build outcome
        outcome = ActionOutcome(
            proposed_action=proposed_action,
            executed_action=executed_action,
            status=status,
            nutrition_gained=nutrition_gained,
            displacement=displacement,
            reward=reward,
            message=reason,
        )

        self.tick += 1
        new_obs = self.get_observation(attended_target_id=executed_action.target_id)
        return new_obs, outcome, deltas

    def to_dict(self) -> Dict[str, Any]:
        """Serialize complete ground truth world state for scientific logging."""
        return {
            "tick": self.tick,
            "bounds": {"width": self.width, "height": self.height},
            "creature": {
                "position": {"x": self.creature_pos.x, "y": self.creature_pos.y},
                "heading": self.creature_heading,
                "body_state": self.body_state.to_dict(),
            },
            "entities": {eid: e.to_dict() for eid, e in self.entities.items()},
        }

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

# Supported world dynamics profiles.
#
# "legacy": the frozen pre-0.11 dynamics. Flat EAT reward, LOOK-action-based
#   novelty counting, single fixed default entity layout. All historical
#   checkpoints, recorded results, and replay tooling assume this profile and
#   must remain bit-identical under it.
# "mvp-0.11": environment dynamics milestone. Event-based novelty (newly
#   perceived entities, mirroring TerrariumHabitat), need-modulated EAT
#   reward, and seeded per-seed entity layouts.
WORLD_DYNAMICS_PROFILES = ("legacy", "mvp-0.11")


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
        dynamics: str = "legacy",
    ) -> None:
        if dynamics not in WORLD_DYNAMICS_PROFILES:
            raise ValueError(
                f"Unknown dynamics profile '{dynamics}'. Known profiles: {WORLD_DYNAMICS_PROFILES}"
            )
        self.width = width
        self.height = height
        self.view_distance = view_distance
        self.reach_distance = reach_distance
        self.move_speed = move_speed
        self.dt = dt
        self.seed = seed
        self.dynamics_profile = dynamics
        self.rng = random.Random(seed)

        self.tick: int = 0
        self.creature_pos: Vec2D = Vec2D(width / 2.0, height / 2.0)
        self.creature_heading: float = 0.0  # radians
        self.body_state: BodyState = BodyState()
        self.physiology: PhysiologyEngine = PhysiologyEngine()
        self.entities: Dict[str, Entity] = {}
        self.inspected_entity_ids: set[str] = set()
        # Entities perceived at least once (event-based novelty, mvp-0.11 profile).
        self.seen_entity_ids: set[str] = set()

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
        self.seen_entity_ids.clear()

        if self.dynamics_profile == "mvp-0.11":
            self._spawn_seeded_layout()
        else:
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

    def _spawn_seeded_layout(self) -> None:
        """Populate a deterministic, seed-dependent entity layout (mvp-0.11 profile).

        Entity counts, positions, colors, shapes, and nutrition are drawn from
        the world RNG, so each seed yields a distinct but reproducible world.
        Cue combinations stay within the curriculum's affordance-cue mapping:
        foods are red/green circles or triangles, toys are blue/yellow stars or
        squares, obstacles are yellow squares.
        """
        food_colors = (ColorType.RED, ColorType.GREEN)
        food_shapes = (ShapeType.CIRCLE, ShapeType.TRIANGLE)
        toy_colors = (ColorType.BLUE, ColorType.YELLOW)
        toy_shapes = (ShapeType.STAR, ShapeType.SQUARE)
        occupied: List[Vec2D] = []

        def _sample_position(kind: str) -> Vec2D:
            last_pos: Optional[Vec2D] = None
            for _ in range(50):
                pos = Vec2D(
                    self.rng.uniform(2.0, self.width - 2.0),
                    self.rng.uniform(2.0, self.height - 2.0),
                )
                last_pos = pos
                if pos.distance_to(self.creature_pos) < 1.5:
                    continue
                if any(pos.distance_to(other) < 1.0 for other in occupied):
                    continue
                return pos
            raise ValueError(
                f"Cannot place '{kind}' in a {self.width}x{self.height} world: no valid "
                f"position found after 50 attempts (need >=1.5m from creature and "
                f">=1.0m from {len(occupied)} existing entities). Reduce the entity "
                "counts or enlarge the world."
            )

        num_food = self.rng.randint(2, 4)
        for i in range(1, num_food + 1):
            pos = _sample_position(f"food_{i}")
            occupied.append(pos)
            self.entities[f"food_{i}"] = create_food(
                entity_id=f"food_{i}",
                position=pos,
                color=self.rng.choice(food_colors),
                shape=self.rng.choice(food_shapes),
                nutrition=round(self.rng.uniform(0.25, 0.6), 3),
                name=f"berry_{i}",
            )

        num_toy = self.rng.randint(1, 3)
        for i in range(1, num_toy + 1):
            pos = _sample_position(f"toy_{i}")
            occupied.append(pos)
            self.entities[f"toy_{i}"] = create_toy(
                entity_id=f"toy_{i}",
                position=pos,
                color=self.rng.choice(toy_colors),
                shape=self.rng.choice(toy_shapes),
                name=f"toy_{i}",
            )

        num_obs = self.rng.randint(1, 2)
        for i in range(1, num_obs + 1):
            pos = _sample_position(f"obs_{i}")
            occupied.append(pos)
            self.entities[f"obs_{i}"] = create_obstacle(
                entity_id=f"obs_{i}",
                position=pos,
                color=ColorType.YELLOW,
                shape=ShapeType.SQUARE,
                name=f"rock_{i}",
            )

    def count_novel_stimuli(self) -> int:
        """Count newly perceived entities within sensory range (event-based novelty).

        Mirrors TerrariumHabitat.count_novel_stimuli: an entity is novel exactly
        once, on the first tick it is perceived. Perceived entities are added to
        ``seen_entity_ids`` so consecutive ticks without new entities report
        zero novelty.
        """
        novel = 0
        for e_id, entity in self.entities.items():
            if e_id in self.seen_entity_ids:
                continue
            if self.creature_pos.distance_to(entity.position) <= self.view_distance:
                self.seen_entity_ids.add(e_id)
                novel += 1
        return novel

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
            base_reward = 1.0 + (nutrition_gained * 2.0)
            if self.dynamics_profile == "mvp-0.11":
                # Need-modulated reward: consumption value scales with the
                # pre-action hunger level. A fully hungry creature (hunger=1)
                # receives the legacy reward; a satiated one (hunger=0)
                # receives 25% of it.
                need_factor = 0.25 + 0.75 * self.body_state.hunger
                reward += base_reward * need_factor
            else:
                reward += base_reward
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
        if self.dynamics_profile == "mvp-0.11":
            # Event-based novelty: only entities perceived for the first
            # time this tick count, independent of the LOOK action.
            novel_count = self.count_novel_stimuli()
        else:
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
            "dynamics_profile": self.dynamics_profile,
            "creature": {
                "position": {"x": self.creature_pos.x, "y": self.creature_pos.y},
                "heading": self.creature_heading,
                "body_state": self.body_state.to_dict(),
            },
            "entities": {eid: e.to_dict() for eid, e in self.entities.items()},
            "seen_entity_ids": sorted(self.seen_entity_ids),
        }

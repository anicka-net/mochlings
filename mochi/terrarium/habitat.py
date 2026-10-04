"""Cozy terrarium habitat simulation environment for Project Mochi organisms."""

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
from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.sim.world import ToyWorld


class TerrariumHabitat(ToyWorld):
    """Compact, interactable terrarium habitat.
    
    Designed to allow frequent, natural encounters between the Mochling,
    caretaker interactions, and movable objects without lengthy empty-space wandering.
    """

    DEFAULT_WIDTH: float = 16.0
    DEFAULT_HEIGHT: float = 12.0
    DEFAULT_NEST_POS: Vec2D = Vec2D(2.5, 2.5)
    DEFAULT_NEST_RADIUS: float = 1.8

    def __init__(
        self,
        width: float = DEFAULT_WIDTH,
        height: float = DEFAULT_HEIGHT,
        view_distance: float = 12.0,
        reach_distance: float = 1.0,
        move_speed: float = 1.5,
        dt: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        # Caretaker presence state
        self.caretaker_pos = Vec2D(width / 2.0, height / 2.0)
        self.is_caretaker_touching: bool = False
        self.pointed_entity_id: Optional[str] = None
        self.held_entity_id: Optional[str] = None
        self.caretaker_gesture: CaretakerGesture = CaretakerGesture.NONE
        self.last_applied_player_seq: int = 0
        self.working_state = WorkingInteractionState()

        super().__init__(
            width=width,
            height=height,
            view_distance=view_distance,
            reach_distance=reach_distance,
            move_speed=move_speed,
            dt=dt,
            seed=seed,
        )
        self.nest_pos = Vec2D(self.DEFAULT_NEST_POS.x, self.DEFAULT_NEST_POS.y)
        self.nest_radius = self.DEFAULT_NEST_RADIUS

        # Creature starting position near nest
        self.creature_pos = Vec2D(3.5, 3.5)

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset terrarium to a fresh initial state."""
        if seed is not None:
            self.seed = seed
        if self.seed is not None:
            self.rng = random.Random(self.seed)

        self.tick = 0
        self.creature_pos = Vec2D(3.5, 3.5)
        self.creature_heading = 0.0
        self.body_state = BodyState(energy=0.55, hunger=0.75, fatigue=0.15, curiosity=0.60)
        self.entities.clear()
        self.inspected_entity_ids.clear()
        self.working_state = WorkingInteractionState()
        self.caretaker_pos = Vec2D(self.width / 2.0 if hasattr(self, "width") else 8.0, self.height / 2.0 if hasattr(self, "height") else 6.0)
        self.is_caretaker_touching = False
        self.pointed_entity_id = None
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        self.last_applied_player_seq = 0

        self._spawn_default_entities()
        return self.get_observation()

    def _spawn_default_entities(self) -> None:
        """Populate the compact terrarium with distinct interactable items."""
        # 1. Primary nutritious food: Red Sweet Berry
        self.entities["red_berry"] = create_food(
            entity_id="red_berry",
            position=Vec2D(10.5, 6.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_berry",
        )
        # 2. Inedible obstacle: Yellow Rock / Wooden Block
        self.entities["yellow_rock"] = create_obstacle(
            entity_id="yellow_rock",
            position=Vec2D(6.5, 4.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock",
        )
        # 3. Movable toy: Blue Sparkle Star
        self.entities["blue_star"] = create_toy(
            entity_id="blue_star",
            position=Vec2D(12.5, 3.5),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="blue_star",
        )
        # 4. Secondary food: Crisp Green Herb
        self.entities["green_herb"] = create_food(
            entity_id="green_herb",
            position=Vec2D(4.5, 9.0),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="green_herb",
        )

    def move_entity(self, entity_id: str, new_x: float, new_y: float) -> bool:
        """Reposition an existing entity (clamped to habitat boundaries).
        
        Preserves complete physical and sensory realism: Mochling perceives the changed
        coordinates normally on the subsequent observation tick without privileged label leakage.
        """
        if entity_id not in self.entities:
            return False

        clamped_x = max(0.5, min(self.width - 0.5, new_x))
        clamped_y = max(0.5, min(self.height - 0.5, new_y))
        self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        return True

    def spawn_entity(
        self,
        kind: str,
        shape: ShapeType | str,
        color: ColorType | str,
        x: float,
        y: float,
        entity_id: Optional[str] = None,
    ) -> str:
        """Spawn a new entity into the terrarium."""
        s_enum = ShapeType(shape) if isinstance(shape, str) else shape
        c_enum = ColorType(color) if isinstance(color, str) else color
        clamped_pos = Vec2D(
            max(0.5, min(self.width - 0.5, x)),
            max(0.5, min(self.height - 0.5, y)),
        )

        eid = entity_id or f"{kind}_{len(self.entities) + 1}"
        if kind == "food":
            ent = create_food(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                nutrition=0.40,
                name=eid,
            )
        elif kind == "obstacle":
            ent = create_obstacle(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                name=eid,
            )
        else:  # toy
            ent = create_toy(
                entity_id=eid,
                position=clamped_pos,
                color=c_enum,
                shape=s_enum,
                name=eid,
            )

        self.entities[eid] = ent
        return eid

    def begin_grab(
        self,
        entity_id: str,
        seq: int = 0,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> bool:
        """Initiate physical grab on an entity."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        if entity_id not in self.entities:
            return False
        self.held_entity_id = entity_id
        self.caretaker_gesture = CaretakerGesture.HOLD_OBJECT
        if x is not None and y is not None:
            clamped_x = max(0.5, min(self.width - 0.5, x))
            clamped_y = max(0.5, min(self.height - 0.5, y))
            self.caretaker_pos = Vec2D(clamped_x, clamped_y)
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        else:
            self.caretaker_pos = Vec2D(self.entities[entity_id].position.x, self.entities[entity_id].position.y)
        return True

    def move_grabbed(self, entity_id: str, x: float, y: float, seq: int = 0) -> bool:
        """Update position of actively grabbed entity."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.5, min(self.width - 0.5, x))
        clamped_y = max(0.5, min(self.height - 0.5, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        self.held_entity_id = entity_id
        self.caretaker_gesture = CaretakerGesture.HOLD_OBJECT

        if entity_id in self.entities:
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
            return True
        return False

    def end_grab(self, entity_id: str, x: float, y: float, seq: int = 0) -> bool:
        """Commit final position and release grabbed entity."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.5, min(self.width - 0.5, x))
        clamped_y = max(0.5, min(self.height - 0.5, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if entity_id in self.entities:
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def move_hand(self, x: float, y: float, seq: int = 0) -> None:
        """Update authoritative caretaker hand position."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.0, min(self.width, x))
        clamped_y = max(0.0, min(self.height, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if self.held_entity_id and self.held_entity_id in self.entities:
            clamped_obj_x = max(0.5, min(self.width - 0.5, x))
            clamped_obj_y = max(0.5, min(self.height - 0.5, y))
            self.entities[self.held_entity_id].position = Vec2D(clamped_obj_x, clamped_obj_y)

    def touch_mochling(self, is_touching: bool, seq: int = 0) -> None:
        """Update touch interaction state."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.is_caretaker_touching = bool(is_touching)
        if self.is_caretaker_touching:
            self.caretaker_gesture = CaretakerGesture.TOUCH
        elif self.caretaker_gesture == CaretakerGesture.TOUCH:
            self.caretaker_gesture = CaretakerGesture.NONE

    def point_at(self, entity_id: Optional[str], seq: int = 0) -> None:
        """Update pointing gesture at entity or clear pointing."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.pointed_entity_id = entity_id if entity_id else None
        if self.pointed_entity_id:
            self.caretaker_gesture = CaretakerGesture.POINT
        elif self.caretaker_gesture == CaretakerGesture.POINT:
            self.caretaker_gesture = CaretakerGesture.NONE

    def set_caretaker_presence(
        self,
        cursor_x: Optional[float] = None,
        cursor_y: Optional[float] = None,
        is_touching: Optional[bool] = None,
        pointed_entity_id: Optional[str] = None,
        seq: int = 0,
    ) -> None:
        """Update caretaker cursor position and touch state (backward compatibility)."""
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        if cursor_x is not None and cursor_y is not None:
            self.move_hand(cursor_x, cursor_y, seq=seq)
        if is_touching is not None:
            self.touch_mochling(is_touching, seq=seq)
        if pointed_entity_id is not None or pointed_entity_id == "":
            self.point_at(pointed_entity_id, seq=seq)

    def get_observation(self, attended_target_id: Optional[str] = None) -> Observation:
        """Construct grounded sensory observation within perceptual limits, including caretaker percept."""
        raw_obs = super().get_observation(attended_target_id=attended_target_id)

        # Compute structured caretaker percept
        c_dist = self.creature_pos.distance_to(self.caretaker_pos)
        rel_x = self.caretaker_pos.x - self.creature_pos.x
        rel_y = self.caretaker_pos.y - self.creature_pos.y
        touch_contact = 1.0 if (self.is_caretaker_touching and c_dist <= 1.5) else 0.0

        caretaker_percept = CaretakerPercept(
            present=True,
            rel_x=rel_x,
            rel_y=rel_y,
            distance=c_dist,
            gesture_type=self.caretaker_gesture,
            pointed_entity_slot=-1,  # Evaluated by SensoryEncoder based on distance slots
            touch_contact=touch_contact,
            pointed_entity_id=self.pointed_entity_id,
            held_entity_id=self.held_entity_id,
        )

        return Observation(
            body_state=raw_obs.body_state,
            perceived_entities=raw_obs.perceived_entities,
            attended_target_id=raw_obs.attended_target_id,
            tick=raw_obs.tick,
            working_state=self.working_state,
            caretaker=caretaker_percept,
        )

    def step_simulation(
        self, proposed_action: Action
    ) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Advance habitat simulation by one tick and evolve working interaction state."""
        prev_obs = self.get_observation()

        # Standard ToyWorld physical transition
        new_obs, outcome, deltas = self.step(proposed_action)

        # Update short-term working interaction state
        target_id = proposed_action.target_id or outcome.executed_action.target_id
        target_entity = next((e for e in prev_obs.perceived_entities if e.id == target_id), None)
        is_contact = any(e.distance <= self.reach_distance * 0.25 for e in new_obs.perceived_entities)

        self.working_state = update_working_state(
            current=self.working_state,
            proposed_action=proposed_action,
            executed_action=outcome.executed_action,
            outcome_status=outcome.status,
            target_entity=target_entity,
            is_at_contact=is_contact,
        )

        # Handle caretaker touch reaction (subtle physiological calming / gentle novelty)
        if self.is_caretaker_touching:
            c_dist = self.creature_pos.distance_to(self.caretaker_pos)
            if c_dist <= 1.5:
                # Gentle comforting touch within range
                deltas["delta_curiosity"] = deltas.get("delta_curiosity", 0.0) + 0.02
                deltas["delta_fatigue"] = deltas.get("delta_fatigue", 0.0) - 0.01
                new_curiosity = min(1.0, max(0.0, self.body_state.curiosity + 0.02))
                new_fatigue = min(1.0, max(0.0, self.body_state.fatigue - 0.01))
                self.body_state = BodyState(
                    energy=self.body_state.energy,
                    hunger=self.body_state.hunger,
                    fatigue=new_fatigue,
                    curiosity=new_curiosity,
                )

        evolved_obs = self.get_observation()
        return evolved_obs, outcome, deltas

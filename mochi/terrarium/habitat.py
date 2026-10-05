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
        walk_speed: float = 0.8,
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

        # Locomotion & motor parameters
        self.walk_speed: float = walk_speed
        self.motor_mode: str = "stopped"  # "stopped", "walking", "retreating"
        self.motor_target_id: Optional[str] = None
        self.motor_velocity: Vec2D = Vec2D(0.0, 0.0)
        self.contact_distance: float = 0.25

        # Replenishment ecology
        self.replenishment_queue: List[Dict[str, Any]] = []
        self.replenishment_counter: int = 0

        # Event-based curiosity and moving stimulus dynamics
        self.seen_entity_ids: set[str] = set()
        self.mote_velocity: Vec2D = Vec2D(0.25, 0.18)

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
        self.seen_entity_ids.clear()
        self.mote_velocity = Vec2D(0.25, 0.18)
        self.working_state = WorkingInteractionState()
        self.caretaker_pos = Vec2D(self.width / 2.0 if hasattr(self, "width") else 8.0, self.height / 2.0 if hasattr(self, "height") else 6.0)
        self.is_caretaker_touching = False
        self.pointed_entity_id = None
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        self.last_applied_player_seq = 0

        self.motor_mode = "stopped"
        self.motor_target_id = None
        self.motor_velocity = Vec2D(0.0, 0.0)
        self.replenishment_queue.clear()
        self.replenishment_counter = 0

        self._spawn_default_entities()
        return self.get_observation()

    def _spawn_default_entities(self) -> None:
        """Populate the compact terrarium with 6 distinct interactable items."""
        # 1. Primary nutritious food: Red Sweet Berry
        self.entities["red_berry"] = create_food(
            entity_id="red_berry",
            position=Vec2D(10.5, 6.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.45,
            name="red_berry",
        )
        # 2. Secondary food: Red Sweet Berry 2
        self.entities["red_berry_2"] = create_food(
            entity_id="red_berry_2",
            position=Vec2D(13.0, 8.5),
            color=ColorType.RED,
            shape=ShapeType.CIRCLE,
            nutrition=0.40,
            name="red_berry_2",
        )
        # 3. Inedible obstacle: Yellow Rock / Wooden Block
        self.entities["yellow_rock"] = create_obstacle(
            entity_id="yellow_rock",
            position=Vec2D(6.5, 4.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock",
        )
        # 4. Inedible obstacle: Yellow Rock 2
        self.entities["yellow_rock_2"] = create_obstacle(
            entity_id="yellow_rock_2",
            position=Vec2D(9.0, 2.5),
            color=ColorType.YELLOW,
            shape=ShapeType.SQUARE,
            name="yellow_rock_2",
        )
        # 5. Movable toy: Blue Sparkle Star
        self.entities["blue_star"] = create_toy(
            entity_id="blue_star",
            position=Vec2D(12.5, 3.5),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="blue_star",
        )
        # 6. Secondary food: Crisp Green Herb
        self.entities["green_herb"] = create_food(
            entity_id="green_herb",
            position=Vec2D(4.5, 9.0),
            color=ColorType.GREEN,
            shape=ShapeType.TRIANGLE,
            nutrition=0.35,
            name="green_herb",
        )
        # 7. Slow moving environmental stimulus: Wandering Star Mote
        self.entities["wandering_mote"] = create_toy(
            entity_id="wandering_mote",
            position=Vec2D(7.5, 8.5),
            color=ColorType.BLUE,
            shape=ShapeType.STAR,
            name="wandering_mote",
        )
        # 8. Nest region environmental anchor
        self.entities["nest"] = create_obstacle(
            entity_id="nest",
            position=Vec2D(self.DEFAULT_NEST_POS.x, self.DEFAULT_NEST_POS.y),
            color=ColorType.YELLOW,
            shape=ShapeType.CIRCLE,
            name="nest",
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
        nutrition: Optional[float] = None,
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
                nutrition=nutrition if nutrition is not None else 0.40,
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
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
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
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        if self.held_entity_id != entity_id:
            return False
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
        if seq > 0 and seq < self.last_applied_player_seq:
            # Stale sequence: do not update position, but if releasing matching entity, ensure release commits
            if self.held_entity_id == entity_id:
                self.held_entity_id = None
                self.caretaker_gesture = CaretakerGesture.NONE
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.5, min(self.width - 0.5, x))
        clamped_y = max(0.5, min(self.height - 0.5, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if entity_id in self.entities:
            self.entities[entity_id].position = Vec2D(clamped_x, clamped_y)
        self.held_entity_id = None
        self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def move_hand(self, x: float, y: float, seq: int = 0) -> bool:
        """Update authoritative caretaker hand position."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        clamped_x = max(0.0, min(self.width, x))
        clamped_y = max(0.0, min(self.height, y))
        self.caretaker_pos = Vec2D(clamped_x, clamped_y)
        if self.held_entity_id and self.held_entity_id in self.entities:
            clamped_obj_x = max(0.5, min(self.width - 0.5, x))
            clamped_obj_y = max(0.5, min(self.height - 0.5, y))
            self.entities[self.held_entity_id].position = Vec2D(clamped_obj_x, clamped_obj_y)
        return True

    def touch_mochling(self, is_touching: bool, seq: int = 0) -> bool:
        """Update touch interaction state."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.is_caretaker_touching = bool(is_touching)
        if self.is_caretaker_touching:
            self.caretaker_gesture = CaretakerGesture.TOUCH
        elif self.caretaker_gesture == CaretakerGesture.TOUCH:
            self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def point_at(self, entity_id: Optional[str], seq: int = 0) -> bool:
        """Update pointing gesture at entity or clear pointing."""
        if seq > 0 and seq < self.last_applied_player_seq:
            return False
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.pointed_entity_id = entity_id if entity_id else None
        if self.pointed_entity_id:
            self.caretaker_gesture = CaretakerGesture.POINT
        elif self.caretaker_gesture == CaretakerGesture.POINT:
            self.caretaker_gesture = CaretakerGesture.NONE
        return True

    def clear_caretaker_interactions(self) -> None:
        """Clear all ongoing caretaker physical manipulations upon disconnect or focus loss."""
        self.held_entity_id = None
        self.is_caretaker_touching = False
        self.pointed_entity_id = None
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

    def queue_replenishment(self, entity: Entity, delay: float = 10.0) -> None:
        """Queue replenishment of a consumed entity after a delay."""
        prefix = "red_berry" if entity.color == ColorType.RED else "green_herb"
        self.replenishment_queue.append({
            "time_left": delay,
            "kind": "food",
            "shape": entity.shape,
            "color": entity.color,
            "nutrition": entity.affordances.nutrition,
            "prefix": prefix,
        })

    def _spawn_replenished_entity(self, item: Dict[str, Any]) -> str:
        """Spawn a replenished entity with unique ID in a valid foraging location."""
        self.replenishment_counter += 1
        eid = f"{item['prefix']}_{self.replenishment_counter + 2}"
        candidate = Vec2D(10.0, 7.0)
        for _ in range(25):
            rx = self.rng.uniform(3.5, self.width - 2.0)
            ry = self.rng.uniform(2.5, self.height - 2.0)
            c = Vec2D(rx, ry)
            if c.distance_to(self.nest_pos) > (self.nest_radius + 0.8) and c.distance_to(self.creature_pos) > 1.5:
                candidate = c
                break
        return self.spawn_entity(
            kind=item["kind"],
            shape=item["shape"],
            color=item["color"],
            x=candidate.x,
            y=candidate.y,
            entity_id=eid,
            nutrition=item.get("nutrition"),
        )

    def apply_cognitive_action(
        self, proposed_action: Action
    ) -> Tuple[ActionOutcome, Dict[str, float]]:
        """Validate and dispatch a cognitive decision to physical state/motor targets.
        
        Note: Does NOT step physiology or process experience.
        Motor modes:
          - APPROACH: enters 'walking' mode towards target entity
          - RETREAT: enters 'retreating' mode away from target entity
          - LOOK: turns heading towards target, marks inspected, stops motion
          - EAT: if at contact/reach distance, consumes food, queues replenishment, stops motion
          - WAIT: halts motion
        """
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

        if executed_action.verb == ActionVerb.APPROACH and executed_action.target_id:
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                self.motor_mode = "walking"
                self.motor_target_id = executed_action.target_id
                self.creature_heading = self.creature_pos.angle_to(target.position)
            else:
                self.motor_mode = "stopped"
                self.motor_target_id = None
                self.motor_velocity = Vec2D(0.0, 0.0)

        elif executed_action.verb == ActionVerb.RETREAT and executed_action.target_id:
            if executed_action.target_id in self.entities:
                self.motor_mode = "retreating"
                self.motor_target_id = executed_action.target_id
            else:
                self.motor_mode = "stopped"
                self.motor_target_id = None
                self.motor_velocity = Vec2D(0.0, 0.0)

        elif executed_action.verb == ActionVerb.LOOK and executed_action.target_id:
            self.motor_mode = "stopped"
            self.motor_target_id = None
            self.motor_velocity = Vec2D(0.0, 0.0)
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                self.creature_heading = self.creature_pos.angle_to(target.position)
                self.inspected_entity_ids.add(executed_action.target_id)
                reward += 0.05

        elif executed_action.verb == ActionVerb.EAT and executed_action.target_id:
            self.motor_mode = "stopped"
            self.motor_target_id = None
            self.motor_velocity = Vec2D(0.0, 0.0)
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                nutrition_gained = target.affordances.nutrition
                reward += 1.0 + (nutrition_gained * 2.0)
                self.queue_replenishment(target, delay=10.0)
                del self.entities[executed_action.target_id]

        elif executed_action.verb == ActionVerb.PUSH and executed_action.target_id:
            self.motor_mode = "stopped"
            self.motor_target_id = None
            self.motor_velocity = Vec2D(0.0, 0.0)
            if executed_action.target_id in self.entities:
                target = self.entities[executed_action.target_id]
                disp = target.position - self.creature_pos
                push_dir = disp.normalized() if disp.norm() > 1e-6 else Vec2D(1.0, 0.0)
                push_dist = 0.8
                new_pos = (target.position + push_dir * push_dist).clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                displacement = target.position.distance_to(new_pos)
                target.position = new_pos
                reward += 0.15

        else:  # WAIT or unhandled
            self.motor_mode = "stopped"
            self.motor_target_id = None
            self.motor_velocity = Vec2D(0.0, 0.0)

        outcome = ActionOutcome(
            proposed_action=proposed_action,
            executed_action=executed_action,
            status=status,
            nutrition_gained=nutrition_gained,
            displacement=displacement,
            reward=reward,
            message=reason,
        )
        return outcome, {"reward": reward, "nutrition_gained": nutrition_gained, "displacement": displacement}

    def step_physics(self, dt: float) -> None:
        """Integrate continuous physical motion and replenishment timers over dt."""
        # 1. Update replenishment timers
        for item in list(self.replenishment_queue):
            item["time_left"] -= dt
            if item["time_left"] <= 0.0:
                self.replenishment_queue.remove(item)
                if len(self.entities) < 8:
                    self._spawn_replenished_entity(item)

        # 2. Continuous motor integration
        if self.motor_mode == "walking" and self.motor_target_id:
            if self.motor_target_id in self.entities:
                target = self.entities[self.motor_target_id]
                disp = target.position - self.creature_pos
                dist = disp.norm()
                if dist <= self.contact_distance:
                    # Reached contact distance
                    self.motor_mode = "stopped"
                    self.motor_velocity = Vec2D(0.0, 0.0)
                else:
                    self.creature_heading = self.creature_pos.angle_to(target.position)
                    step_dist = min(self.walk_speed * dt, dist - self.contact_distance)
                    step_dist = max(0.0, step_dist)
                    if step_dist > 1e-6 and dist > 1e-6:
                        step_vec = disp.normalized() * step_dist
                        self.creature_pos = (self.creature_pos + step_vec).clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                        self.motor_velocity = disp.normalized() * self.walk_speed
                    else:
                        self.motor_mode = "stopped"
                        self.motor_velocity = Vec2D(0.0, 0.0)
            else:
                self.motor_mode = "stopped"
                self.motor_target_id = None
                self.motor_velocity = Vec2D(0.0, 0.0)

        elif self.motor_mode == "retreating" and self.motor_target_id:
            if self.motor_target_id in self.entities:
                target = self.entities[self.motor_target_id]
                disp = self.creature_pos - target.position
                dist = disp.norm()
                if dist > 1e-6:
                    step_vec = disp.normalized() * (self.walk_speed * dt)
                    self.creature_pos = (self.creature_pos + step_vec).clamp(0.5, self.width - 0.5, 0.5, self.height - 0.5)
                    self.motor_velocity = disp.normalized() * self.walk_speed
                else:
                    self.motor_velocity = Vec2D(0.0, 0.0)
            else:
                self.motor_mode = "stopped"
                self.motor_target_id = None
                self.motor_velocity = Vec2D(0.0, 0.0)

        else:
            self.motor_mode = "stopped"
            self.motor_velocity = Vec2D(0.0, 0.0)

        # 3. Autonomous moving stimulus integration (slow wandering mote)
        if "wandering_mote" in self.entities:
            mote = self.entities["wandering_mote"]
            new_x = mote.position.x + self.mote_velocity.x * dt
            new_y = mote.position.y + self.mote_velocity.y * dt
            vx, vy = self.mote_velocity.x, self.mote_velocity.y
            if new_x <= 1.0:
                new_x = 1.0
                vx = abs(vx)
            elif new_x >= self.width - 1.0:
                new_x = self.width - 1.0
                vx = -abs(vx)
            if new_y <= 1.0:
                new_y = 1.0
                vy = abs(vy)
            elif new_y >= self.height - 1.0:
                new_y = self.height - 1.0
                vy = -abs(vy)
            self.mote_velocity = Vec2D(vx, vy)
            mote.position = Vec2D(new_x, new_y)

    def count_novel_stimuli(self) -> int:
        """Count newly perceived entities within sensory range (event-based novelty)."""
        novel_count = 0
        for e_id, ent in self.entities.items():
            dist = self.creature_pos.distance_to(ent.position)
            if dist <= self.view_distance and e_id not in self.seen_entity_ids:
                novel_count += 1
                self.seen_entity_ids.add(e_id)
        return novel_count

    def is_in_nest(self) -> bool:
        """Return True if creature position is currently within nest zone radius."""
        return self.creature_pos.distance_to(self.nest_pos) <= self.nest_radius

    def step_simulation(
        self, proposed_action: Action, dt_physics: float = 0.4
    ) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Advance habitat simulation by one cognitive tick and evolve working interaction state."""
        prev_obs = self.get_observation()

        # 1. Apply cognitive action
        outcome, action_deltas = self.apply_cognitive_action(proposed_action)

        # 2. Physics integration over dt_physics (microsteps of 0.05s)
        micro_dt = 0.05
        steps = max(1, int(round(dt_physics / micro_dt)))
        for _ in range(steps):
            self.step_physics(micro_dt)

        # 3. Novel stimuli count (event-oriented)
        novel_count = self.count_novel_stimuli()

        # 4. Physiology engine step ONCE per cognitive tick with nest recovery
        in_nest = self.is_in_nest()
        self.body_state, phys_deltas = self.physiology.step(
            current=self.body_state,
            action_verb=outcome.executed_action.verb.value,
            nutrition_gained=outcome.nutrition_gained,
            novel_stimuli_count=novel_count,
            in_nest=in_nest,
        )
        deltas = {**action_deltas, **phys_deltas}

        self.tick += 1
        new_obs = self.get_observation(attended_target_id=outcome.executed_action.target_id)

        # 5. Update working interaction state
        target_id = proposed_action.target_id or outcome.executed_action.target_id
        target_entity = next((e for e in prev_obs.perceived_entities if e.id == target_id), None)
        is_contact = any(e.distance <= self.contact_distance for e in new_obs.perceived_entities)

        self.working_state = update_working_state(
            current=self.working_state,
            proposed_action=proposed_action,
            executed_action=outcome.executed_action,
            outcome_status=outcome.status,
            target_entity=target_entity,
            is_at_contact=is_contact,
        )

        # 6. Caretaker touch reaction (subtle physiological calming / gentle novelty)
        if self.is_caretaker_touching:
            c_dist = self.creature_pos.distance_to(self.caretaker_pos)
            if c_dist <= 1.5:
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

        evolved_obs = self.get_observation(attended_target_id=outcome.executed_action.target_id)
        return evolved_obs, outcome, deltas

    def step(self, proposed_action: Action) -> Tuple[Observation, ActionOutcome, Dict[str, float]]:
        """Override ToyWorld.step to route through TerrariumHabitat's simulation step."""
        return self.step_simulation(proposed_action)

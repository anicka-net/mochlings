"""Deterministic rule-based baseline brain for Project Mochi organisms."""

from __future__ import annotations

import random
from typing import Optional

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.perception.observation import Observation


class HeuristicBrain(BrainInterface):
    """Interpretable baseline policy that prioritizes homeostatic needs.

    Useful for validating world dynamics, action dispatch, and logging in isolation.
    """

    def __init__(self, reach_distance: float = 1.0, seed: Optional[int] = None) -> None:
        self.reach_distance = reach_distance
        self.rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)

    def decide(self, observation: Observation) -> Action:
        body = observation.body_state

        # 1. Critical Fatigue: must rest
        if body.fatigue > 0.75:
            return Action(ActionVerb.WAIT)

        # 2. Hunger drive: search for edible objects
        if body.hunger > 0.35:
            edible_items = [e for e in observation.perceived_entities if e.is_edible]
            if edible_items:
                # Target nearest food
                closest_food = min(edible_items, key=lambda e: e.distance)
                if closest_food.distance <= self.reach_distance:
                    return Action(ActionVerb.EAT, target_id=closest_food.id)
                else:
                    return Action(ActionVerb.APPROACH, target_id=closest_food.id)

        # 3. Curiosity drive: inspect toys or novel objects
        if body.curiosity > 0.4:
            toys_or_items = [e for e in observation.perceived_entities if e.is_inspectable]
            if toys_or_items:
                target_item = min(toys_or_items, key=lambda e: e.distance)
                if target_item.distance > self.reach_distance * 1.5:
                    return Action(ActionVerb.APPROACH, target_id=target_item.id)
                else:
                    return Action(ActionVerb.LOOK, target_id=target_item.id)

        # 4. Default: If any entity visible, look at it; otherwise wait
        if observation.perceived_entities:
            target = min(observation.perceived_entities, key=lambda e: e.distance)
            return Action(ActionVerb.LOOK, target_id=target.id)

        return Action(ActionVerb.WAIT)

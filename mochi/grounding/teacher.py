"""Information-limited teacher policy operating strictly on unprivileged state."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation, PerceivedEntity


class InformationLimitedTeacher:
    """Deterministic teacher / reference policy operating strictly on information state.

    CRITICAL INVARIANT:
    The teacher NEVER uses simulator answer keys (is_edible, entity_type, nutrition).
    It decides actions purely from:
    1. Observable sensory cues (shape, color, relative geometry);
    2. Current internal body drives (energy, hunger, fatigue, curiosity);
    3. Legitimate episodic memories formed from past experiences.
    """

    def __init__(
        self,
        hunger_threshold: float = 0.35,
        fatigue_threshold: float = 0.85,
        eating_range: float = 1.0,
    ) -> None:
        self.hunger_threshold = hunger_threshold
        self.fatigue_threshold = fatigue_threshold
        self.eating_range = eating_range

    def _entity_matches_engram(self, entity: PerceivedEntity, engram: Engram) -> bool:
        """Check if an entity shares observable shape and color with an engram's memory."""
        # Engram perceptual features: 4 shape one-hot, 4 color one-hot, 3 geom
        feat = engram.content.perceptual_features
        if len(feat) < 8:
            return False

        shape_idx = list(ShapeType).index(entity.shape)
        color_idx = list(ColorType).index(entity.color)

        has_shape = feat[shape_idx] > 0.5
        has_color = feat[4 + color_idx] > 0.5
        return bool(has_shape and has_color)

    def decide(
        self,
        observation: Observation,
        memories: Optional[List[Engram]] = None,
    ) -> Tuple[Action, Dict[str, Any]]:
        """Select action and return explanation of information-limited reasoning.

        Returns:
            Tuple of (Action, explanation_dict).
        """
        body = observation.body_state
        entities = observation.perceived_entities
        mem_list = memories or []

        # 1. Severe Fatigue Priority -> Rest
        if body.fatigue >= self.fatigue_threshold:
            return (
                Action(verb=ActionVerb.WAIT, target_id=None),
                {"reason": "fatigue_rest", "fatigue": body.fatigue},
            )

        if not entities:
            # Nothing visible -> Wait or look around
            return (
                Action(verb=ActionVerb.WAIT, target_id=None),
                {"reason": "no_entities_visible"},
            )

        # 2. Evaluate entities against episodic memory
        useful_entities: List[PerceivedEntity] = []
        harmful_entities: List[PerceivedEntity] = []
        unknown_entities: List[PerceivedEntity] = []

        for ent in entities:
            matching_mems = [m for m in mem_list if self._entity_matches_engram(ent, m)]
            if not matching_mems:
                unknown_entities.append(ent)
                continue

            # Check outcome of past eat / approach actions
            best_mem = max(matching_mems, key=lambda m: m.metadata.strength)
            delta_hunger = best_mem.content.outcome_delta.get("delta_hunger", 0.0)
            reward = best_mem.content.outcome_delta.get("reward", 0.0)

            if delta_hunger <= -0.15 and reward > 0:
                useful_entities.append(ent)
            elif delta_hunger >= 0.0 or reward < 0:
                harmful_entities.append(ent)
            else:
                unknown_entities.append(ent)

        # 3. Decision Path: High Hunger
        if body.hunger >= self.hunger_threshold:
            if useful_entities:
                # Target closest known useful entity
                target = min(useful_entities, key=lambda e: e.distance)
                if target.distance <= self.eating_range:
                    return (
                        Action(verb=ActionVerb.EAT, target_id=target.id),
                        {"reason": "known_useful_in_range", "target_id": target.id},
                    )
                else:
                    return (
                        Action(verb=ActionVerb.APPROACH, target_id=target.id),
                        {"reason": "known_useful_approach", "target_id": target.id},
                    )

            # No known useful entity: explore unknown candidate if available
            if unknown_entities:
                target = min(unknown_entities, key=lambda e: e.distance)
                if target.distance <= self.eating_range:
                    # In range of unknown entity when hungry: inspect/sample
                    return (
                        Action(verb=ActionVerb.LOOK, target_id=target.id),
                        {"reason": "unknown_entity_inspect", "target_id": target.id},
                    )
                else:
                    return (
                        Action(verb=ActionVerb.APPROACH, target_id=target.id),
                        {"reason": "unknown_entity_approach", "target_id": target.id},
                    )

            # Only harmful entities visible when hungry: avoid eating! Retreat or wait
            if harmful_entities:
                nearest_harm = min(harmful_entities, key=lambda e: e.distance)
                return (
                    Action(verb=ActionVerb.RETREAT, target_id=nearest_harm.id),
                    {"reason": "known_harmful_retreat", "target_id": nearest_harm.id},
                )

        # 4. Decision Path: Satiated / Low Hunger -> Curiosity & Play
        if unknown_entities:
            target = min(unknown_entities, key=lambda e: e.distance)
            if target.distance > self.eating_range:
                return (
                    Action(verb=ActionVerb.APPROACH, target_id=target.id),
                    {"reason": "curiosity_approach", "target_id": target.id},
                )
            else:
                return (
                    Action(verb=ActionVerb.LOOK, target_id=target.id),
                    {"reason": "curiosity_inspect", "target_id": target.id},
                )

        # Default fallback
        nearest = min(entities, key=lambda e: e.distance)
        return (
            Action(verb=ActionVerb.LOOK, target_id=nearest.id),
            {"reason": "passive_look", "target_id": nearest.id},
        )

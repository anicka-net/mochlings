"""Information-limited teacher policy operating strictly on unprivileged state."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.core.entities import ColorType, ShapeType
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, build_retrieval_key
from mochi.perception.observation import CaretakerGesture, Observation, PerceivedEntity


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
        contact_threshold: float = 0.25,
    ) -> None:
        self.hunger_threshold = hunger_threshold
        self.fatigue_threshold = fatigue_threshold
        self.eating_range = eating_range
        self.contact_threshold = contact_threshold

    def reset(self) -> None:
        """Reset dynamic episode state."""
        pass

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
        working = getattr(observation, "working_state", None)
        caretaker = getattr(observation, "caretaker", None)

        # 1. Severe Fatigue Priority -> Rest
        if body.fatigue >= self.fatigue_threshold:
            return (
                Action(verb=ActionVerb.WAIT, target_id=None),
                {"reason": "fatigue_rest", "fatigue": body.fatigue},
            )

        # 2. Caretaker Touch Response -> Soothe and pause
        if caretaker is not None and caretaker.present:
            if caretaker.gesture_type == CaretakerGesture.TOUCH or caretaker.touch_contact:
                return (
                    Action(verb=ActionVerb.WAIT, target_id=None),
                    {"reason": "caretaker_touch_soothe"},
                )

        if not entities:
            # Nothing visible -> Wait or look around
            return (
                Action(verb=ActionVerb.WAIT, target_id=None),
                {"reason": "no_entities_visible"},
            )

        # Identify pointed entity if caretaker is pointing
        pointed_entity: Optional[PerceivedEntity] = None
        if caretaker is not None and caretaker.present:
            if caretaker.pointed_entity_slot is not None and 0 <= caretaker.pointed_entity_slot < len(entities):
                pointed_entity = entities[caretaker.pointed_entity_slot]
            elif caretaker.pointed_entity_id:
                for e in entities:
                    if e.id == caretaker.pointed_entity_id:
                        pointed_entity = e
                        break
            elif caretaker.gesture_type == CaretakerGesture.HOLD_OBJECT:
                # held_entity_id is audit metadata, absent from the neural vector.
                # Use the same observable hand/entity geometry available to policy.
                pointed_entity = min(entities, key=lambda e: (e.rel_x-caretaker.rel_x)**2 + (e.rel_y-caretaker.rel_y)**2)

        # 3. Evaluate entities against episodic memory
        useful_entities: List[PerceivedEntity] = []
        harmful_entities: List[PerceivedEntity] = []
        unknown_entities: List[PerceivedEntity] = []

        for ent in entities:
            # Only an attempted consumption can establish nutritional usefulness.
            # Neutral LOOK/APPROACH outcomes and out-of-range failures provide no
            # evidence of edibility, even when they are the strongest memory.
            matching_mems = [
                m for m in mem_list
                if self._entity_matches_engram(ent, m)
                and m.content.action_verb.lower() == "eat"
                and m.content.outcome_delta.get("status") in (None, "success", "rejected_not_edible")
            ]
            if not matching_mems:
                unknown_entities.append(ent)
                continue

            best_mem = max(matching_mems, key=lambda m: (m.metadata.strength, m.metadata.timestamp))
            delta_hunger = best_mem.content.outcome_delta.get("delta_hunger", 0.0)
            reward = best_mem.content.outcome_delta.get("reward", 0.0)

            if delta_hunger <= -0.15 and reward > 0:
                useful_entities.append(ent)
            elif delta_hunger >= 0.0 or reward < 0:
                harmful_entities.append(ent)
            else:
                unknown_entities.append(ent)

        # 4. Decision Path: High Hunger
        if body.hunger >= self.hunger_threshold:
            if useful_entities:
                # Target pointed useful entity if available, otherwise closest known useful
                if pointed_entity in useful_entities:
                    target = pointed_entity
                else:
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
                if pointed_entity in unknown_entities:
                    target = pointed_entity
                else:
                    target = min(unknown_entities, key=lambda e: e.distance)

                if target.distance <= self.contact_threshold:
                    # In contact range of unknown entity when hungry:
                    # First inspect (LOOK). If already inspected in working memory, take cautious exploratory sample (EAT).
                    is_recently_inspected = False
                    if working is not None and getattr(working, "recently_inspected", False):
                        if (
                            working.last_action == ActionVerb.LOOK
                            and hasattr(working, "matches_target")
                            and working.matches_target(target)
                            and working.ticks_since_action <= 2
                        ):
                            is_recently_inspected = True

                    if not is_recently_inspected:
                        return (
                            Action(verb=ActionVerb.LOOK, target_id=target.id),
                            {"reason": "unknown_entity_inspect", "target_id": target.id},
                        )
                    else:
                        return (
                            Action(verb=ActionVerb.EAT, target_id=target.id),
                            {"reason": "exploratory_sample", "target_id": target.id},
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

        # 5. Decision Path: Satiated / Low Hunger -> Curiosity & Play
        if pointed_entity is not None and pointed_entity not in harmful_entities:
            target = pointed_entity
            if target.distance > self.contact_threshold:
                return (
                    Action(verb=ActionVerb.APPROACH, target_id=target.id),
                    {"reason": "caretaker_pointed_approach", "target_id": target.id},
                )
            else:
                return (
                    Action(verb=ActionVerb.LOOK, target_id=target.id),
                    {"reason": "caretaker_pointed_inspect", "target_id": target.id},
                )

        if unknown_entities:
            target = min(unknown_entities, key=lambda e: e.distance)
            if target.distance > self.contact_threshold:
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


class InformationLimitedTeacherBrain(BrainInterface):
    """BrainInterface wrapper around InformationLimitedTeacher for closed-loop evaluation."""

    def __init__(
        self,
        teacher: Optional[InformationLimitedTeacher] = None,
        memory_bank: Optional[EngramMemoryBank] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.teacher = teacher if teacher is not None else InformationLimitedTeacher()
        self.memory_bank: Optional[EngramMemoryBank] = memory_bank
        self.last_memory_state: Optional[Dict[str, Any]] = None
        self.seed = seed

    def attach_memory_bank(self, bank: EngramMemoryBank) -> None:
        self.memory_bank = bank

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.teacher.reset()
        self.last_memory_state = None

    def decide(self, observation: Observation) -> Action:
        retrieved_memories: List[Engram] = []
        if self.memory_bank is not None and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(q_key, top_k=4)
            retrieved_memories = [e for e, _ in retrieved]
            self.last_memory_state = {
                "engrams_retrieved": [{"id": e.id, "sim": sim} for e, sim in retrieved]
            }
        else:
            self.last_memory_state = {"engrams_retrieved": []}

        action, _ = self.teacher.decide(observation, memories=retrieved_memories)
        return action

    def get_last_memory_state(self) -> Optional[Dict[str, Any]]:
        return self.last_memory_state

    def get_model_input_summary(self, observation: Observation) -> Dict[str, Any]:
        return {
            "model_type": "InformationLimitedTeacherBrain",
            "memory_bank_size": len(self.memory_bank) if self.memory_bank else 0,
        }

"""Explicit inspectable episodic memory record (Engram) for Project Mochi."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import torch

from mochi.actions import ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.perception.observation import CaretakerGesture, Observation, PerceivedEntity


class ConsolidationState(str, Enum):
    """Lifecycle state of an engram during sleep and consolidation."""

    UNCONSOLIDATED = "unconsolidated"
    CONSOLIDATED = "consolidated"
    MERGED = "merged"
    PRUNED = "pruned"


@dataclass
class EngramContent:
    """Grounded semantic and physical payload of an episodic experience.

    Separates:
    - perceptual features of attended / interacting entity (observable only: shape, color, geometry);
    - internal body state before the event;
    - action executed;
    - physiological and reward outcome;
    - optional social or dialogue context.
    """

    perceptual_features: List[float]  # 11-dim: shape one-hot (4) + color one-hot (4) + [dx, dy, dist]
    body_state_before: Dict[str, float]  # energy, hunger, fatigue, curiosity
    action_verb: str  # ActionVerb string representation
    outcome_delta: Dict[str, float]  # delta_energy, delta_hunger, reward
    target_id: Optional[str] = None
    social_context: Optional[str] = None

    def to_vector(self) -> torch.Tensor:
        """Flatten content into a fixed-size numerical tensor for memory projection.

        Layout (24 dimensions):
        - perceptual_features: 11 dims
        - body_state_before: 4 dims (energy, hunger, fatigue, curiosity)
        - action_verb: 6 dims (LOOK, APPROACH, RETREAT, EAT, PUSH, WAIT)
        - outcome_delta: 3 dims (delta_energy, delta_hunger, reward)
        """
        # 1. Perceptual features (11 dims)
        p_vec = list(self.perceptual_features)
        if len(p_vec) < 11:
            p_vec = p_vec + [0.0] * (11 - len(p_vec))
        elif len(p_vec) > 11:
            p_vec = p_vec[:11]

        # 2. Body state before (4 dims)
        b_vec = [
            float(self.body_state_before.get("energy", 0.0)),
            float(self.body_state_before.get("hunger", 0.0)),
            float(self.body_state_before.get("fatigue", 0.0)),
            float(self.body_state_before.get("curiosity", 0.0)),
        ]

        # 3. Action verb one-hot (6 dims)
        v_vec = [0.0] * len(ActionVerb)
        try:
            verb_enum = ActionVerb(self.action_verb.lower())
            v_idx = list(ActionVerb).index(verb_enum)
            v_vec[v_idx] = 1.0
        except (ValueError, KeyError):
            pass

        # 4. Outcome delta (3 dims)
        o_vec = [
            float(self.outcome_delta.get("delta_energy", 0.0)),
            float(self.outcome_delta.get("delta_hunger", 0.0)),
            float(self.outcome_delta.get("reward", 0.0)),
        ]

        combined = p_vec + b_vec + v_vec + o_vec
        return torch.tensor(combined, dtype=torch.float32)


@dataclass
class EngramMetadata:
    """Operational and salience metadata governing memory consolidation and decay."""

    timestamp: int  # Simulation tick
    surprise: float = 0.0  # Prediction error or outcome surprise in [0, 1]
    novelty: float = 0.0  # Novelty score in [0, 1]
    salience: float = 0.0  # Computed salience score in [0, 1]
    strength: float = 1.0  # Current memory strength (reinforced on retrieval, decays over time)
    retrieval_count: int = 0  # Number of times accessed
    last_retrieved_tick: Optional[int] = None
    consolidation_state: ConsolidationState = ConsolidationState.UNCONSOLIDATED
    source: str = "episodic_experience"
    salience_reasons: List[str] = field(default_factory=list)


@dataclass
class Engram:
    """Inspectable, serializable episodic memory trace."""

    id: str
    key: List[float]  # Normalized retrieval key vector (15-dim perceptual + body cue)
    content: EngramContent
    metadata: EngramMetadata

    @classmethod
    def create(
        cls,
        key: torch.Tensor | List[float],
        content: EngramContent,
        metadata: EngramMetadata,
        engram_id: Optional[str] = None,
    ) -> Engram:
        """Create a new validated Engram with normalized retrieval key."""
        if isinstance(key, torch.Tensor):
            key_list = key.detach().cpu().flatten().tolist()
        else:
            key_list = list(key)

        # Normalize key for exact cosine similarity matching
        k_tensor = torch.tensor(key_list, dtype=torch.float32)
        norm = torch.norm(k_tensor)
        if norm > 1e-8:
            key_list = (k_tensor / norm).tolist()

        eid = engram_id or str(uuid.uuid4())[:8]
        return cls(id=eid, key=key_list, content=content, metadata=metadata)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to fully serializable dictionary."""
        return {
            "id": self.id,
            "key": self.key,
            "content": {
                "perceptual_features": self.content.perceptual_features,
                "body_state_before": self.content.body_state_before,
                "action_verb": self.content.action_verb,
                "outcome_delta": self.content.outcome_delta,
                "target_id": self.content.target_id,
                "social_context": self.content.social_context,
            },
            "metadata": {
                "timestamp": self.metadata.timestamp,
                "surprise": self.metadata.surprise,
                "novelty": self.metadata.novelty,
                "salience": self.metadata.salience,
                "strength": self.metadata.strength,
                "retrieval_count": self.metadata.retrieval_count,
                "last_retrieved_tick": self.metadata.last_retrieved_tick,
                "consolidation_state": self.metadata.consolidation_state.value,
                "source": self.metadata.source,
                "salience_reasons": list(self.metadata.salience_reasons),
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Engram:
        """Construct Engram from serializable dictionary."""
        content_data = data["content"]
        meta_data = data["metadata"]

        content = EngramContent(
            perceptual_features=content_data["perceptual_features"],
            body_state_before=content_data["body_state_before"],
            action_verb=content_data["action_verb"],
            outcome_delta=content_data["outcome_delta"],
            target_id=content_data.get("target_id"),
            social_context=content_data.get("social_context"),
        )

        metadata = EngramMetadata(
            timestamp=meta_data["timestamp"],
            surprise=meta_data.get("surprise", 0.0),
            novelty=meta_data.get("novelty", 0.0),
            salience=meta_data.get("salience", 0.0),
            strength=meta_data.get("strength", 1.0),
            retrieval_count=meta_data.get("retrieval_count", 0),
            last_retrieved_tick=meta_data.get("last_retrieved_tick"),
            consolidation_state=ConsolidationState(
                meta_data.get("consolidation_state", ConsolidationState.UNCONSOLIDATED.value)
            ),
            source=meta_data.get("source", "episodic_experience"),
            salience_reasons=meta_data.get("salience_reasons", []),
        )

        return cls(
            id=data["id"],
            key=data["key"],
            content=content,
            metadata=metadata,
        )


def build_perceptual_features(
    entity: Optional[PerceivedEntity],
    max_distance: float = 15.0,
) -> List[float]:
    """Return the raw 11-dim observable feature payload stored in an engram.

    Geometry is normalized to the same rough scale as categorical/body features
    so distance does not dominate cosine retrieval merely by being numerically
    larger.
    """
    if entity is None:
        return [0.0] * 11

    shape_vec = [1.0 if entity.shape == s else 0.0 for s in ShapeType]
    color_vec = [1.0 if entity.color == c else 0.0 for c in ColorType]
    scale = max(max_distance, 1e-6)
    geom_vec = [
        float(entity.rel_x) / scale,
        float(entity.rel_y) / scale,
        float(entity.distance) / scale,
    ]
    return shape_vec + color_vec + geom_vec


def select_memory_cue_entity(
    observation: Observation,
    target_entity: Optional[PerceivedEntity] = None,
) -> Optional[PerceivedEntity]:
    """Choose the entity used as an episodic retrieval cue.

    Explicit callers (for example, post-action memory writes) win. Otherwise
    prefer current visible attention, then visible caretaker pointing, then the
    nearest visible entity. This avoids dependence on simulator insertion order.
    """
    if target_entity is not None:
        return target_entity

    if observation.attended_target_id is not None:
        for entity in observation.perceived_entities:
            if entity.id == observation.attended_target_id:
                return entity

    caretaker = observation.caretaker
    if caretaker.present and caretaker.gesture_type == CaretakerGesture.POINT:
        for entity in observation.perceived_entities:
            if entity.id == caretaker.pointed_entity_id:
                return entity
        ordered = sorted(observation.perceived_entities, key=lambda entity: entity.distance)
        if 0 <= caretaker.pointed_entity_slot < len(ordered):
            return ordered[caretaker.pointed_entity_slot]

    if observation.perceived_entities:
        return min(observation.perceived_entities, key=lambda entity: entity.distance)

    return None


def build_retrieval_key(
    observation: Observation,
    target_entity: Optional[PerceivedEntity] = None,
    max_distance: float = 15.0,
) -> List[float]:
    """Construct an unprivileged 15-dim normalized retrieval key.

    Combines observable sensory cues of the selected/nearest entity with current
    body state. The key is for retrieval only; engram content stores the
    unnormalized structured payload separately.
    """
    ent = select_memory_cue_entity(observation, target_entity=target_entity)
    p_vec = build_perceptual_features(ent, max_distance=max_distance)

    b_vec = [
        float(observation.body_state.energy),
        float(observation.body_state.hunger),
        float(observation.body_state.fatigue),
        float(observation.body_state.curiosity),
    ]

    combined = p_vec + b_vec
    k_tensor = torch.tensor(combined, dtype=torch.float32)
    norm = torch.norm(k_tensor)
    if norm > 1e-8:
        return (k_tensor / norm).tolist()
    return combined

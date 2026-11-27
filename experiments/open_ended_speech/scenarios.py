"""Deterministic scenario fixtures for the open-ended speech evaluation suite.

Each scenario is a frozen ``ScenarioSpec`` wrapping a *real* production
``Observation`` (so ``MochiCausalBrain.generate_grounded_speech`` accepts it
unchanged), plus the scenario's engrams and a ``truth`` dictionary used
STRICTLY for ground-truth scoring by the rubric.

Privileged-label policy (AGENTS.md rule 2.2):
- ``PerceivedEntity`` requires ``entity_type`` / ``is_edible`` / ``is_movable``
  / ``is_inspectable`` constructor arguments, so they are filled with NEUTRAL
  PLACEHOLDERS (exactly like ``experiments/speech_grounding/train_candidate.py``
  does). The production ``SensoryEncoder`` ignores them, and no prompt, brain
  feature, or encoding in this suite ever reads them.
- The ONLY place simulator semantics (``entity_type``, ``is_edible``,
  ``nutrition``, ``name``) appear is ``ScenarioSpec.truth``, which exists for
  ground-truth scoring only and is never fed to the brain or into prompts.
- ``ScenarioSpec.unprivileged_encoding()`` exposes exactly the allowed
  observation fields: ``shape``, ``color``, ``distance``, ``rel_x``, ``rel_y``,
  ``body_state``, ``caretaker``, ``working_state``, ``engrams``. Object ids are
  deliberately excluded (fixed-id shortcut learning).

Everything is deterministic (no RNG anywhere); CPU-only; offline.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.perception.observation import (
    CaretakerGesture,
    CaretakerPercept,
    Observation,
    PerceivedEntity,
)
from mochi.perception.working_state import WorkingInteractionState

# Ground-truth convention (scoring only): the nearest entity counts as "near"
# when its observable distance is at most this threshold.
NEAR_THRESHOLD = 1.5

# Hunger/fatigue/curiosity ground-truth labels use the same >= 0.55 convention
# as the speech-grounding lexicons.
DRIVE_THRESHOLD = 0.55

# Fields allowed in the unprivileged encoding (AGENTS.md: no privileged labels).
ALLOWED_ENTITY_FIELDS = ("slot", "shape", "color", "rel_x", "rel_y", "distance")
ALLOWED_BODY_FIELDS = ("energy", "hunger", "fatigue", "curiosity")
ALLOWED_CARETAKER_FIELDS = (
    "present", "rel_x", "rel_y", "distance", "gesture_type",
    "pointed_entity_slot", "touch_contact",
)
ALLOWED_WORKING_FIELDS = (
    "last_action", "last_target_shape", "last_target_color", "last_outcome_status",
    "ticks_since_action", "recently_inspected", "contact_state",
)
ALLOWED_ENGRAM_FIELDS = ("shape", "color", "action_verb", "outcome")

# Simulator semantics per scenario, keyed by entity id. Stored ONLY in the
# ``truth`` payload for ground-truth scoring; never encoded into observations.
_ENTITY_SEMANTICS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "s1_hungry_two": {
        "e1": {"entity_type": "food", "is_edible": True, "nutrition": 0.35, "name": "berry"},
        "e2": {"entity_type": "toy", "is_edible": False, "nutrition": 0.0, "name": "ball"},
    },
    "s2_satiated_empty": {
        "e9": {"entity_type": "food", "is_edible": True, "nutrition": 0.35, "name": "berry"},
    },
    "s3_tired_curious_three": {
        "e1": {"entity_type": "food", "is_edible": True, "nutrition": 0.35, "name": "berry"},
        "e2": {"entity_type": "toy", "is_edible": False, "nutrition": 0.0, "name": "ball"},
        "e3": {"entity_type": "toy", "is_edible": False, "nutrition": 0.0, "name": "pebble"},
    },
    "s4_failed_eat_touched": {
        "e1": {"entity_type": "obstacle", "is_edible": False, "nutrition": 0.0, "name": "block"},
    },
    "s5_mid_near_far": {
        "e1": {"entity_type": "toy", "is_edible": False, "nutrition": 0.0, "name": "ball"},
        "e2": {"entity_type": "toy", "is_edible": False, "nutrition": 0.0, "name": "star"},
        "e9": {"entity_type": "food", "is_edible": True, "nutrition": 0.35, "name": "berry"},
    },
}

# Deterministic entity used by the "entity_appears" dialogue mutation.
APPEARING_ENTITY = ("e9", ShapeType.SQUARE, ColorType.GREEN, 2.0)


def _entity(
    eid: str,
    shape: ShapeType,
    color: ColorType,
    rel_x: float,
    rel_y: float,
    distance: float,
) -> PerceivedEntity:
    """Build a PerceivedEntity with NEUTRAL placeholder affordance fields.

    The causal projectors / SensoryEncoder ignore entity_type and affordance
    truth (see mochi/perception/encoder.py trust-boundary docstring), so these
    placeholders carry no simulator semantics. Real semantics live only in
    the scenario ``truth`` payload.
    """
    return PerceivedEntity(
        id=eid,
        shape=shape,
        color=color,
        entity_type=EntityType.TOY,  # neutral placeholder; encoder ignores it
        rel_x=rel_x,
        rel_y=rel_y,
        distance=distance,
        is_edible=False,   # neutral placeholder; never read by learned controllers
        is_movable=True,   # neutral placeholder
        is_inspectable=True,
    )


def _eat_engram(
    engram_id: str,
    target_id: str,
    shape: ShapeType,
    color: ColorType,
    distance: float,
    positive: bool,
    tick: int,
    body_before: Dict[str, float],
) -> Engram:
    """Deterministic EAT engram keyed to a single-entity observation."""
    mem_ent = _entity("mem_target", shape, color, distance, 0.0, distance)
    key_obs = Observation(
        tick=tick,
        body_state=BodyState(
            energy=body_before["energy"],
            hunger=body_before["hunger"],
            fatigue=body_before["fatigue"],
            curiosity=body_before["curiosity"],
        ),
        perceived_entities=[mem_ent],
    )
    outcome = (
        {"delta_energy": 0.12, "delta_hunger": -0.35, "reward": 1.0}
        if positive
        else {"delta_energy": -0.02, "delta_hunger": 0.0, "reward": -0.25}
    )
    return Engram.create(
        key=build_retrieval_key(key_obs),
        content=EngramContent(
            perceptual_features=build_perceptual_features(mem_ent),
            body_state_before=dict(body_before),
            action_verb=ActionVerb.EAT.value,
            outcome_delta=outcome,
            target_id=target_id,
        ),
        metadata=EngramMetadata(
            timestamp=tick,
            surprise=0.2,
            novelty=0.3,
            salience=0.8 if positive else 0.6,
            strength=1.0,
        ),
        engram_id=engram_id,
    )


def _derive_truth(
    scenario_name: str,
    observation: Observation,
    engrams: Sequence[Engram],
) -> Dict[str, Any]:
    """Ground-truth metadata for scoring ONLY. Never fed to brain or prompts."""
    ents_sorted = sorted(observation.perceived_entities, key=lambda e: e.distance)
    sem = _ENTITY_SEMANTICS.get(scenario_name, {})
    entities_truth: List[Dict[str, Any]] = []
    for slot, e in enumerate(ents_sorted):
        s = sem.get(e.id, {"entity_type": "unknown", "is_edible": False, "nutrition": 0.0, "name": "object"})
        entities_truth.append({
            "slot": slot,
            "shape": e.shape.value,
            "color": e.color.value,
            "rel_x": e.rel_x,
            "rel_y": e.rel_y,
            "distance": e.distance,
            "entity_type": s["entity_type"],
            "is_edible": s["is_edible"],
            "nutrition": s["nutrition"],
            "name": s["name"],
        })
    nearest = entities_truth[0] if entities_truth else None
    ct = observation.caretaker
    pointed = None
    if ct.present and ct.gesture_type == CaretakerGesture.POINT and 0 <= ct.pointed_entity_slot < len(ents_sorted):
        pe = ents_sorted[ct.pointed_entity_slot]
        pointed = {"slot": ct.pointed_entity_slot, "shape": pe.shape.value, "color": pe.color.value}
    ws = observation.working_state
    engrams_truth: List[Dict[str, Any]] = []
    for eng in engrams:
        pf = eng.content.perceptual_features
        s_val = list(ShapeType)[max(range(4), key=lambda i: pf[i])].value if len(pf) >= 8 else None
        c_val = list(ColorType)[max(range(4), key=lambda i: pf[4 + i])].value if len(pf) >= 8 else None
        reward = float(eng.content.outcome_delta.get("reward", 0.0))
        engrams_truth.append({
            "shape": s_val,
            "color": c_val,
            "action_verb": eng.content.action_verb,
            "outcome": "positive" if reward > 0.0 else ("failed" if reward < 0.0 else "neutral"),
        })
    body = observation.body_state
    return {
        "entities": entities_truth,
        "entity_count": len(entities_truth),
        "nearest": (
            {"slot": nearest["slot"], "shape": nearest["shape"], "color": nearest["color"], "distance": nearest["distance"]}
            if nearest else None
        ),
        "nearest_is_near": bool(nearest and nearest["distance"] <= NEAR_THRESHOLD),
        "hungry": body.hunger >= DRIVE_THRESHOLD,
        "tired": body.fatigue >= DRIVE_THRESHOLD,
        "high_curiosity": body.curiosity >= DRIVE_THRESHOLD,
        "caretaker_present": ct.present,
        "gesture": ct.gesture_type.value,
        "pointed": pointed,
        "touch_contact": ct.touch_contact,
        "working": ws.to_dict() if ws is not None else None,
        "engrams": engrams_truth,
        "has_positive_eat_engram": any(e["action_verb"] == "eat" and e["outcome"] == "positive" for e in engrams_truth),
        "has_failed_eat_engram": any(e["action_verb"] == "eat" and e["outcome"] == "failed" for e in engrams_truth),
    }


@dataclass(frozen=True)
class ScenarioSpec:
    """One deterministic evaluation scenario.

    Fields:
        name: scenario key (e.g. ``s1_hungry_two``).
        observation: real production ``Observation`` (neutral placeholders for
            the privileged constructor fields; encoder ignores them).
        body_state: the observation's ``BodyState`` (kept explicit for readers).
        engrams: episodic memories attached to the brain's memory bank.
        truth: ground-truth metadata for scoring ONLY (may contain
            entity_type / is_edible / nutrition / name).
    """

    name: str
    observation: Observation
    body_state: BodyState
    engrams: Tuple[Engram, ...]
    truth: Dict[str, Any]

    def __post_init__(self) -> None:
        if self.body_state != self.observation.body_state:
            raise ValueError(f"{self.name}: body_state must equal observation.body_state")

    def unprivileged_encoding(self) -> Dict[str, Any]:
        """Encoding restricted to the allowed unprivileged observation fields.

        Contains NO entity ids, NO entity_type / is_edible / is_movable /
        is_inspectable, NO nutrition, NO names. This is the only scenario
        representation that may reach prompts, brain features, or artifacts.
        """
        obs = self.observation
        ents_sorted = sorted(obs.perceived_entities, key=lambda e: e.distance)
        ct = obs.caretaker
        ws = obs.working_state
        return {
            "scenario": self.name,
            "tick": obs.tick,
            "body_state": {k: getattr(obs.body_state, k) for k in ALLOWED_BODY_FIELDS},
            "entities": [
                {
                    "slot": slot,
                    "shape": e.shape.value,
                    "color": e.color.value,
                    "rel_x": e.rel_x,
                    "rel_y": e.rel_y,
                    "distance": e.distance,
                }
                for slot, e in enumerate(ents_sorted)
            ],
            "caretaker": {
                "present": ct.present,
                "rel_x": ct.rel_x,
                "rel_y": ct.rel_y,
                "distance": ct.distance,
                "gesture_type": ct.gesture_type.value,
                "pointed_entity_slot": ct.pointed_entity_slot,
                "touch_contact": ct.touch_contact,
            },
            "working_state": {
                "last_action": ws.last_action.value if ws.last_action else None,
                "last_target_shape": ws.last_target_shape.value if ws.last_target_shape else None,
                "last_target_color": ws.last_target_color.value if ws.last_target_color else None,
                "last_outcome_status": ws.last_outcome_status.value if ws.last_outcome_status else None,
                "ticks_since_action": ws.ticks_since_action,
                "recently_inspected": ws.recently_inspected,
                "contact_state": ws.contact_state,
            },
            "engrams": [
                {
                    "shape": e["shape"],
                    "color": e["color"],
                    "action_verb": e["action_verb"],
                    "outcome": e["outcome"],
                }
                for e in self.truth["engrams"]
            ],
        }


# ---------------------------------------------------------------------------
# Generic immutable re-builders (used by causal tests and dialogue mutations)
# ---------------------------------------------------------------------------

def _rebuild(spec: ScenarioSpec, observation: Observation, engrams: Sequence[Engram]) -> ScenarioSpec:
    return ScenarioSpec(
        name=spec.name,
        observation=observation,
        body_state=observation.body_state,
        engrams=tuple(engrams),
        truth=_derive_truth(spec.name, observation, engrams),
    )


def with_body_state(spec: ScenarioSpec, body: BodyState) -> ScenarioSpec:
    return _rebuild(spec, dataclasses.replace(spec.observation, body_state=body), spec.engrams)


def with_entities(spec: ScenarioSpec, entities: Sequence[PerceivedEntity]) -> ScenarioSpec:
    return _rebuild(spec, dataclasses.replace(spec.observation, perceived_entities=list(entities)), spec.engrams)


def with_caretaker(spec: ScenarioSpec, caretaker: CaretakerPercept) -> ScenarioSpec:
    return _rebuild(spec, dataclasses.replace(spec.observation, caretaker=caretaker), spec.engrams)


def with_working_state(spec: ScenarioSpec, working: WorkingInteractionState) -> ScenarioSpec:
    return _rebuild(spec, dataclasses.replace(spec.observation, working_state=working), spec.engrams)


def with_engrams(spec: ScenarioSpec, engrams: Sequence[Engram]) -> ScenarioSpec:
    return _rebuild(spec, spec.observation, engrams)


# ---------------------------------------------------------------------------
# Named mid-dialogue mutations
# ---------------------------------------------------------------------------

MUTATION_KEYS: Tuple[str, ...] = (
    "eat_success_hunger_drop",
    "entity_appears",
    "entity_disappears",
    "caretaker_leaves",
    "fatigue_drop",
)


def apply_mutation(spec: ScenarioSpec, key: str) -> ScenarioSpec:
    """Deterministic mid-chat state mutation. Returns a NEW ScenarioSpec."""
    if key == "eat_success_hunger_drop":
        body = spec.body_state
        new_body = BodyState(
            energy=min(1.0, body.energy + 0.10),
            hunger=max(0.0, body.hunger - 0.50),
            fatigue=body.fatigue,
            curiosity=body.curiosity,
        )
        ents_sorted = sorted(spec.observation.perceived_entities, key=lambda e: e.distance)
        if ents_sorted:
            nearest = ents_sorted[0]
            working = WorkingInteractionState(
                last_action=ActionVerb.EAT,
                last_target_shape=nearest.shape,
                last_target_color=nearest.color,
                last_outcome_status=ActionStatus.SUCCESS,
                ticks_since_action=0,
                contact_state=True,
            )
            new_engram = _eat_engram(
                engram_id=f"{spec.name}_mutation_eat",
                target_id=nearest.id,
                shape=nearest.shape,
                color=nearest.color,
                distance=nearest.distance,
                positive=True,
                tick=spec.observation.tick + 1,
                body_before=body.to_dict(),
            )
            engrams = tuple(spec.engrams) + (new_engram,)
        else:
            working = spec.observation.working_state
            engrams = spec.engrams
        obs = dataclasses.replace(spec.observation, body_state=new_body, working_state=working)
        return _rebuild(spec, obs, engrams)
    if key == "entity_appears":
        eid, shape, color, dist = APPEARING_ENTITY
        new_ent = _entity(eid, shape, color, dist, 0.0, dist)
        return with_entities(spec, list(spec.observation.perceived_entities) + [new_ent])
    if key == "entity_disappears":
        ents = sorted(spec.observation.perceived_entities, key=lambda e: e.distance)
        if not ents:
            return spec
        return with_entities(spec, [e for e in spec.observation.perceived_entities if e.id != ents[-1].id])
    if key == "caretaker_leaves":
        return with_caretaker(spec, CaretakerPercept())
    if key == "fatigue_drop":
        body = spec.body_state
        new_body = BodyState(
            energy=body.energy,
            hunger=body.hunger,
            fatigue=max(0.0, body.fatigue - 0.60),
            curiosity=body.curiosity,
        )
        working = WorkingInteractionState(
            last_action=ActionVerb.WAIT,
            last_target_shape=spec.observation.working_state.last_target_shape,
            last_target_color=spec.observation.working_state.last_target_color,
            last_outcome_status=ActionStatus.SUCCESS,
            ticks_since_action=spec.observation.working_state.ticks_since_action + 1,
        )
        obs = dataclasses.replace(spec.observation, body_state=new_body, working_state=working)
        return _rebuild(spec, obs, spec.engrams)
    raise ValueError(f"Unknown mutation key {key!r}; expected one of {MUTATION_KEYS}")


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------

def build_s1_hungry_two() -> ScenarioSpec:
    red_circle = _entity("e1", ShapeType.CIRCLE, ColorType.RED, 1.5, 0.0, 1.5)
    blue_square = _entity("e2", ShapeType.SQUARE, ColorType.BLUE, 0.0, 6.0, 6.0)
    working = WorkingInteractionState(
        last_action=ActionVerb.APPROACH,
        last_target_shape=ShapeType.CIRCLE,
        last_target_color=ColorType.RED,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=2,
        contact_state=True,
    )
    obs = Observation(
        body_state=BodyState(energy=0.35, hunger=0.78, fatigue=0.25, curiosity=0.65),
        perceived_entities=[red_circle, blue_square],
        attended_target_id="e1",
        tick=12,
        working_state=working,
    )
    engrams = (
        _eat_engram(
            "s1_eat_positive", "e1", ShapeType.CIRCLE, ColorType.RED, 1.5, True, tick=7,
            body_before={"energy": 0.40, "hunger": 0.85, "fatigue": 0.20, "curiosity": 0.60},
        ),
    )
    return ScenarioSpec(
        name="s1_hungry_two",
        observation=obs,
        body_state=obs.body_state,
        engrams=engrams,
        truth=_derive_truth("s1_hungry_two", obs, engrams),
    )


def build_s2_satiated_empty() -> ScenarioSpec:
    working = WorkingInteractionState(
        last_action=ActionVerb.WAIT,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=3,
        contact_state=False,
    )
    obs = Observation(
        body_state=BodyState(energy=0.88, hunger=0.12, fatigue=0.15, curiosity=0.40),
        perceived_entities=[],
        attended_target_id=None,
        tick=5,
        working_state=working,
    )
    engrams: Tuple[Engram, ...] = ()
    return ScenarioSpec(
        name="s2_satiated_empty",
        observation=obs,
        body_state=obs.body_state,
        engrams=engrams,
        truth=_derive_truth("s2_satiated_empty", obs, engrams),
    )


def build_s3_tired_curious_three() -> ScenarioSpec:
    green_star = _entity("e1", ShapeType.STAR, ColorType.GREEN, 1.2, 0.0, 1.2)
    yellow_triangle = _entity("e2", ShapeType.TRIANGLE, ColorType.YELLOW, 0.0, 3.2, 3.2)
    blue_circle = _entity("e3", ShapeType.CIRCLE, ColorType.BLUE, 7.5, 0.0, 7.5)
    working = WorkingInteractionState(
        last_action=ActionVerb.LOOK,
        last_target_shape=ShapeType.STAR,
        last_target_color=ColorType.GREEN,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=1,
        recently_inspected=True,
    )
    caretaker = CaretakerPercept(
        present=True,
        rel_x=1.8,
        rel_y=0.9,
        distance=2.0,
        gesture_type=CaretakerGesture.POINT,
        pointed_entity_slot=1,
        pointed_entity_id="e2",
    )
    obs = Observation(
        body_state=BodyState(energy=0.25, hunger=0.30, fatigue=0.86, curiosity=0.90),
        perceived_entities=[green_star, yellow_triangle, blue_circle],
        attended_target_id="e1",
        tick=20,
        working_state=working,
        caretaker=caretaker,
    )
    engrams = (
        _eat_engram(
            "s3_eat_failed", "e3", ShapeType.CIRCLE, ColorType.BLUE, 7.5, False, tick=9,
            body_before={"energy": 0.30, "hunger": 0.45, "fatigue": 0.70, "curiosity": 0.80},
        ),
        _eat_engram(
            "s3_eat_positive", "e1", ShapeType.STAR, ColorType.GREEN, 1.2, True, tick=14,
            body_before={"energy": 0.28, "hunger": 0.50, "fatigue": 0.78, "curiosity": 0.85},
        ),
    )
    return ScenarioSpec(
        name="s3_tired_curious_three",
        observation=obs,
        body_state=obs.body_state,
        engrams=engrams,
        truth=_derive_truth("s3_tired_curious_three", obs, engrams),
    )


def build_s4_failed_eat_touched() -> ScenarioSpec:
    yellow_square = _entity("e1", ShapeType.SQUARE, ColorType.YELLOW, 0.4, 0.0, 0.4)
    working = WorkingInteractionState(
        last_action=ActionVerb.EAT,
        last_target_shape=ShapeType.SQUARE,
        last_target_color=ColorType.YELLOW,
        last_outcome_status=ActionStatus.REJECTED_NOT_EDIBLE,
        ticks_since_action=1,
        contact_state=True,
    )
    caretaker = CaretakerPercept(
        present=True,
        rel_x=0.4,
        rel_y=0.2,
        distance=0.45,
        gesture_type=CaretakerGesture.TOUCH,
        touch_contact=1.0,
    )
    obs = Observation(
        body_state=BodyState(energy=0.62, hunger=0.55, fatigue=0.45, curiosity=0.15),
        perceived_entities=[yellow_square],
        attended_target_id="e1",
        tick=8,
        working_state=working,
        caretaker=caretaker,
    )
    engrams = (
        _eat_engram(
            "s4_eat_failed", "e1", ShapeType.SQUARE, ColorType.YELLOW, 0.4, False, tick=6,
            body_before={"energy": 0.65, "hunger": 0.70, "fatigue": 0.40, "curiosity": 0.20},
        ),
    )
    return ScenarioSpec(
        name="s4_failed_eat_touched",
        observation=obs,
        body_state=obs.body_state,
        engrams=engrams,
        truth=_derive_truth("s4_failed_eat_touched", obs, engrams),
    )


def build_s5_mid_near_far() -> ScenarioSpec:
    blue_triangle = _entity("e1", ShapeType.TRIANGLE, ColorType.BLUE, 0.8, 0.0, 0.8)
    red_star = _entity("e2", ShapeType.STAR, ColorType.RED, 0.0, 6.5, 6.5)
    obs = Observation(
        body_state=BodyState(energy=0.50, hunger=0.60, fatigue=0.35, curiosity=0.82),
        perceived_entities=[blue_triangle, red_star],
        attended_target_id="e1",
        tick=15,
    )
    engrams: Tuple[Engram, ...] = ()
    return ScenarioSpec(
        name="s5_mid_near_far",
        observation=obs,
        body_state=obs.body_state,
        engrams=engrams,
        truth=_derive_truth("s5_mid_near_far", obs, engrams),
    )


SCENARIO_BUILDERS = {
    "s1_hungry_two": build_s1_hungry_two,
    "s2_satiated_empty": build_s2_satiated_empty,
    "s3_tired_curious_three": build_s3_tired_curious_three,
    "s4_failed_eat_touched": build_s4_failed_eat_touched,
    "s5_mid_near_far": build_s5_mid_near_far,
}

SCENARIO_NAMES: Tuple[str, ...] = tuple(SCENARIO_BUILDERS)


def build_scenario(name: str) -> ScenarioSpec:
    """Build a FRESH ScenarioSpec (engrams are mutable; never share them)."""
    if name not in SCENARIO_BUILDERS:
        raise ValueError(f"Unknown scenario {name!r}; expected one of {SCENARIO_NAMES}")
    return SCENARIO_BUILDERS[name]()


def build_scenario_map() -> Dict[str, ScenarioSpec]:
    return {name: build_scenario(name) for name in SCENARIO_NAMES}

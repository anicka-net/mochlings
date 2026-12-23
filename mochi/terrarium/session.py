"""Terrarium session coordinating world simulation, neural cognition, and player interactions."""

from __future__ import annotations

from mochi.terrarium.garden import GARDEN_MODE_TO_OBSERVATION
from mochi.terrarium.care import care_view, hand_feed
from mochi.terrarium.protocol import HandFeedCommand

import copy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from mochi.actions.validator import within_contact
from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.experience import process_experience
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.control_lab import (
    apply_body_override,
    apply_preview_command,
    apply_set_steering,
    build_control_lab_view,
    build_execution_diff,
    clear_actor_steering,
    compute_counterfactual_preview,
    default_control_lab_state,
    log_control_lab_event,
    maybe_consume_one_shot,
    restore_body_baseline_for_actor,
)
from mochi.terrarium.day_cycle import (
    DAY_LENGTH_SECONDS,
    day_cycle_dict,
    day_phase,
    illumination,
    is_night,
)
from mochi.terrarium.explanation import assemble_care_event, assemble_for_tick
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.protocol import (
    BeginGrabCommand,
    CaptureExperimentSnapshotCommand,
    CaretakerView,
    DayCycleView,
    DebugTelemetryView,
    EndGrabCommand,
    EntityView,
    GuideToNestCommand,
    LearningPlaneView,
    ListSavesCommand,
    LoadWorldCommand,
    MochlingStateView,
    MoveGrabbedCommand,
    MoveHandCommand,
    MoveObjectCommand,
    MovePointerCommand,
    PairMochlingsCommand,
    PlaceBrambleCommand,
    ArchiveMochlingCommand,
    RenameMochlingCommand,
    PauseCommand,
    PlayerAck,
    PlayerCommand,
    PointAtCommand,
    PreviewControlLabCommand,
    ResetWorldCommand,
    RestoreBodyBaselineCommand,
    RestoreExperimentSnapshotCommand,
    ResumeCommand,
    SaveWorldCommand,
    SayCommand,
    SetBodyStateCommand,
    SetGardenModeCommand,
    SetMemoryEnabledCommand,
    SetSteeringCommand,
    SetSpeedCommand,
    SpawnObjectCommand,
    StepCommand,
    TouchMochlingCommand,
    WorldState,
    decode_perceptual_features,
    parse_player_command,
)
from mochi.terrarium.session_attribution import (
    build_step_ack,
    build_step_decision_summary,
    new_world_id,
)

PRIMARY_ACTOR_ID = "mochi-1"


def build_entity_views(habitat: TerrariumHabitat) -> List[EntityView]:
    """Shared entity views; distances are relative to the primary creature."""
    views = []
    garden = getattr(habitat, "garden", None)
    for eid, ent in habitat.entities.items():
        dist = habitat.creature_pos.distance_to(ent.position)
        plant = None
        if garden is not None and eid in garden.plants:
            state = garden.plants[eid]
            species = garden.species[state.species]
            plant = {
                "species": state.species,
                "portions": int(state.portions),
                "capacity": int(species.capacity),
                "ripe": bool(state.portions > 0),
                "regrow_remaining": round(float(state.regrow_remaining), 3),
                "regrowth_seconds": float(species.regrowth_seconds),
            }
        views.append(
            EntityView(
                id=ent.id,
                position={"x": round(ent.position.x, 3), "y": round(ent.position.y, 3)},
                shape=ent.shape.value,
                color=ent.color.value,
                size=0.6 if ent.shape.value == "square" else 0.5,
                is_movable=ent.affordances.is_movable,
                is_held=(eid == habitat.held_entity_id),
                distance_to_creature=round(dist, 3),
                plant=plant,
            )
        )
    return views


def build_mochling_state_view(habitat: TerrariumHabitat, creature, cognition,
                              *, timeline_epoch: int = 1,
                              presentation_sync: bool = False) -> MochlingStateView:
    """Frontend state view for one explicit creature/cognition owner.

    Actor-explicit form of the historical primary-only view: the caller binds
    which creature and which cognition owner are being presented.
    """
    brain = cognition.brain
    telemetry = brain.get_last_selection_telemetry()
    mem_state = brain.get_last_memory_state() or {}
    retrieved = mem_state.get("engrams_retrieved", [])
    cur_verb = telemetry.get("selected_verb", "wait") if telemetry else "wait"
    cur_target = telemetry.get("selected_target_id") if telemetry else None
    # Honest execution provenance: the last audited decision history row says
    # what the world actually executed and which layer executed it. No new
    # controller inference runs on this snapshot; without a row (startup or
    # cleared history) the additive fields keep their non-data defaults.
    last_row = cognition.decision_history[-1] if cognition.decision_history else None
    # Release is a real transition, not a low number. The gate releases the body
    # BEFORE execution, so the release decision itself runs as an ordinary action:
    # the evidence is one frame wide -- this frame is not gated and the decision
    # immediately before it was executed by the exhaustion gate.
    prior_row = cognition.decision_history[-2] if len(cognition.decision_history) > 1 else None
    recovered_from_exhaustion = bool(
        prior_row is not None
        and not getattr(creature, 'is_exhausted', False)
        and prior_row.get('action_status') == ActionStatus.PHYSIOLOGICAL_EXHAUSTION.value)
    return MochlingStateView(
        position={"x": round(creature.position.x, 3), "y": round(creature.position.y, 3)},
        heading=round(creature.heading, 3),
        action={"verb": cur_verb, "target_id": cur_target},
        action_status=creature.working_state.last_outcome_status.value if creature.working_state.last_outcome_status else "success",
        body={
            "energy": round(creature.body_state.energy, 3),
            "hunger": round(creature.body_state.hunger, 3),
            "fatigue": round(creature.body_state.fatigue, 3),
            "curiosity": round(creature.body_state.curiosity, 3),
        },
        working_state=creature.working_state.to_dict(),
        appearance=cognition.appearance.to_dict(),
        retrieved_memories=[
            {
                "id": m["id"],
                "similarity": round(m.get("similarity", 0.0), 3),
                "action": m.get("action", m.get("content", {}).get("action_verb", "")),
            }
            for m in copy.deepcopy(retrieved)
        ],
        memory_bank_count=len(cognition.memory_bank),
        latest_memory_id=cognition.latest_written_engram_id,
        velocity={"x": round(creature.motor_velocity.x, 3), "y": round(creature.motor_velocity.y, 3)},
        motor_mode=creature.motor_mode,
        motor_route=habitat.get_current_motor_route(creature=creature),
        last_utterance=cognition.last_mochi_utterance,
        last_utterance_seq=cognition.last_mochi_utterance_seq,
        action_event_seq=cognition.action_event_seq,
        timeline_epoch=timeline_epoch,
        presentation_sync=presentation_sync,
        is_sleeping=creature.is_sleeping,
        is_resting=creature.is_resting,
        rest_ticks=creature.rest_ticks,
        is_exhausted=creature.is_exhausted,
        exhausted_ticks=creature.exhausted_ticks,
        recovered_from_exhaustion=recovered_from_exhaustion,
        execution_source=last_row.get("execution_source", "controller") if last_row else "controller",
        executed_action=copy.deepcopy(last_row.get("executed_action")) if last_row else None,
        memory_enabled=bool(getattr(brain, "memory_enabled", True)),
        decision_tick=int(last_row.get("tick", 0)) if last_row else 0,
    )


def build_debug_telemetry_view(cognition) -> Optional[DebugTelemetryView]:
    """Science telemetry overlay for one explicit cognition owner."""
    brain = cognition.brain
    telemetry = brain.get_last_selection_telemetry()
    if not telemetry:
        return None
    # The typed snapshot must share nothing with the controller's live state:
    # consumers can mutate nested dicts without corrupting telemetry.
    return DebugTelemetryView(
        raw_verb_probs=copy.deepcopy(telemetry.get("raw_verb_probs", {})),
        valid_verb_mask=copy.deepcopy(telemetry.get("valid_verb_mask", {})),
        post_mask_verb_probs=copy.deepcopy(telemetry.get("post_mask_verb_probs", {})),
        target_probabilities=copy.deepcopy(telemetry.get("target_probabilities", [])),
        exploration_probability=telemetry.get("exploration_probability", 0.0),
        exploration_fired=telemetry.get("exploration_fired", False),
        decision_latency_ms=round(cognition.last_decision_latency_ms, 2),
        model_name=brain.model_name,
        ancestor_hash=brain.get_ancestor_hash(),
        trainable_parameters=brain.trainable_parameter_count(),
        last_caretaker_utterance=cognition.last_caretaker_utterance,
        last_mochi_utterance=cognition.last_mochi_utterance,
        last_mochi_utterance_seq=cognition.last_mochi_utterance_seq,
        context_token_count=len(brain.context),
        paired_prob_deltas=copy.deepcopy(cognition.last_paired_prob_deltas),
    )


def build_recent_engrams(memory_bank) -> List[Dict[str, Any]]:
    """Recent-engram viewer records for one explicit memory bank."""
    recent_engrams = []
    for eng in reversed(list(memory_bank.engrams)[-10:]):
        out_delta = eng.content.outcome_delta
        p_feat = eng.content.perceptual_features
        cue = decode_perceptual_features(p_feat)
        recent_engrams.append({
            "id": eng.id,
            "cue": cue,
            "action": eng.content.action_verb,
            "target_id": eng.content.target_id,
            "outcome": {
                "status": out_delta.get("status", ""),
                "delta_hunger": round(out_delta.get("delta_hunger", 0.0), 3),
                "delta_energy": round(out_delta.get("delta_energy", 0.0), 3),
                "reward": round(out_delta.get("reward", 0.0), 2),
            },
            "salience": round(eng.metadata.salience, 3),
            "strength": round(eng.metadata.strength, 3),
            "retrieval_count": eng.metadata.retrieval_count,
            "tick": int(eng.metadata.timestamp),
        })
    return recent_engrams


def build_learning_plane_view(cognition) -> LearningPlaneView:
    """Deep-copied learning-plane presentation for one cognition owner."""
    return LearningPlaneView(
        decision_history=[copy.deepcopy(d) for d in cognition.decision_history],
        last_engram_write=copy.deepcopy(cognition.last_engram_write) if cognition.last_engram_write else None,
        consolidation_events=[copy.deepcopy(e) for e in cognition.consolidation_events],
    )


# World-executed body gates (L0 §3.5): the status the world reports when the
# proposal was replaced by a typed WAIT. The gate names are the licensed
# `body_gate` vocabulary of living-lab-explain/1.1.
_BODY_GATE_STATUSES = {
    ActionStatus.PHYSIOLOGICAL_REST: "fatigue_rest",
    ActionStatus.PHYSIOLOGICAL_EXHAUSTION: "exhaustion",
    ActionStatus.FAMILY_CEREMONY: "family_ceremony",
}


def _checkpoint_label(brain) -> Optional[str]:
    """The loaded checkpoint's catalog id, or None for an untrained brain."""
    identity = getattr(brain, "checkpoint_identity", None)
    return identity.get("checkpoint_id") if isinstance(identity, dict) else None


def build_tick_evidence(*, actor_id: str, actor_name: Optional[str],
                        timeline_epoch: int, tick: int, sim_time: float,
                        observation, action, executed_action, status: str,
                        source: str, body_gate: Optional[str],
                        telemetry: Optional[Dict[str, Any]],
                        engram_write: Optional[Dict[str, Any]],
                        memory_written: Optional[str], body_after: Dict[str, Any],
                        checkpoint_identity: Optional[Dict[str, Any]],
                        care_profile: str, environment_profile: str) -> Dict[str, Any]:
    """Capture one actor's plain per-tick evidence for L1a explanation assembly.

    Read-side only: every value is one the runtime already recorded (the
    decision-row probabilities, this tick's engram-write summary, the
    post-step body). The cue and distance come from the PRE-action
    observation's perceived entity, so an assembled card can only ever cite
    what the organism could actually see. Shared by the single-creature
    session and the population runtime.
    """
    target_id = action.target_id or executed_action.target_id
    perceived = next(
        (e for e in observation.perceived_entities if e.id == target_id), None)
    raw_probs = {k: round(v, 4) for k, v in (telemetry or {}).get("raw_verb_probs", {}).items()}
    post_probs = {k: round(v, 4) for k, v in (telemetry or {}).get("post_mask_verb_probs", {}).items()}
    return {
        "actor_id": actor_id,
        "actor_name": actor_name,
        "timeline_epoch": timeline_epoch,
        "tick": tick,
        "sim_time": sim_time,
        "proposed": {"verb": action.verb.value, "target_id": action.target_id},
        "executed": {"verb": executed_action.verb.value, "target_id": executed_action.target_id},
        "status": status,
        "source": source,
        "body_gate": body_gate,
        "gate_active": body_gate is not None,
        "raw_verb_probs": raw_probs,
        "post_mask_verb_probs": post_probs,
        "exploration_fired": bool((telemetry or {}).get("exploration_fired", False)),
        "engram_write": copy.deepcopy(engram_write),
        "body_after": copy.deepcopy(body_after),
        "cue": (f"{perceived.color.value} {perceived.shape.value}"
                if perceived is not None else None),
        "distance": perceived.distance if perceived is not None else None,
        "memory_written": memory_written,
        "checkpoint_id": (checkpoint_identity or {}).get("checkpoint_id")
        if isinstance(checkpoint_identity, dict) else None,
        "care_profile": care_profile,
        "environment_profile": environment_profile,
    }


def build_caretaker_view(habitat: TerrariumHabitat, last_caretaker_utterance: Optional[str]) -> CaretakerView:
    """Shared caretaker presence view (world-level, not per actor)."""
    gesture_str = (
        habitat.caretaker_gesture.value
        if hasattr(habitat.caretaker_gesture, "value")
        else str(habitat.caretaker_gesture)
    )
    return CaretakerView(
        cursor_pos={"x": round(habitat.caretaker_pos.x, 3), "y": round(habitat.caretaker_pos.y, 3)},
        is_touching=habitat.is_caretaker_touching,
        touch_contact=habitat.is_caretaker_touching,
        pointed_entity_id=habitat.pointed_entity_id,
        held_entity_id=habitat.held_entity_id,
        gesture=gesture_str,
        last_applied_player_seq=habitat.last_applied_player_seq,
        last_utterance=last_caretaker_utterance,
    )


def build_day_cycle_view(habitat: TerrariumHabitat, cognition) -> DayCycleView:
    """Observable day/night view; sleep counters belong to the explicit owner."""
    return DayCycleView(
        sim_time=round(habitat.sim_clock, 2),
        day_length=habitat.day_length,
        phase=round(day_phase(habitat.sim_clock, habitat.day_length), 4),
        illumination=round(illumination(habitat.sim_clock, habitat.day_length), 4),
        is_night=is_night(habitat.sim_clock, habitat.day_length),
        sleep_ticks=habitat.sleep_ticks,
        is_sleeping=habitat.is_sleeping,
        sleep_episodes=habitat.sleep_episode_count,
        consolidations=cognition.sleep_consolidation_count,
    )


def handle_caretaker_say(brain, habitat: TerrariumHabitat, cognition, creature, text: str,
                         observation: Optional[Observation] = None) -> str:
    """Actor-explicit caretaker dialogue: context, speech and diagnostics.

    Binds the exact brain/cognition/creature receiving the utterance so one
    actor's dialogue never mutates another actor's context or state. An
    optional prebuilt peer-inclusive `observation` (from the population
    observation helper) keeps speech grounded exactly like decisions and
    audits; the default builds the legacy creature-only observation.
    """
    clean_text = text.strip()
    if not clean_text:
        return ""

    previous_question = cognition.last_caretaker_utterance
    cognition.last_caretaker_utterance = clean_text
    formatted_prompt = f"Caretaker: {clean_text}\nMochi:"
    brain.context.append_text(formatted_prompt, brain.tokenizer)

    # Greedy decoding keeps body reports repeatable. An optional neural
    # body head chooses the first token; the LM completes the response.
    current_obs = observation if observation is not None else habitat.get_observation(creature=creature)
    raw_response = brain.generate_grounded_speech(current_obs, max_new_tokens=16, temperature=0,
        current_question=clean_text, previous_question=previous_question)
    mochi_text = raw_response.split("\n")[0].strip()
    if not mochi_text:
        mochi_text = "..."
    cognition.last_mochi_utterance = mochi_text
    cognition.last_mochi_utterance_seq += 1

    # Append response to rolling context
    brain.context.append_text(f" {mochi_text}\n", brain.tokenizer)

    # Diagnostic paired probability evaluation (with text vs without text)
    try:
        with_text_probs = brain.get_action_probabilities(current_obs)
        saved_tokens = list(brain.context.token_ids)
        brain.context.token_ids = []
        try:
            no_text_probs = brain.get_action_probabilities(current_obs)
        finally:
            brain.context.token_ids = saved_tokens

        deltas = {}
        for v in brain.verb_list:
            v_name = v.value
            p_with = with_text_probs["verb_probabilities"].get(v_name, 0.0)
            p_no = no_text_probs["verb_probabilities"].get(v_name, 0.0)
            deltas[f"delta_p_{v_name}"] = round(p_with - p_no, 4)
        cognition.last_paired_prob_deltas = deltas
    except Exception:
        cognition.last_paired_prob_deltas = None

    return mochi_text


class TerrariumSession:
    """Authoritative local session driving one Mochling in a terrarium habitat."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        ancestor_name: str = "qyxu1994/instanton-childes-heavy",
        seed: int = 42,
        device: str = "cpu",
        memory_capacity: int = 50,
        appearance: Optional[MochlingAppearance] = None,
        log_session: bool = False,
        log_dir: str | Path = "logs/sessions",
        habitat_profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG,
        day_length: float = DAY_LENGTH_SECONDS,
        garden_mode: str = "off",
        speech_adapter_path: Optional[str | Path] = None,
        motor_adapter_path: Optional[str | Path] = None,
    ) -> None:
        self.seed = seed
        self.device = device
        self.ancestor_name = ancestor_name
        self.habitat_profile = habitat_profile

        if checkpoint_path is not None:
            self.checkpoint_path = resolve_checkpoint(explicit_path=checkpoint_path, allow_download=False)
        else:
            self.checkpoint_path = resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)

        # 1. Physics & Terrarium Environment
        self.habitat = TerrariumHabitat(seed=seed, profile=habitat_profile, day_length=day_length)
        if garden_mode != "off":
            self.habitat.enable_garden(observation_mode=GARDEN_MODE_TO_OBSERVATION[garden_mode])

        # 2. Episodic Memory Bank
        memory_bank = EngramMemoryBank(capacity=memory_capacity)

        # 3. Neural Brain Controller (100% frozen backbone, lightweight bridge)
        brain = MochiCausalBrain(ancestor_name, device=device, seed=seed)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained bridge checkpoint not found at '{self.checkpoint_path}'. "
                "The playable terrarium requires a trained bridge checkpoint "
                "to provide sensorimotor grounding for the ancestral language model. "
                "Silently substituting untrained random weights is forbidden."
            )
        brain.load_bridge_checkpoint(self.checkpoint_path)
        if speech_adapter_path is not None:
            brain.load_speech_adapter(speech_adapter_path)
        if motor_adapter_path is not None:
            brain.load_motor_adapter(motor_adapter_path)
        brain.attach_memory_bank(memory_bank)
        # The single-creature session always runs the legacy care profile,
        # whose recorded decisions predate the M-B1 pointer channel: keep the
        # memory->target bias off so historical replays stay bit-identical.
        brain.memory_target_bias_enabled = False
        brain.memory_reconsolidation_enabled = False
        memory_bank.merge_requires_target_match = False

        # 4. Per-creature cognition container (ownership extraction): one
        # primary cognition owner holds the brain (which keeps owning its
        # rolling context and action-selector RNG), the attached memory bank,
        # the appearance, the cognitive cadence and all per-creature
        # telemetry buffers created above.
        self.primary_cognition = CognitionState(
            brain=brain,
            memory_bank=memory_bank,
            appearance=appearance or MochlingAppearance(pattern_seed=seed),
        )

        # 6. Session Runtime Control (shared, not per-creature)
        from mochi.terrarium.names import generated_name
        self.mochling_name = generated_name(seed, PRIMARY_ACTOR_ID)
        self.is_paused: bool = False
        self.speed_multiplier: float = 1.0
        self.simulation_time: float = 0.0
        self.last_applied_player_seq: int = 0
        self._last_say_ack: Optional[Dict[str, Any]] = None
        self.timeline_epoch: int = 1
        # Experiment identity for this world instance; rotated on reset/load.
        self.world_id: str = new_world_id()
        self._pending_presentation_sync: bool = False
        # In-memory Control Lab experiment snapshot (capture/restore commands);
        # cleared by reset_world and by any archive/restore transition.
        self._experiment_snapshot: Optional[Dict[str, Any]] = None

        # 7. Session Telemetry Logging
        self.log_session = log_session
        self.log_file: Optional[Path] = None
        if log_session:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            self.session_id = f"terrarium_{int(time.time())}_seed{seed}"
            self.log_file = log_path / f"{self.session_id}.jsonl"

    # --- Per-creature cognition forwarding (ownership extraction) -------
    # All cognitive state below belongs to `self.primary_cognition`, a
    # CognitionState container (brain + attached memory bank, appearance,
    # cognition cadence/timer, utterance state, action-event sequencing and
    # the learning-plane buffers). These explicit read/write properties keep
    # every historical session attribute working for persistence, telemetry,
    # the IPC server and tests without any global "current creature" swap.
    # Shared runtime control (pause/speed, simulation time, command-ack
    # bookkeeping, timeline epoch) remains owned by the session. Mutable
    # collections (decision_history, consolidation_events) are returned as
    # the live per-creature objects, so in-place mutation and reassignment
    # are both consistent.

    @property
    def brain(self) -> MochiCausalBrain:
        return self.primary_cognition.brain

    @brain.setter
    def brain(self, value: MochiCausalBrain) -> None:
        self.primary_cognition.brain = value

    @property
    def memory_bank(self) -> EngramMemoryBank:
        return self.primary_cognition.memory_bank

    @memory_bank.setter
    def memory_bank(self, value: EngramMemoryBank) -> None:
        self.primary_cognition.memory_bank = value

    @property
    def appearance(self) -> MochlingAppearance:
        return self.primary_cognition.appearance

    @appearance.setter
    def appearance(self, value: MochlingAppearance) -> None:
        self.primary_cognition.appearance = value

    @property
    def cognition_interval(self) -> float:
        return self.primary_cognition.cognition_interval

    @cognition_interval.setter
    def cognition_interval(self, value: float) -> None:
        self.primary_cognition.cognition_interval = value

    @property
    def time_since_last_cognition(self) -> float:
        return self.primary_cognition.time_since_last_cognition

    @time_since_last_cognition.setter
    def time_since_last_cognition(self, value: float) -> None:
        self.primary_cognition.time_since_last_cognition = value

    @property
    def latest_written_engram_id(self) -> Optional[str]:
        return self.primary_cognition.latest_written_engram_id

    @latest_written_engram_id.setter
    def latest_written_engram_id(self, value: Optional[str]) -> None:
        self.primary_cognition.latest_written_engram_id = value

    @property
    def last_decision_latency_ms(self) -> float:
        return self.primary_cognition.last_decision_latency_ms

    @last_decision_latency_ms.setter
    def last_decision_latency_ms(self, value: float) -> None:
        self.primary_cognition.last_decision_latency_ms = value

    @property
    def last_caretaker_utterance(self) -> Optional[str]:
        return self.primary_cognition.last_caretaker_utterance

    @last_caretaker_utterance.setter
    def last_caretaker_utterance(self, value: Optional[str]) -> None:
        self.primary_cognition.last_caretaker_utterance = value

    @property
    def last_mochi_utterance(self) -> Optional[str]:
        return self.primary_cognition.last_mochi_utterance

    @last_mochi_utterance.setter
    def last_mochi_utterance(self, value: Optional[str]) -> None:
        self.primary_cognition.last_mochi_utterance = value

    @property
    def last_mochi_utterance_seq(self) -> int:
        return self.primary_cognition.last_mochi_utterance_seq

    @last_mochi_utterance_seq.setter
    def last_mochi_utterance_seq(self, value: int) -> None:
        self.primary_cognition.last_mochi_utterance_seq = value

    @property
    def last_paired_prob_deltas(self) -> Optional[Dict[str, float]]:
        return self.primary_cognition.last_paired_prob_deltas

    @last_paired_prob_deltas.setter
    def last_paired_prob_deltas(self, value: Optional[Dict[str, float]]) -> None:
        self.primary_cognition.last_paired_prob_deltas = value

    @property
    def action_event_seq(self) -> int:
        return self.primary_cognition.action_event_seq

    @action_event_seq.setter
    def action_event_seq(self, value: int) -> None:
        self.primary_cognition.action_event_seq = value

    @property
    def sleep_consolidation_count(self) -> int:
        return self.primary_cognition.sleep_consolidation_count

    @sleep_consolidation_count.setter
    def sleep_consolidation_count(self, value: int) -> None:
        self.primary_cognition.sleep_consolidation_count = value

    @property
    def last_sleep_consolidation_audit(self) -> Optional[Dict[str, Any]]:
        return self.primary_cognition.last_sleep_consolidation_audit

    @last_sleep_consolidation_audit.setter
    def last_sleep_consolidation_audit(self, value: Optional[Dict[str, Any]]) -> None:
        self.primary_cognition.last_sleep_consolidation_audit = value

    @property
    def decision_history(self) -> List[Dict[str, Any]]:
        return self.primary_cognition.decision_history

    @decision_history.setter
    def decision_history(self, value: List[Dict[str, Any]]) -> None:
        self.primary_cognition.decision_history = value

    @property
    def last_engram_write(self) -> Optional[Dict[str, Any]]:
        return self.primary_cognition.last_engram_write

    @last_engram_write.setter
    def last_engram_write(self, value: Optional[Dict[str, Any]]) -> None:
        self.primary_cognition.last_engram_write = value

    @property
    def consolidation_events(self) -> List[Dict[str, Any]]:
        return self.primary_cognition.consolidation_events

    @consolidation_events.setter
    def consolidation_events(self, value: List[Dict[str, Any]]) -> None:
        self.primary_cognition.consolidation_events = value

    def set_paused(self, paused: bool) -> None:
        self.is_paused = paused

    def set_speed(self, speed: float) -> None:
        self.speed_multiplier = max(0.25, min(8.0, speed))

    def reset_world(self, seed: Optional[int] = None) -> None:
        """Reset world habitat, memory bank, brain, and working state deterministically."""
        new_seed = seed if seed is not None else self.seed
        self.seed = new_seed
        self.habitat.reset(seed=new_seed)
        # Per-creature cognition resets in place: the exact brain and memory
        # bank instances are retained; the brain re-seeds its selector RNG.
        self.primary_cognition.reset(seed=new_seed)
        torch.manual_seed(new_seed)
        self.simulation_time = 0.0
        self.last_applied_player_seq = 0
        self._last_say_ack = None
        self.timeline_epoch += 1
        self.world_id = new_world_id()
        self._pending_presentation_sync = True
        # A reset starts a fresh world: drop the previous Bramblebounce arch.
        self.habitat.bramblebounce.place(None)
        # A reset invalidates any snapshot from the previous world.
        self._experiment_snapshot = None

    # --- Control Lab command handlers --------------------------------------

    def _control_lab_stale(self, seq: int) -> bool:
        """Control Lab mutations are exactly-once per sequence number."""
        return seq > 0 and seq <= self.last_applied_player_seq

    def _control_lab_ack(self, cmd, status: str, message: Optional[str] = None, **extra) -> Dict[str, Any]:
        ack = {"type": "player_ack", "status": status, "command": cmd.command,
               "last_applied_player_seq": self.last_applied_player_seq}
        if message is not None:
            ack["message"] = message
        ack.update(extra)
        return ack

    def _dispatch_control_lab_actor_command(self, cmd) -> Dict[str, Any]:
        """Actor-targeted Control Lab commands for the single primary actor.

        Actor resolution happened before any sequence bookkeeping (an unknown
        mochling_id never consumes player_seq); stale sequences are rejected
        before mutation, and failures leave state untouched.
        """
        seq = getattr(cmd, "player_seq", 0)
        if self._control_lab_stale(seq):
            return self._control_lab_ack(cmd, "stale")
        cognition = self.primary_cognition
        creature = self.habitat.primary_creature
        brain = self.brain

        def make_observation():
            return self.habitat.get_observation(creature=creature)

        try:
            if isinstance(cmd, SetBodyStateCommand):
                intervention = apply_body_override(
                    creature, cognition, habitat_tick=self.habitat.tick,
                    care_profile="legacy", brain=brain, make_observation=make_observation,
                    hunger=cmd.hunger, energy=cmd.energy, fatigue=cmd.fatigue,
                    curiosity=cmd.curiosity)
                detail = {"intervention": intervention, "body_state": creature.body_state.to_dict()}
            elif isinstance(cmd, RestoreBodyBaselineCommand):
                intervention = restore_body_baseline_for_actor(
                    creature, cognition, habitat_tick=self.habitat.tick,
                    care_profile="legacy", brain=brain, make_observation=make_observation)
                detail = {"intervention": intervention, "body_state": creature.body_state.to_dict()}
            elif isinstance(cmd, SetSteeringCommand):
                detail = {"steering": apply_set_steering(
                    brain, cognition, direction_id=cmd.direction_id, enabled=cmd.enabled,
                    alpha=cmd.alpha, mode=cmd.mode, preview=cmd.preview,
                    make_observation=make_observation)}
            elif isinstance(cmd, PreviewControlLabCommand):
                detail = {"preview": apply_preview_command(
                    brain, cognition, make_observation=make_observation,
                    direction_id=cmd.direction_id, alpha=cmd.alpha, enabled=cmd.enabled)}
            else:
                return self._control_lab_ack(cmd, "error", f"Unsupported Control Lab command {cmd.command!r}")
        except ValueError as err:
            return self._control_lab_ack(cmd, "error", str(err))
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
        log_control_lab_event(self.log_file, {
            "command": cmd.command, "mochling_id": PRIMARY_ACTOR_ID, "player_seq": seq,
            "tick": self.habitat.tick, "world_id": self.world_id,
            "timeline_epoch": self.timeline_epoch, "detail": detail,
        })
        return self._control_lab_ack(cmd, "ok", mochling_id=PRIMARY_ACTOR_ID, **detail)

    def _capture_experiment_snapshot(self) -> Dict[str, Any]:
        """Serialize the whole world via the canonical save path (in-memory)."""
        brain = self.brain if getattr(self.brain, "checkpoint_identity", None) else None
        data = TerrariumSaveManager.save_to_dict(
            self.habitat, self.memory_bank, self.appearance, str(self.checkpoint_path),
            seed=self.seed, brain=brain, simulation_time=self.simulation_time,
            is_paused=self.is_paused, speed_multiplier=self.speed_multiplier,
            time_since_last_cognition=self.time_since_last_cognition,
            last_caretaker_utterance=self.last_caretaker_utterance,
            last_mochi_utterance=self.last_mochi_utterance,
            last_mochi_utterance_seq=self.last_mochi_utterance_seq,
            action_event_seq=self.action_event_seq,
            last_applied_player_seq=self.last_applied_player_seq,
            sleep_consolidation_count=self.sleep_consolidation_count,
            mochling_name=self.mochling_name,
        )
        summary = {
            "has_snapshot": True,
            "captured_tick": self.habitat.tick,
            "captured_sim_time": self.simulation_time,
            "captured_world_id": self.world_id,
        }
        self._experiment_snapshot = {"data": data, "summary": summary}
        return summary

    def _restore_experiment_snapshot(self) -> Dict[str, Any]:
        if self._experiment_snapshot is None:
            raise ValueError("no experiment snapshot captured in this world; capture_experiment_snapshot first")
        data = copy.deepcopy(self._experiment_snapshot["data"])
        brain = self.brain if getattr(self.brain, "checkpoint_identity", None) else None
        load_meta = TerrariumSaveManager.restore_from_dict(
            data, habitat=self.habitat, memory_bank=self.memory_bank, brain=brain)
        self.mochling_name = load_meta["mochling_name"]
        self._last_say_ack = None
        if load_meta.get("appearance") is not None:
            self.appearance = load_meta["appearance"]
        if "simulation_time" in load_meta:
            self.simulation_time = float(load_meta["simulation_time"])
        if "time_since_last_cognition" in load_meta:
            self.time_since_last_cognition = float(load_meta["time_since_last_cognition"])
        if "last_applied_player_seq" in load_meta:
            self.last_applied_player_seq = int(load_meta["last_applied_player_seq"])
        if "sleep_consolidation_count" in load_meta:
            self.sleep_consolidation_count = int(load_meta["sleep_consolidation_count"])
        if "last_caretaker_utterance" in load_meta:
            self.last_caretaker_utterance = load_meta["last_caretaker_utterance"]
        if "last_mochi_utterance" in load_meta:
            self.last_mochi_utterance = load_meta["last_mochi_utterance"]
        if "last_mochi_utterance_seq" in load_meta:
            self.last_mochi_utterance_seq = int(load_meta["last_mochi_utterance_seq"])
        if "action_event_seq" in load_meta:
            self.action_event_seq = int(load_meta["action_event_seq"])
        # The learning plane describes one timeline only; the restored world
        # starts a fresh presentation history rather than splicing timelines.
        self.decision_history = []
        self.last_engram_write = None
        self.consolidation_events = []
        self.primary_cognition.last_explanation = None
        if load_meta.get("seed") is not None:
            self.seed = int(load_meta["seed"])
        if load_meta.get("is_paused") is not None:
            self.is_paused = bool(load_meta["is_paused"])
        if load_meta.get("speed_multiplier") is not None:
            self.speed_multiplier = float(load_meta["speed_multiplier"])
        # Structural world replacement: advance the timeline epoch, mint a new
        # world id and flag the presentation sync, exactly like load_world.
        self.timeline_epoch += 1
        self.world_id = new_world_id()
        self._pending_presentation_sync = True
        # The restored timeline starts clean at baseline: no active steering.
        clear_actor_steering(self.primary_cognition)
        return copy.deepcopy(self._experiment_snapshot["summary"])

    def _dispatch_control_lab_world_command(self, cmd) -> Dict[str, Any]:
        seq = getattr(cmd, "player_seq", 0)
        if self._control_lab_stale(seq):
            return self._control_lab_ack(cmd, "stale")
        try:
            if isinstance(cmd, CaptureExperimentSnapshotCommand):
                detail = {"snapshot": self._capture_experiment_snapshot()}
            elif isinstance(cmd, RestoreExperimentSnapshotCommand):
                detail = {"restored": self._restore_experiment_snapshot(),
                          "tick": self.habitat.tick}
            else:
                return self._control_lab_ack(cmd, "error", f"Unsupported Control Lab command {cmd.command!r}")
        except ValueError as err:
            return self._control_lab_ack(cmd, "error", str(err))
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
        log_control_lab_event(self.log_file, {
            "command": cmd.command, "player_seq": seq, "tick": self.habitat.tick,
            "world_id": self.world_id, "timeline_epoch": self.timeline_epoch, "detail": detail,
        })
        return self._control_lab_ack(cmd, "ok", **detail)

    def dispatch_command(self, cmd_input: PlayerCommand | Dict[str, Any] | str) -> Optional[Dict[str, Any]]:
        """Dispatch and execute an incoming player command safely."""
        if isinstance(cmd_input, (dict, str)):
            cmd = parse_player_command(cmd_input)
        else:
            cmd = cmd_input

        if isinstance(cmd, (PairMochlingsCommand, ArchiveMochlingCommand)):
            # Archive/restore transitions invalidate any captured snapshot.
            self._experiment_snapshot = None
            return {"type": "player_ack", "status": "error", "command": cmd.command,
                    "message": "Pairing requires a population session; launch with --creatures 2",
                    "last_applied_player_seq": self.last_applied_player_seq}
        # Control Lab commands: exact actor resolution BEFORE sequence bookkeeping.
        if isinstance(cmd, (SetBodyStateCommand, RestoreBodyBaselineCommand, SetSteeringCommand, PreviewControlLabCommand)):
            if cmd.mochling_id not in (None, PRIMARY_ACTOR_ID):
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": f"Unknown mochling_id {cmd.mochling_id!r}; this session owns only {PRIMARY_ACTOR_ID}",
                        "last_applied_player_seq": self.last_applied_player_seq}
            return self._dispatch_control_lab_actor_command(cmd)
        if isinstance(cmd, (CaptureExperimentSnapshotCommand, RestoreExperimentSnapshotCommand)):
            return self._dispatch_control_lab_world_command(cmd)
        if isinstance(cmd, GuideToNestCommand):
            # Nest guidance is a population-runtime caretaker intervention; the
            # single-creature session rejects it clearly instead of guessing.
            return {"type": "player_ack", "status": "error", "command": cmd.command,
                    "message": "guide_to_nest applies to population sessions with a shared nest; "
                               "this single-creature session does not support it",
                    "last_applied_player_seq": self.last_applied_player_seq}
        seq = getattr(cmd, "player_seq", 0)
        # A sequenced SAY must have exactly-once side effects. Replaying an ACK
        # does not append a second dialogue turn or run another inference.
        cached_say = getattr(self, "_last_say_ack", None)
        if (isinstance(cmd, SayCommand) and seq > 0 and cached_say is not None
                and seq == cached_say["player_seq"]
                and seq <= self.last_applied_player_seq):
            if cmd.text == cached_say["text"]:
                return dict(cached_say)
            return {"type": "player_ack", "status": "stale", "command": "say",
                    "last_applied_player_seq": self.last_applied_player_seq}
        is_stale = (seq > 0 and
                    (seq < self.last_applied_player_seq or
                     (isinstance(cmd, (SayCommand, HandFeedCommand, RenameMochlingCommand)) and seq == self.last_applied_player_seq)))
        if is_stale:
            return {"type": "player_ack", "status": "stale", "command": cmd.command,
                    "last_applied_player_seq": self.last_applied_player_seq}
        # This session owns exactly one real actor, the primary. An explicit
        # other mochling_id is an unsupported target, not a primary fallback.
        if isinstance(cmd, (SayCommand, TouchMochlingCommand, HandFeedCommand, RenameMochlingCommand,
                            SetMemoryEnabledCommand)) and cmd.mochling_id not in (None, PRIMARY_ACTOR_ID):
            return {"type": "player_ack", "status": "error", "command": cmd.command,
                    "message": f"Unknown mochling_id {cmd.mochling_id!r}; this session owns only {PRIMARY_ACTOR_ID}",
                    "last_applied_player_seq": self.last_applied_player_seq}
        if isinstance(cmd, RenameMochlingCommand):
            self.mochling_name = cmd.name
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {'type': 'player_ack', 'status': 'ok', 'command': cmd.command,
                    'mochling_id': PRIMARY_ACTOR_ID, 'name': cmd.name,
                    'last_applied_player_seq': self.last_applied_player_seq}
        if isinstance(cmd, HandFeedCommand):
            result = hand_feed(self.habitat, self.habitat.primary_creature, PRIMARY_ACTOR_ID,
                               cmd.entity_id, seq, regrow_at_origin=False)
            if result['status'] == 'ok':
                self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
                self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
                self._pin_care_explanation(result['event'])
            return {'type': 'player_ack', **result, 'command': cmd.command,
                    'last_applied_player_seq': self.last_applied_player_seq}
        if isinstance(cmd, SetMemoryEnabledCommand):
            # Live H2 ablation: the very next decision runs with the new flag.
            self.brain.memory_enabled = cmd.enabled
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {"type": "player_ack", "status": "ok", "command": cmd.command,
                    "mochling_id": PRIMARY_ACTOR_ID,
                    "memory_enabled": self.brain.memory_enabled,
                    "last_applied_player_seq": self.last_applied_player_seq}
        if isinstance(cmd, SetGardenModeCommand):
            garden = getattr(self.habitat, "garden", None)
            if garden is None:
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": "No garden is enabled in this world",
                        "last_applied_player_seq": self.last_applied_player_seq}
            garden.set_observation_mode(self.habitat, cmd.mode)
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {"type": "player_ack", "status": "ok", "command": cmd.command,
                    "mode": garden.observation_mode,
                    "last_applied_player_seq": self.last_applied_player_seq}
        # Loading must complete identity/schema preflight before any live mutation.
        if not isinstance(cmd, LoadWorldCommand):
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)

        if isinstance(cmd, PlaceBrambleCommand):
            if cmd.x is not None and not (0.0 <= cmd.x <= float(self.habitat.width)):
                return {
                    "type": "player_ack",
                    "status": "error",
                    "command": cmd.command,
                    "message": f"place_bramble x {cmd.x!r} is outside the world horizontal bounds 0..{self.habitat.width}",
                    "last_applied_player_seq": self.last_applied_player_seq,
                }
            try:
                self.habitat.bramblebounce.place(cmd.x)
            except ValueError as err:
                return {
                    "type": "player_ack",
                    "status": "error",
                    "command": cmd.command,
                    "message": str(err),
                    "last_applied_player_seq": self.last_applied_player_seq,
                }
            return {
                "type": "player_ack",
                "status": "ok",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "place_bramble",
                "x": cmd.x,
            }

        if isinstance(cmd, BeginGrabCommand):
            ok = self.habitat.begin_grab(cmd.entity_id, seq=seq, x=cmd.x, y=cmd.y)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "begin_grab",
                "entity_id": cmd.entity_id,
            }

        elif isinstance(cmd, MoveGrabbedCommand):
            ok = self.habitat.move_grabbed(cmd.entity_id, cmd.x, cmd.y, seq=seq)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "move_grabbed",
                "entity_id": cmd.entity_id,
            }

        elif isinstance(cmd, EndGrabCommand):
            ok = self.habitat.end_grab(cmd.entity_id, cmd.x, cmd.y, seq=seq, vx=cmd.vx)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "end_grab",
                "entity_id": cmd.entity_id,
            }

        elif isinstance(cmd, MoveHandCommand):
            ok = self.habitat.move_hand(cmd.x, cmd.y, seq=seq)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "move_hand",
            }

        elif isinstance(cmd, PointAtCommand):
            ok = self.habitat.point_at(cmd.entity_id, seq=seq)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "point_at",
                "pointed_entity_id": cmd.entity_id,
            }

        elif isinstance(cmd, TouchMochlingCommand):
            ok = self.habitat.touch_mochling(cmd.is_touching, seq=seq)
            return {
                "type": "player_ack",
                "status": "ok" if ok else ("stale" if is_stale else "error"),
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "touch_mochling",
                "is_touching": cmd.is_touching,
            }

        elif isinstance(cmd, MoveObjectCommand):
            ok = self.habitat.move_entity(cmd.entity_id, cmd.x, cmd.y)
            return {
                "type": "player_ack",
                "status": "ok" if ok else "entity_not_found",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "move_object",
            }

        elif isinstance(cmd, MovePointerCommand):
            ok = self.habitat.move_hand(cmd.x, cmd.y, seq=seq)
            return {
                "type": "player_ack",
                "status": "ok" if ok else "error",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "move_pointer",
            }

        elif isinstance(cmd, SpawnObjectCommand):
            eid = self.habitat.spawn_entity(
                kind=cmd.kind,
                shape=cmd.shape,
                color=cmd.color,
                x=cmd.x,
                y=cmd.y,
            )
            return {
                "type": "player_ack",
                "status": "ok",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "spawn_object",
                "entity_id": eid,
            }

        elif isinstance(cmd, PauseCommand):
            self.set_paused(True)
            return {"type": "player_ack", "status": "ok", "command": "pause",
                    "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                    "last_applied_player_seq": self.last_applied_player_seq, "is_paused": True}

        elif isinstance(cmd, ResumeCommand):
            self.set_paused(False)
            return {"type": "player_ack", "status": "ok", "command": "resume",
                    "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                    "last_applied_player_seq": self.last_applied_player_seq, "is_paused": False}

        elif isinstance(cmd, StepCommand):
            # Single-step while paused, with decision attribution: the ACK says
            # which world, tick, and actor decision the step actually produced.
            seq_before = self.action_event_seq
            state = self.step(force_step=True)
            actor_decisions: Dict[str, Dict[str, Any]] = {}
            if self.action_event_seq > seq_before:
                last_row = self.decision_history[-1] if self.decision_history else None
                if last_row is not None:
                    actor_decisions[PRIMARY_ACTOR_ID] = build_step_decision_summary(
                        PRIMARY_ACTOR_ID,
                        action_event_seq=self.action_event_seq,
                        decision_tick=int(last_row.get("tick", 0)),
                        proposed_action={"verb": last_row.get("selected_verb", "wait"),
                                         "target_id": last_row.get("target_id")},
                        executed_action=copy.deepcopy(last_row.get("executed_action")),
                        action_status=str(last_row.get("action_status", "")),
                        execution_source=str(last_row.get("execution_source", "controller")),
                    )
            return build_step_ack(
                world_id=self.world_id,
                timeline_epoch=self.timeline_epoch,
                tick=state.tick,
                last_applied_player_seq=self.last_applied_player_seq,
                actor_decisions=actor_decisions,
                target_actor_id=None,
            )

        elif isinstance(cmd, SetSpeedCommand):
            self.set_speed(cmd.speed)
            return {"type": "player_ack", "status": "ok", "last_applied_player_seq": self.last_applied_player_seq, "speed": self.speed_multiplier}

        elif isinstance(cmd, SaveWorldCommand):
            path = cmd.filepath or f"saves/terrarium_seed{self.seed}.json"
            saved_path = TerrariumSaveManager.save_to_file(
                filepath=path,
                habitat=self.habitat,
                memory_bank=self.memory_bank,
                appearance=self.appearance,
                checkpoint_id=str(self.checkpoint_path),
                seed=self.seed,
                brain=self.brain,
                simulation_time=self.simulation_time,
                is_paused=self.is_paused,
                speed_multiplier=self.speed_multiplier,
                time_since_last_cognition=self.time_since_last_cognition,
                last_caretaker_utterance=self.last_caretaker_utterance,
                last_mochi_utterance=self.last_mochi_utterance,
                last_mochi_utterance_seq=self.last_mochi_utterance_seq,
                action_event_seq=self.action_event_seq,
                last_applied_player_seq=self.last_applied_player_seq,
                sleep_consolidation_count=self.sleep_consolidation_count,
                mochling_name=self.mochling_name,
            )
            return {"type": "player_ack", "status": "ok", "command": "save_world", "last_applied_player_seq": self.last_applied_player_seq, "saved_path": str(saved_path)}

        elif isinstance(cmd, ListSavesCommand):
            from mochi.terrarium.population_session import _inspect_save_slots
            return {"type": "player_ack", "status": "ok", "command": "list_saves",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "slots": _inspect_save_slots()}

        elif isinstance(cmd, LoadWorldCommand):
            path = cmd.filepath or f"saves/terrarium_seed{self.seed}.json"
            load_meta = TerrariumSaveManager.load_from_file(
                filepath=path,
                habitat=self.habitat,
                memory_bank=self.memory_bank,
                brain=self.brain,
            )
            self.mochling_name = load_meta["mochling_name"]
            # A restored sequence belongs to a different saved timeline.
            self._last_say_ack = None
            if "appearance" in load_meta and load_meta["appearance"] is not None:
                self.appearance = load_meta["appearance"]
            if "simulation_time" in load_meta:
                self.simulation_time = float(load_meta["simulation_time"])
            if "time_since_last_cognition" in load_meta:
                self.time_since_last_cognition = float(load_meta["time_since_last_cognition"])
            if "last_applied_player_seq" in load_meta:
                self.last_applied_player_seq = int(load_meta["last_applied_player_seq"])
            if "sleep_consolidation_count" in load_meta:
                self.sleep_consolidation_count = int(load_meta["sleep_consolidation_count"])
            if "last_caretaker_utterance" in load_meta:
                self.last_caretaker_utterance = load_meta["last_caretaker_utterance"]
            if "last_mochi_utterance" in load_meta:
                self.last_mochi_utterance = load_meta["last_mochi_utterance"]
            if "last_mochi_utterance_seq" in load_meta:
                self.last_mochi_utterance_seq = int(load_meta["last_mochi_utterance_seq"])
            if "action_event_seq" in load_meta:
                self.action_event_seq = int(load_meta["action_event_seq"])
            # The learning plane describes one timeline only. A loaded world
            # starts a fresh presentation history rather than splicing timelines.
            self.decision_history = []
            self.last_engram_write = None
            self.consolidation_events = []
            self.primary_cognition.last_explanation = None
            # Structural world replacement: advance timeline epoch and flag presentation sync
            self.timeline_epoch += 1
            self.world_id = new_world_id()
            self._pending_presentation_sync = True
            # A loaded world starts without the previous timeline's arch.
            self.habitat.bramblebounce.place(None)
            if "seed" in load_meta and load_meta["seed"] is not None:
                self.seed = int(load_meta["seed"])
            if "is_paused" in load_meta and load_meta["is_paused"] is not None:
                self.is_paused = bool(load_meta["is_paused"])
            if "speed_multiplier" in load_meta and load_meta["speed_multiplier"] is not None:
                self.speed_multiplier = float(load_meta["speed_multiplier"])
            # A loaded world is a different timeline: any snapshot captured in
            # this world must not be restorable into it.
            self._experiment_snapshot = None
            return {"type": "player_ack", "status": "ok", "command": "load_world",
                    "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                    "last_applied_player_seq": self.last_applied_player_seq, "loaded_path": str(path), "tick": self.habitat.tick}

        elif isinstance(cmd, SayCommand):
            response = self.handle_say(cmd.text)
            ack = {
                "type": "player_ack",
                "status": "ok",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "say",
                "text": cmd.text,
                "mochi_response": response,
            }
            if seq > 0:
                ack["player_seq"] = seq
                self._last_say_ack = dict(ack)
            return ack

        elif isinstance(cmd, ResetWorldCommand):
            self.reset_world(seed=cmd.seed)
            return {"type": "player_ack", "status": "ok", "command": "reset_world",
                    "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                    "last_applied_player_seq": self.last_applied_player_seq, "seed": self.seed}

        return None

    def _pin_care_explanation(self, care_event: Dict[str, Any]) -> None:
        """Assemble and pin the L1a care hand-feed receipt for the primary actor.

        A hand-feed runs no cognitive tick, so the decision-row count is
        captured unchanged around the feed; the receipt says exactly that.
        """
        decisions = len(self.primary_cognition.decision_history)
        event = assemble_care_event({
            "actor_id": PRIMARY_ACTOR_ID,
            "actor_name": self.mochling_name,
            "timeline_epoch": self.timeline_epoch,
            "tick": self.habitat.tick,
            "sim_time": self.habitat.sim_clock,
            "care_event": care_event,
            "decisions_before": decisions,
            "decisions_after": decisions,
            "checkpoint_id": _checkpoint_label(self.brain),
            "care_profile": "legacy",
            "environment_profile": getattr(self.habitat, "profile", "flat_debug"),
        })
        if event is not None:
            self.primary_cognition.last_explanation = event

    def handle_say(self, text: str) -> str:
        """Handle caretaker dialogue input, update rolling context, and generate prefix-conditioned Mochling speech.

        Delegates to the actor-explicit `handle_caretaker_say` bound to this
        session's single primary cognition owner and creature. The behavior is
        unchanged; only the ownership binding is now explicit.
        """
        return handle_caretaker_say(
            self.brain, self.habitat, self.primary_cognition, self.habitat.primary_creature, text
        )

    def step_cognition(self) -> WorldState:
        """Execute one cognitive decision tick, step physiology, and form episodic memories."""
        start_time = time.perf_counter()

        # 1. Sense world
        current_obs = self.habitat.get_observation()
        before = None
        if self.log_file:
            before = TerrariumSaveManager.save_to_dict(
                self.habitat, self.memory_bank, self.appearance, str(self.checkpoint_path),
                brain=self.brain, simulation_time=self.simulation_time,
                is_paused=self.is_paused,
                speed_multiplier=self.speed_multiplier,
                time_since_last_cognition=self.time_since_last_cognition,
                last_caretaker_utterance=self.last_caretaker_utterance,
                last_mochi_utterance=self.last_mochi_utterance,
                last_mochi_utterance_seq=self.last_mochi_utterance_seq,
                action_event_seq=self.action_event_seq,
                last_applied_player_seq=self.last_applied_player_seq,
                sleep_consolidation_count=self.sleep_consolidation_count,
            )
            encoded = self.brain.encoder.encode([current_obs])
            input_tensors = {
                k: v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v
                for k, v in vars(encoded).items()
            }

        # 2. Organism Action Selection with Bounded Exploration
        # Control Lab pre-decision hook: capture the pre-decision body and,
        # only while steering is ACTIVE, a non-mutating baseline-vs-steered
        # counterfactual preview from this exact pre-decision state. With
        # steering off this performs ZERO extra forward passes.
        control_lab = self.primary_cognition.control_lab
        cl_body_before = self.habitat.body_state.to_dict()
        cl_steering = getattr(self.brain, "steering_config", None)
        cl_steering_active = cl_steering is not None and cl_steering.is_active
        cl_preview = None
        if cl_steering_active:
            cl_preview = compute_counterfactual_preview(
                self.brain, current_obs, cl_steering,
                direction_id=control_lab.get("steering_direction_id", "satiety_action_query"))
            control_lab["last_preview"] = cl_preview
        action = self.brain.decide(current_obs)
        telemetry = self.brain.get_last_selection_telemetry()
        mem_state = self.brain.get_last_memory_state() or {}
        retrieved = mem_state.get("engrams_retrieved", [])

        # 3. Apply cognitive action to habitat
        outcome, action_deltas = self.habitat.apply_cognitive_action(action)
        self.action_event_seq += 1

        # 4. Physiology engine step ONCE per cognitive tick (including nest rest bonus)
        novel_count = self.habitat.count_novel_stimuli()
        in_nest = self.habitat.is_in_nest()
        self.habitat.body_state, phys_deltas = self.habitat.physiology.step(
            current=self.habitat.body_state,
            action_verb=outcome.executed_action.verb.value,
            nutrition_gained=outcome.nutrition_gained,
            novel_stimuli_count=novel_count,
            in_nest=in_nest,
        )
        deltas = {**action_deltas, **phys_deltas}

        # 4b. Deterministic circadian rest dynamics (day/night sleep rhythm)
        self.habitat.sim_clock += self.cognition_interval
        # A due flag raised by a previous standalone habitat tick (where no
        # session consumer exists) must still be consumed here.
        # apply_circadian_rest() describes only THIS tick's transition, so
        # capture any pending flag before recomputing it.
        pending_consolidation = self.habitat.sleep_consolidation_due
        self.habitat.apply_circadian_rest(
            action_verb=outcome.executed_action.verb.value,
            deltas=deltas,
            sim_time=self.habitat.sim_clock,
        )
        if pending_consolidation or self.habitat.sleep_consolidation_due:
            self.habitat.sleep_consolidation_due = False
            self.sleep_consolidation_count += 1
            self.last_sleep_consolidation_audit = self.memory_bank.sleep_consolidate()
            audit = self.last_sleep_consolidation_audit or {}
            # Presentation tick matches the decision record for this step
            # (habitat.tick increments later in the same cognitive step).
            self.consolidation_events.append({
                "tick": self.habitat.tick + 1,
                "sim_time": round(self.habitat.sim_clock, 2),
                "consolidation_index": self.sleep_consolidation_count,
                "merged_count": audit.get("merged_count", 0),
                "consolidated_count": audit.get("consolidated_count", 0),
                "pruned_count": audit.get("pruned_count", 0),
                "remaining_count": audit.get("remaining_count", len(self.memory_bank)),
            })
            if len(self.consolidation_events) > 8:
                self.consolidation_events.pop(0)

        self.habitat.tick += 1
        new_obs = self.habitat.get_observation(attended_target_id=outcome.executed_action.target_id)

        # 5. Update working interaction state
        target_id = action.target_id or outcome.executed_action.target_id
        target_entity = next((e for e in current_obs.perceived_entities if e.id == target_id), None)
        is_contact = any(within_contact(e.distance, self.habitat.contact_distance) for e in new_obs.perceived_entities)

        self.habitat.working_state = update_working_state(
            current=self.habitat.working_state,
            proposed_action=action,
            executed_action=outcome.executed_action,
            outcome_status=outcome.status,
            target_entity=target_entity,
            is_at_contact=is_contact,
        )

        # 6. Caretaker touch reaction (subtle physiological calming / gentle novelty)
        if self.habitat.is_caretaker_touching:
            c_dist = self.habitat.creature_pos.distance_to(self.habitat.caretaker_pos)
            if c_dist <= 1.5:
                deltas["delta_curiosity"] = deltas.get("delta_curiosity", 0.0) + 0.02
                deltas["delta_fatigue"] = deltas.get("delta_fatigue", 0.0) - 0.01
                new_curiosity = min(1.0, max(0.0, self.habitat.body_state.curiosity + 0.02))
                new_fatigue = min(1.0, max(0.0, self.habitat.body_state.fatigue - 0.01))
                self.habitat.body_state = BodyState(
                    energy=self.habitat.body_state.energy,
                    hunger=self.habitat.body_state.hunger,
                    fatigue=new_fatigue,
                    curiosity=new_curiosity,
                )

        self.last_decision_latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 6b. Control Lab post-decision telemetry: record the pre/post diff for
        # this decision, then auto-clear a one-shot intervention so the next
        # tick returns strictly to baseline.
        cl_body_after = self.habitat.body_state.to_dict()
        control_lab["last_execution_diff"] = build_execution_diff(
            decision_tick=self.habitat.tick,
            direction_id=control_lab.get("steering_direction_id", "satiety_action_query"),
            mode=control_lab.get("steering_mode", "continuous"),
            steering_was_active=cl_steering_active,
            steering_alpha=float(cl_steering.alpha) if cl_steering is not None else 0.0,
            preview=cl_preview,
            telemetry=telemetry,
            proposed_action=action,
            executed_action=outcome.executed_action,
            action_status=outcome.status.value,
            execution_source="controller",
            body_before=cl_body_before,
            body_after=cl_body_after,
        )
        maybe_consume_one_shot(self.primary_cognition, self.habitat.tick,
                               steering_was_active=cl_steering_active)

        # 7. Process Experience (Episodic Memory Formation)
        # Deduplicating write path: one trace per (target, verb, outcome
        # bucket), refreshed on repeat, so a genuine success is not evicted
        # by later repetitive writes about other targets (M-B1 G6).
        engram, salience, wrote_mem, reasons = process_experience(
            observation_before=current_obs,
            proposed_action=action,
            executed_action=outcome.executed_action,
            outcome=outcome,
            deltas=deltas,
            body_state_after=self.habitat.body_state,
            memory_bank=self.memory_bank,
            tick=self.habitat.tick - 1,
        )
        if wrote_mem and engram:
            self.latest_written_engram_id = engram.id
            out_delta = dict(engram.content.outcome_delta or {})
            self.last_engram_write = {
                "tick": self.habitat.tick,
                "id": engram.id,
                "cue": decode_perceptual_features(engram.content.perceptual_features),
                "action_verb": engram.content.action_verb,
                "target_id": engram.content.target_id,
                "outcome_status": out_delta.get("status", ""),
                "delta_hunger": round(out_delta.get("delta_hunger", 0.0), 3),
                "delta_energy": round(out_delta.get("delta_energy", 0.0), 3),
                "reward": round(out_delta.get("reward", 0.0), 2),
                "salience": round(salience, 3),
            }

        # MVP-0.14 learning plane: record this decision (tick already advanced).
        # The entry keeps the proposed brain selection even when validation
        # clamps execution (e.g. EAT on a rock); the clamp surfaces through
        # action_status. All learning-plane records for one cognitive step
        # share this tick; internal engram timestamps stay pre-increment.
        self.decision_history.append({
            "tick": self.habitat.tick,
            "selected_verb": action.verb.value,
            "target_id": action.target_id,
            "action_status": outcome.status.value,
            # Additive care-pacing provenance, identical to the shared runtime's
            # rows: single-creature sessions always execute via the controller.
            "execution_source": "controller",
            "executed_action": outcome.executed_action.to_dict(),
            "raw_verb_probs": {k: round(v, 4) for k, v in (telemetry or {}).get("raw_verb_probs", {}).items()},
            "post_mask_verb_probs": {k: round(v, 4) for k, v in (telemetry or {}).get("post_mask_verb_probs", {}).items()},
            "exploration_fired": bool((telemetry or {}).get("exploration_fired", False)),
            "retrieved_memories": [
                {"id": m.get("id"), "similarity": round(float(m.get("similarity", 0.0)), 3)}
                for m in retrieved
            ],
            "memory_written": engram.id if (wrote_mem and engram) else None,
        })
        if len(self.decision_history) > 32:
            self.decision_history.pop(0)

        # L1a: assemble this actor's pinned explanation event for the tick.
        # Read-side only, from the values recorded above; a quiet tick pins
        # nothing and the previous event stays until the next notable one.
        explanation = assemble_for_tick(build_tick_evidence(
            actor_id=PRIMARY_ACTOR_ID,
            actor_name=self.mochling_name,
            timeline_epoch=self.timeline_epoch,
            tick=self.habitat.tick,
            sim_time=self.habitat.sim_clock,
            observation=current_obs,
            action=action,
            executed_action=outcome.executed_action,
            status=outcome.status.value,
            source="controller",
            body_gate=_BODY_GATE_STATUSES.get(outcome.status),
            telemetry=telemetry,
            engram_write=self.last_engram_write if wrote_mem else None,
            memory_written=engram.id if (wrote_mem and engram) else None,
            body_after=self.habitat.body_state.to_dict(),
            checkpoint_identity=getattr(self.brain, "checkpoint_identity", None),
            care_profile="legacy",
            environment_profile=getattr(self.habitat, "profile", "flat_debug"),
        ))
        if explanation is not None:
            self.primary_cognition.last_explanation = explanation

        # 8. Session Telemetry Logging (7-dimensional scientific audit record)
        if self.log_file:
            log_entry = {
                "telemetry_format": "scientific_audit_v2",
                "tick": self.habitat.tick,
                # 1. Ground truth world state
                "world_state": before,
                # 2. Sensory observation
                "observation": current_obs.to_dict(),
                # 3. Body state
                "body_state": current_obs.body_state.to_dict(),
                "body_state_after": self.habitat.body_state.to_dict(),
                "working_state": current_obs.working_state.to_dict(),
                "working_state_after": self.habitat.working_state.to_dict(),
                # 4. Model input representations & context
                "model_inputs": {
                    "encoded_sensory_batch": input_tensors,
                    "checkpoint_identity": self.brain.checkpoint_identity,
                    "ancestor_hash": self.brain.get_ancestor_hash(),
                    "ancestor_revision": self.brain.ancestor_revision,
                    "selector_rng_before": before["rng_state"]["action_selector"],
                    "dialogue_context_tokens": list(self.brain.context.token_ids) if hasattr(self.brain, "context") else [],
                    "last_caretaker_utterance": self.last_caretaker_utterance,
                    "last_selection_telemetry": self.brain.get_last_selection_telemetry() if hasattr(self.brain, "get_last_selection_telemetry") else None,
                    "memories_retrieved": [
                        next(e for e in before["memory_bank"]["engrams"] if e["id"] == m["id"])
                        for m in retrieved
                    ],
                },
                # 5. Proposed action
                "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
                # 6. Executed action (with status code)
                "executed_action": {
                    "verb": outcome.executed_action.verb.value,
                    "target_id": outcome.executed_action.target_id,
                    "status": outcome.status.value,
                },
                # 7. Outcome / reward / physiological delta
                "outcome": {
                    "status": outcome.status.value,
                    "nutrition_gained": outcome.nutrition_gained,
                    "reward": outcome.reward,
                    "deltas": deltas,
                    "memory_written": engram.id if wrote_mem and engram else None,
                },
                # Convenience flat fields for log consumers
                "creature_pos": [round(self.habitat.creature_pos.x, 2), round(self.habitat.creature_pos.y, 2)],
                "status": outcome.status.value,
                "nutrition_gained": outcome.nutrition_gained,
                "reward": outcome.reward,
                "memories_retrieved": [m["id"] for m in retrieved],
                "memory_written": engram.id if wrote_mem and engram else None,
                "motor_route": self.habitat.get_current_motor_route() if hasattr(self.habitat, "get_current_motor_route") else [],
                "caretaker_touching": self.habitat.is_caretaker_touching,
                "decision_latency_ms": round(self.last_decision_latency_ms, 2),
                "day_cycle": day_cycle_dict(
                    sim_time=self.habitat.sim_clock,
                    day_length=self.habitat.day_length,
                    sleep_ticks=self.habitat.sleep_ticks,
                    is_sleeping=self.habitat.is_sleeping,
                    sleep_episodes=self.habitat.sleep_episode_count,
                    consolidations=self.sleep_consolidation_count,
                ),
            }
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

        return self.get_world_state()

    def clear_caretaker_interactions(self) -> None:
        """Clear active caretaker manipulation state when client disconnects."""
        self.habitat.clear_caretaker_interactions()

    def _advance_simulation(self, simulated_dt: float) -> WorldState:
        """One fixed-substep path for realtime, headless and paused manual stepping."""
        import math
        if not math.isfinite(simulated_dt) or simulated_dt < 0:
            raise ValueError("Physics duration must be finite and nonnegative")
        remaining = simulated_dt
        while remaining > 1e-12:
            # Stop exactly at the next cognition boundary, including a saved remainder.
            step_dt = min(.05, remaining, self.cognition_interval - self.time_since_last_cognition)
            self.habitat.step_physics(step_dt)
            self.simulation_time += step_dt
            self.time_since_last_cognition += step_dt
            remaining -= step_dt
            if self.time_since_last_cognition >= self.cognition_interval - 1e-12:
                self.time_since_last_cognition = max(0., self.time_since_last_cognition - self.cognition_interval)
                self.step_cognition()
        return self.get_world_state()

    def step_physics(self, dt: float = .05) -> WorldState:
        """Advance by wall-frame dt times speed; cognition follows simulated time."""
        if self.is_paused:
            return self.get_world_state()
        return self._advance_simulation(dt * self.speed_multiplier)

    def step(self, force_step: bool = False) -> WorldState:
        """Advance one baseline cognition interval times speed, optionally while paused."""
        if self.is_paused and not force_step:
            return self.get_world_state()
        return self._advance_simulation(self.cognition_interval * self.speed_multiplier)

    def get_world_state(self) -> WorldState:
        """Construct frontend-safe world state representation.

        Composed from the actor-explicit view helpers bound to this session's
        single primary cognition owner and creature; output is unchanged.
        """
        sync_flag = self._pending_presentation_sync
        self._pending_presentation_sync = False

        entities_views = build_entity_views(self.habitat)
        mochling_view = build_mochling_state_view(
            self.habitat, self.habitat.primary_creature, self.primary_cognition,
            timeline_epoch=self.timeline_epoch, presentation_sync=sync_flag)
        player_view = build_caretaker_view(self.habitat, self.last_caretaker_utterance)
        debug_view = build_debug_telemetry_view(self.primary_cognition)
        recent_engrams = build_recent_engrams(self.memory_bank)

        checkpoint_ident = None
        raw_ident = getattr(self.brain, "checkpoint_identity", None)
        if isinstance(raw_ident, dict):
            checkpoint_ident = {
                k: str(raw_ident[k])
                for k in ("checkpoint_id", "sha256")
                if k in raw_ident and isinstance(raw_ident[k], (str, int, float))
            }

        return WorldState(
            tick=self.habitat.tick,
            sim_time=round(self.simulation_time, 2),
            is_paused=self.is_paused,
            speed_multiplier=self.speed_multiplier,
            bounds={"width": self.habitat.width, "height": self.habitat.height},
            nest={"x": self.habitat.nest_pos.x, "y": self.habitat.nest_pos.y, "radius": self.habitat.nest_radius},
            entities=entities_views,
            mochling=mochling_view,
            player=player_view,
            last_applied_player_seq=self.habitat.last_applied_player_seq,
            type="world_state",
            inspected_actor={"id": PRIMARY_ACTOR_ID, "name": self.mochling_name},
            debug_telemetry=debug_view,
            recent_engrams=recent_engrams,
            habitat_profile=getattr(self.habitat, "profile", "flat_debug"),
            topology=self.habitat.topology.to_dict() if getattr(self.habitat, "topology", None) else None,
            checkpoint_identity=checkpoint_ident,
            timeline_epoch=self.timeline_epoch,
            world_id=self.world_id,
            presentation_sync=sync_flag,
            day_cycle=build_day_cycle_view(self.habitat, self.primary_cognition),
            # Deep copies: a returned snapshot shares no mutable state with
            # the session buffers, so in-process consumers cannot corrupt
            # recorded telemetry.
            learning_plane=build_learning_plane_view(self.primary_cognition),
            care=care_view(
                self.habitat,
                [(PRIMARY_ACTOR_ID, self.habitat.primary_creature)],
                diagnostics_context={
                    PRIMARY_ACTOR_ID: {
                        "cognition": self.primary_cognition,
                        "is_guiding": False,
                        "family_reasons": [],
                    }
                },
            ),
            garden=(self.habitat.garden.summary()
                    if getattr(self.habitat, "garden", None) is not None else None),
            explanation=copy.deepcopy(self.primary_cognition.last_explanation),
            control_lab=build_control_lab_view(
                self.habitat.primary_creature, self.primary_cognition, self.brain),
            experiment_snapshot=(copy.deepcopy(self._experiment_snapshot["summary"])
                                 if self._experiment_snapshot is not None else None),
            weather=self.habitat.weather_view(),
            bramblebounce=self.habitat.bramblebounce.snapshot(),
        )

"""PopulationSession: TCP-server adapter for one shared-world population.

This is the backend entry point for the October 28 two-creature demo transport.
It wraps a real `SharedWorldRuntime` (independent controllers in ONE shared
habitat) behind the exact surface the normal `TerrariumServer` expects from a
`TerrariumSession`:

    step_physics(dt)  step()  get_world_state()  dispatch_command(cmd)
    clear_caretaker_interactions()  is_paused  speed_multiplier  habitat
    last_applied_player_seq  _last_say_ack

The server therefore stays single and unchanged; it cannot tell the
difference except through the population WorldState it broadcasts.

Root CLI integration (CLI itself is owned by the root integrator):

    session = PopulationSession(
        checkpoint_path=...,     # resolved locally; no download, no fallback
        seed=42,
        count=2,                 # founders: mochi-1, mochi-2 (stable IDs)
        habitat_profile="layered_habitat",
        day_length=240.0,
        ancestor_name="qyxu1994/instanton-childes-heavy",
    )
    server = TerrariumServer(session=session, host=..., port=..., base_tick_rate=...)

There is NO global current-actor swap anywhere: every envelope, say reply,
touch effect and save record is bound to an explicit actor. The top-level
WorldState fields remain the PRIMARY actor's compatibility views; the ordered
`mochlings` envelopes carry each actor's own state, telemetry, engrams and
learning plane. Shared placement, pointing and grabbing stay world-level.
"""
from __future__ import annotations

import copy
from collections import deque
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_retrieval_key,
)
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.garden import GARDEN_MODE_TO_OBSERVATION
from mochi.terrarium.control_lab import (
    apply_body_override,
    apply_preview_command,
    apply_set_steering,
    build_control_lab_view,
    clear_actor_steering,
    log_control_lab_event,
    restore_body_baseline_for_actor,
)
from mochi.terrarium.creature import DEFAULT_BODY_STATE
from mochi.terrarium.day_cycle import DAY_LENGTH_SECONDS
from mochi.terrarium.devices import DeviceGraph
from mochi.terrarium.daughter import DaughterNpc
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.spatial_history import SpatialHistory
from mochi.terrarium.care import care_view, derive_trait_labels, hand_feed
from mochi.terrarium.explanation import assemble_care_event
from mochi.terrarium.protocol import HandFeedCommand
from mochi.terrarium.population import CreatureActor, FAMILY_CAP, SharedWorldRuntime, create_founders, prepare_founder_scenario
from mochi.terrarium.population_persistence import PopulationSaveManager
from mochi.terrarium.protocol import (
    POPULATION_PROTOCOL_VERSION,
    BeginGrabCommand,
    CaptureExperimentSnapshotCommand,
    ClearDevicesCommand,
    ConnectDevicesCommand,
    DisconnectDevicesCommand,
    EndGrabCommand,
    GuideToNestCommand,
    LoadDevicePresetCommand,
    ListSavesCommand,
    LoadWorldCommand,
    MoveDeviceCommand,
    MochlingEnvelope,
    MoveGrabbedCommand,
    MoveHandCommand,
    MoveObjectCommand,
    MovePointerCommand,
    PairMochlingsCommand,
    ArchiveMochlingCommand,
    RenameMochlingCommand,
    PauseCommand,
    PlayerCommand,
    PlaceBrambleCommand,
    DaughterReciteCommand,
    DaughterInstallCommand,
    PlaceDeviceCommand,
    PointAtCommand,
    PreviewControlLabCommand,
    RemoveDeviceCommand,
    ResetWorldCommand,
    RestoreBodyBaselineCommand,
    RestoreExperimentSnapshotCommand,
    ResumeCommand,
    SaveWorldCommand,
    SayCommand,
    SetBodyStateCommand,
    SetGardenModeCommand,
    SetMaxCreaturesCommand,
    SetMemoryEnabledCommand,
    SetSteeringCommand,
    SetSpeedCommand,
    SpawnObjectCommand,
    StepCommand,
    TestDeviceCommand,
    TouchMochlingCommand,
    WorldState,
    parse_player_command,
)
from mochi.terrarium.session import (
    _checkpoint_label,
    build_caretaker_view,
    build_day_cycle_view,
    build_debug_telemetry_view,
    build_entity_views,
    build_learning_plane_view,
    build_mochling_state_view,
    build_recent_engrams,
    handle_caretaker_say,
)
from mochi.terrarium.session_attribution import (
    build_step_ack,
    build_step_decision_summary,
    new_world_id,
)

DEFAULT_ANCESTOR_NAME = "qyxu1994/instanton-childes-heavy"

# --- WS-5 caretaker comfort petting (authored world rules, not learning) ---
# One gentle pet writes at most one comfort engram per actor per interval of
# SIMULATED time, so a held touch does not spam the memory bank. The relief is
# a small authored physiology credit, exactly like the hand-feed nutrition.
COMFORT_PET_INTERVAL_SECONDS: float = 15.0
COMFORT_PET_FATIGUE_RELIEF: float = 0.04
# A pet eases fatigue only for a body that is resting or running low; the
# threshold is gentler than the exhaustion warning (0.15) on purpose.
COMFORT_PET_LOW_ENERGY: float = 0.25
# Authored salience of a calm tactile comfort trace: deliberately well below
# the salience of a successful meal, and carrying zero reward.
COMFORT_ENGRAM_SALIENCE: float = 0.35

# --- WS-B Causal Construction Sandbox --------------------------------------
# Bounded rolling window of honest device audit events (each names its source
# as autonomous_occupancy or caretaker_test). World-side bookkeeping only;
# never a neural input and never shown to a controller.
DEVICE_EVENT_LOG_MAX: int = 64

# --- WS-5 Field Notes: purely observational per-world milestones -----------
# Each entry flips exactly once per world when the real event is observed;
# reset_world starts a fresh list. Nothing here feeds back into the world,
# perception or the controllers.
FIELD_NOTE_MILESTONES = (
    ("first_autonomous_meal", "First Autonomous Meal"),
    ("toy_time", "Toy Time"),
    ("taste_explorer", "Taste Explorer"),
    ("new_generation", "New Generation"),
    ("newborn_first_meal", "First Independent Steps"),
    ("causal_scientist", "Causal Scientist"),
)


def _fresh_milestones() -> List[Dict[str, Any]]:
    return [{"id": milestone_id, "label": label, "achieved": False}
            for milestone_id, label in FIELD_NOTE_MILESTONES]


class PopulationSession:
    """Server-facing session adapter around a `SharedWorldRuntime`.

    `runtime` may be passed directly (tests, headless drivers); otherwise the
    constructor builds real founder controllers from the supplied checkpoint,
    seed, count, habitat profile, day length and ancestor name. No fake brains
    and no downloads are ever used at runtime.
    """

    def __init__(
        self,
        runtime: Optional[SharedWorldRuntime] = None,
        *,
        checkpoint_path: Optional[str | Path] = None,
        seed: int = 42,
        count: int = 2,
        habitat_profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG,
        day_length: float = DAY_LENGTH_SECONDS,
        ancestor_name: str = DEFAULT_ANCESTOR_NAME,
        family_demo: bool = False,
        starter_food: bool = False,
        birth_scenario=None,
        care_profile: Optional[str] = None,
        max_creatures: int = FAMILY_CAP,
        research_rejection_engram_reward: Optional[float] = None,
        log_session: bool = False,
        log_dir: str | Path = "logs/sessions",
        record_history: bool = False,
        history_max_events: int = 4096,
        garden_mode: str = "off",
        speech_adapter_path: Optional[str | Path] = None,
        motor_adapter_path: Optional[str | Path] = None,
        picnic_layout: bool = False,
    ) -> None:
        if runtime is None:
            resolved = (
                resolve_checkpoint(explicit_path=checkpoint_path, allow_download=False)
                if checkpoint_path is not None else
                resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)
            )
            if not resolved.exists():
                raise FileNotFoundError(resolved)
            runtime = create_founders(
                seed=seed, count=count, checkpoint_path=resolved,
                profile=habitat_profile, ancestor_name=ancestor_name,
                day_length=day_length, family_demo=family_demo,
                starter_food=starter_food, birth_scenario=birth_scenario,
                care_profile=care_profile,
                max_creatures=max_creatures,
                research_rejection_engram_reward=research_rejection_engram_reward,
                speech_adapter_path=speech_adapter_path,
                motor_adapter_path=motor_adapter_path,
                picnic_layout=picnic_layout)
            checkpoint_path = resolved
        self.runtime = runtime
        self.habitat = runtime.habitat
        if garden_mode != "off" and getattr(self.habitat, "garden", None) is None:
            self.habitat.enable_garden(observation_mode=GARDEN_MODE_TO_OBSERVATION[garden_mode])
        # The garden is enabled after the runtime was constructed, so the
        # lab-channel switches are synced here as well.
        self.runtime._sync_memory_lab_channels()
        # Optional passive spatial history (off unless asked for). It reads the
        # audits the runtime already produced and records physical events; it holds
        # no RNG, touches no world/actor state, and cannot change a decision.
        # Optional session telemetry mirror: one JSONL line per cognition boundary,
        # likewise read-only, so a logged run and an unlogged run are
        # decision-identical (asserted in the test suite).
        self.history = (SpatialHistory(max_events=history_max_events)
                        if record_history else None)
        # A window is one world, not one population. Archiving or restoring an actor
        # advances the audit epoch (so IPC dedupe keys stay honest) but replaces no
        # world, so the recorder must keep its window: only a reset or a load starts
        # a new one.
        self.window_epoch: int = 1
        # Identity of each window, so a dump can name the world its data came from
        # even after a reset has already created the next window.
        self.window_identity: deque = deque(maxlen=8)
        self.log_session = log_session
        self.log_file: Optional[Path] = None
        self._logged_tick: Optional[int] = None
        self._logged_epoch: Optional[int] = None
        if log_session:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            # Two sessions with the same seed started in the same second must not
            # append to the same file. The name therefore carries a UUID4 nonce (from
            # os.urandom, so no simulation or Torch stream is touched) and the file is
            # created exclusively; if the name still collides, a suffix is added until
            # an exclusive create succeeds.
            nonce = uuid.uuid4().hex[:12]
            self.session_id = (f"terrarium_{int(time.time())}_{nonce}_"
                               f"seed_{runtime.habitat.seed}")
            base = log_path / f"{self.session_id}.jsonl"
            attempt = 0
            while True:
                candidate = base if attempt == 0 else base.with_name(
                    f"{base.stem}-{attempt}{base.suffix}")
                try:
                    with candidate.open("x", encoding="utf-8"):
                        pass
                except FileExistsError:
                    attempt += 1
                    continue
                self.log_file = candidate
                break
        self.habitat_profile = runtime.habitat.profile
        self.seed = runtime.habitat.seed
        # Identity of the world the current window belongs to (see dump_history).
        self.window_identity.append({"epoch": self.window_epoch,
                                     "seed": int(self.seed),
                                     "profile": str(self.habitat_profile)})
        # Kept so a 1.5 load can construct fresh actor owners (same trained
        # checkpoint) when the save carries more actors than the live runtime.
        self.checkpoint_path = checkpoint_path
        self.ancestor_name = ancestor_name
        # Shared runtime control (session-level, not per actor).
        self.is_paused: bool = False
        self.speed_multiplier: float = 1.0
        self.simulation_time: float = 0.0
        self.last_applied_player_seq: int = 0
        self._last_say_ack: Optional[Dict[str, Any]] = None
        self.timeline_epoch: int = 1
        # Experiment identity for this world instance; rotated on reset/load
        # and on population archive/restore transitions.
        self.world_id: str = new_world_id()
        self.runtime.timeline_epoch = self.timeline_epoch
        self._pending_presentation_sync: bool = False
        # In-memory Control Lab experiment snapshot; cleared by reset_world and
        # by any archive/restore transition so a stale population's snapshot can
        # never be restored into a different world.
        self._experiment_snapshot: Optional[Dict[str, Any]] = None
        # WS-5 comfort petting: last comfort engram write per actor, on the
        # deterministic world clock (habitat.sim_clock), never wall time.
        self._comfort_last_pet: Dict[str, float] = {}
        # WS-5 Field Notes: observational milestones for THIS world, plus the
        # per-actor sets of distinct edible item types eaten (for the
        # taste-explorer note). reset_world clears both.
        self._milestones: List[Dict[str, Any]] = _fresh_milestones()
        self._taste_types_by_actor: Dict[str, set] = {}
        # WS-B causal construction sandbox: the player's authored machine.
        # A deterministic world-side DeviceGraph (pressure plates, berry
        # dispensers, wiring) plus a bounded honest audit event log. It
        # steps on the world clock, spawns ordinary world entities, and is
        # never exposed to any Observation or controller input.
        self.devices: DeviceGraph = DeviceGraph()
        self.device_events: deque = deque(maxlen=DEVICE_EVENT_LOG_MAX)
        self.daughter: DaughterNpc = DaughterNpc()

    # --- Actor lookup (explicit, never a global current-actor swap) -------

    @property
    def actors(self) -> tuple[CreatureActor, ...]:
        return self.runtime.actors

    @property
    def primary_actor(self) -> CreatureActor:
        return self.runtime.actors[0]

    def _resolve_actor(self, mochling_id: Optional[str]) -> Optional[CreatureActor]:
        if mochling_id is None:
            return self.runtime.actors[0]
        return next((a for a in self.runtime.actors if a.id == mochling_id), None)

    # --- Shared runtime control -------------------------------------------

    def set_paused(self, paused: bool) -> None:
        self.is_paused = paused

    def set_speed(self, speed: float) -> None:
        self.speed_multiplier = max(0.25, min(8.0, speed))

    def clear_caretaker_interactions(self) -> None:
        """Release shared caretaker manipulations (incl. touch target) on disconnect."""
        self.habitat.clear_caretaker_interactions()

    def step_physics(self, dt: float = .05) -> WorldState:
        """Advance by wall-frame dt times speed; cognition follows simulated time."""
        if self.is_paused:
            return self.get_world_state()
        return self._advance(dt * self.speed_multiplier)

    def step(self, force_step: bool = False) -> WorldState:
        """Advance one common cognition interval times speed, optionally while paused."""
        if self.is_paused and not force_step:
            return self.get_world_state()
        return self._advance(self.runtime.interval * self.speed_multiplier)

    def _advance(self, simulated_dt: float) -> WorldState:
        # Advance in slices that end at a cognition boundary, so every decision is
        # observed. One `advance_physics` call can cross several boundaries (the
        # speed multiplier scales the interval) while keeping only the last audit, so
        # a frame-level observer would lose the earlier boundaries' events and
        # attribute their entity changes to the wrong actions. Slicing at a boundary
        # splits the microstep sequence exactly where it already resets, so physics
        # are unchanged.
        remaining = simulated_dt
        while remaining > 1e-12:
            state = self.runtime.actors[0].cognition.time_since_last_cognition
            until_boundary = max(0.0, self.runtime.interval - state)
            slice_dt = until_boundary if until_boundary > 1e-12 else remaining
            consumed = self.runtime.advance_physics(min(remaining, slice_dt))
            if consumed <= 0.0:
                break
            self.simulation_time += consumed
            remaining -= consumed
            # WS-B: the device graph evaluates on the same deterministic
            # world clock, at every physics/cognition boundary slice. It
            # only reads actor positions and spawns ordinary world entities;
            # it never touches observations or controllers.
            self._step_devices()
            self._observe_boundary()
        return self.get_world_state()

    def _step_devices(self) -> None:
        """Evaluate world-side causal devices; record honest bounded audits."""
        events = self.devices.step(self.habitat, self.runtime.actors,
                                   self.habitat.sim_clock)
        self.daughter.step_pavilion_chime(self.habitat, self.runtime.actors,
                                          self.habitat.sim_clock)
        if events:
            self.device_events.extend(events)

    def _observe_boundary(self, runtime=None) -> None:
        """Passive observer call: never returns a value into the simulation path.

        Attached to the runtime's boundary hook, so it runs exactly once per cognition
        boundary even when one physics call crosses several (speed > 1.0). Both
        observers are read-only and idempotent: telemetry dedupes on (epoch, tick) and
        history ignores a boundary it has already seen.
        """
        if self.log_file is not None:
            self._log_step()
        if self.history is not None:
            self._record_history()
        self._observe_field_notes()

    # --- WS-5 Field Notes (purely observational) ----------------------------

    def _observe_field_notes(self) -> None:
        """Flip observational milestones on real events; never mutate the world.

        Reads the last cognition boundary's audits (each carries the pre-action
        world snapshot, so consumed food and pushed toys are still inspectable)
        and the live actor lineage records. Every check is idempotent, so being
        called on a physics slice without a new boundary changes nothing.
        """
        audits = self.runtime.last_step_audits or {}
        for actor in self.runtime.actors:
            audit = audits.get(actor.id)
            if not audit:
                continue
            executed = audit.get("executed_action") or {}
            verb = str(executed.get("verb") or "").lower()
            status = str(executed.get("status") or "")
            source = str(executed.get("source") or "")
            if status != "success" or source != "controller":
                continue
            generation = int(getattr(actor.life, "generation", 0) or 0)
            if verb == "eat":
                # A hand-feed runs no cognitive tick and produces no audit, so
                # an audited controller EAT is by construction autonomous.
                if generation == 0:
                    self._achieve_milestone("first_autonomous_meal")
                else:
                    self._achieve_milestone("newborn_first_meal")
                self._record_eaten_item_type(actor.id, audit,
                                             executed.get("target_id"))
            elif verb == "push":
                entity = ((audit.get("world_state") or {}).get("entities")
                          or {}).get(executed.get("target_id"))
                if entity is not None and self._is_toy_snapshot(entity):
                    self._achieve_milestone("toy_time")
        if any(int(getattr(a.life, "generation", 0) or 0) >= 1
               for a in self.runtime.actors):
            self._achieve_milestone("new_generation")

    def _achieve_milestone(self, milestone_id: str) -> bool:
        """Mark one milestone achieved; returns False if it already was."""
        for milestone in self._milestones:
            if milestone["id"] == milestone_id:
                if milestone["achieved"]:
                    return False
                milestone["achieved"] = True
                return True
        return False

    @staticmethod
    def _is_toy_snapshot(entity: Dict[str, Any]) -> bool:
        """Whether an audit's pre-action entity snapshot is a toy."""
        entity_type = entity.get("entity_type")
        return str(getattr(entity_type, "value", entity_type)) == "toy"

    def _record_eaten_item_type(self, actor_id: str, audit: Dict[str, Any],
                                 target_id: Optional[str]) -> None:
        """Track distinct edible item types eaten by one actor (shape + color)."""
        if target_id is None:
            return
        entity = ((audit.get("world_state") or {}).get("entities")
                  or {}).get(target_id) or {}
        affordances = entity.get("affordances") or {}
        if not affordances.get("is_edible"):
            return
        shape = entity.get("shape")
        color = entity.get("color")
        item_type = (str(getattr(shape, "value", shape)),
                     str(getattr(color, "value", color)))
        eaten = self._taste_types_by_actor.setdefault(actor_id, set())
        eaten.add(item_type)
        if len(eaten) >= 2:
            self._achieve_milestone("taste_explorer")

    # --- WS-5 caretaker comfort petting -------------------------------------

    def _apply_comfort_pet(self, actor: CreatureActor) -> Optional[str]:
        """One gentle pet: a real grounded comfort engram, rate-limited per actor.

        Fires only on an in-range touch with `is_touching=True`. Rate limiting is
        keyed on the deterministic world clock (`habitat.sim_clock`), so replays
        under the same seed reproduce the exact same writes. The engram is a
        plain episodic trace of the tactile interaction: the caretaker's
        observable geometry from the actor's own current observation, the body
        state before the touch, and the honest physiological delta only. There
        is no fabricated happiness/comfort value and no reward: the world never
        claims subjective feeling. If the body is resting or low on energy, the
        pet grants a gentle authored fatigue relief (clamped to [0, 1]).

        Returns the new engram id, or None when rate-limited.
        """
        now = self.habitat.sim_clock
        last = self._comfort_last_pet.get(actor.id)
        if last is not None and now - last < COMFORT_PET_INTERVAL_SECONDS:
            return None
        self._comfort_last_pet[actor.id] = now
        observation = self.runtime.observation_for(actor)
        body_before = actor.state.body_state
        body_before_dict = body_before.to_dict()
        resting = (bool(getattr(actor.state, "is_resting", False))
                   or body_before.energy <= COMFORT_PET_LOW_ENERGY)
        delta_fatigue = 0.0
        if resting:
            delta_fatigue = -COMFORT_PET_FATIGUE_RELIEF
            actor.state.body_state = BodyState(
                energy=body_before.energy,
                hunger=body_before.hunger,
                fatigue=max(0.0, min(1.0, body_before.fatigue + delta_fatigue)),
                curiosity=body_before.curiosity)
        caretaker = observation.caretaker
        # Observable caretaker-hand geometry only: the hand has no categorical
        # shape/color slot in perception, so those one-hots stay zero.
        perceptual_features = [0.0] * 8 + [
            max(-1.0, min(1.0, float(caretaker.rel_x) / 15.0)),
            max(-1.0, min(1.0, float(caretaker.rel_y) / 15.0)),
            max(0.0, min(1.0, float(caretaker.distance) / 15.0)),
        ]
        content = EngramContent(
            perceptual_features=perceptual_features,
            body_state_before=body_before_dict,
            # The organism executed no motor action during the touch; WAIT is
            # the honest no-op verb, never a fake 'pet' or 'enjoy' action.
            action_verb="wait",
            outcome_delta={
                "delta_energy": 0.0,
                "delta_hunger": 0.0,
                "delta_fatigue": delta_fatigue,
                "reward": 0.0,
                "nutrition_gained": 0.0,
                "status": "caretaker_touch",
            },
            target_id=None,
            social_context="caretaker_touch",
        )
        metadata = EngramMetadata(
            timestamp=self.habitat.tick,
            salience=COMFORT_ENGRAM_SALIENCE,
            strength=1.0,
            salience_reasons=["caretaker_touch"],
            source="caretaker_comfort",
        )
        bank = actor.cognition.memory_bank
        engram = Engram.create(
            key=build_retrieval_key(observation),
            content=content,
            metadata=metadata,
            engram_id=bank.allocate_id(),
        )
        bank.insert(engram)
        return engram.id

    def _record_history(self) -> None:
        """Passive observer call: never returns a value into the simulation path."""
        audits = self.runtime.last_step_audits
        if not audits:
            return
        self.history.observe(audits, family_events=self.runtime.family.events,
                             epoch=self.window_epoch)

    def dump_history(self, path: str | Path,
                     meta: Optional[Dict[str, Any]] = None) -> Path:
        """Write the history to a sidecar file (never part of the game save).

        `meta` is written under a ``world`` key so a file on disk can be tied to the
        world and timeline that produced it (seed, habitat profile, checkpoint,
        epoch). It is metadata only; nothing here is read back into the runtime.
        """
        if self.history is None:
            raise ValueError("history recording is off for this session")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # The effects of the last boundary are only visible after it (audits carry the
        # pre-action world), so seal them before writing: a dump should not omit the
        # final meal or spawn of a session. Sealing compares the recorder's snapshot
        # with the live entities, so it is only valid while the live world IS the
        # window's world; after a reset the two are different worlds and sealing would
        # invent movements between them.
        window_open = self.history.epoch == self.window_epoch
        if window_open:
            self.history.seal({entity_id: entity.to_dict()
                               for entity_id, entity in self.habitat.entities.items()},
                              {"care_events": getattr(self.habitat, "care_events", [])})
        payload = self.history.to_dict()
        data_epoch = int(self.history.epoch if self.history.epoch is not None
                         else self.window_epoch)
        identity = next((entry for entry in reversed(self.window_identity)
                         if entry["epoch"] == data_epoch),
                        self.window_identity[-1] if self.window_identity else
                        {"seed": int(self.seed), "profile": str(self.habitat.profile)})
        payload["world"] = {
            # The window the data belongs to, not the session's live state: after a
            # reset the sidecar holds the previous world's events, and labelling it
            # with the new world's seed or epoch would misattribute the file.
            "seed": int(identity["seed"]),
            "habitat_profile": str(identity["profile"]),
            "timeline_epoch": data_epoch,
            "window_epoch": int(self.window_epoch),
            "window_open": bool(window_open),
            "session_seed": int(getattr(self, "seed", 0) or 0),
            "session_timeline_epoch": int(self.timeline_epoch),
            **(meta or {}),
        }
        target.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                          encoding="utf-8")
        return target

    def history_snapshot(self) -> Optional[Dict[str, Any]]:
        """Renderer-facing history contract, or None when recording is off."""
        return None if self.history is None else self.history.snapshot()

    def _log_step(self) -> None:
        """Append one read-only telemetry line per actor for this boundary.

        `_advance` is called on every physics frame, but cognition boundaries are
        much rarer: the live server advances 0.05 s at a time while a decision
        needs 0.4 s, so `last_step_audits` is still `None` on the early frames and
        holds the previous boundary's audits on the frames in between. Logging
        unconditionally would crash on the first frame and would duplicate stale
        rows. Emit exactly once, for the boundary whose tick has advanced.
        """
        audits = self.runtime.last_step_audits
        if not audits:
            return
        first = next(iter(audits.values()))
        tick = first.get("tick")
        epoch = first.get("timeline_epoch", self.timeline_epoch)
        # Tick numbers restart after `reset_world` and after `load_world`, so a tick
        # alone is not an identity: deduplicating on it would silently suppress the
        # first decisions of the new timeline. The key is (timeline epoch, tick).
        if (epoch is not None and epoch == self._logged_epoch
                and tick is not None and tick == self._logged_tick):
            return
        self._logged_tick = tick
        self._logged_epoch = epoch
        rows = []
        for actor_id, audit in audits.items():
            executed = audit.get("executed_action") or {}
            outcome = audit.get("outcome") or {}
            body = audit.get("body_state") or {}
            after = (outcome.get("body_state_after") or {})
            gates = audit.get("body_gates") or {}
            proposal = audit.get("proposed_action") or {}
            rows.append({
                "actor": actor_id,
                "tick": audit.get("tick"),
                "proposed_verb": proposal.get("verb"),
                "proposed_target": proposal.get("target_id"),
                "executed_verb": executed.get("verb"),
                "executed_target": executed.get("target_id"),
                "status": executed.get("status"),
                "source": executed.get("source"),
                "nutrition_gained": outcome.get("nutrition_gained"),
                "reward": outcome.get("reward"),
                "energy_before": body.get("energy"),
                "energy_after": after.get("energy"),
                "hunger_before": body.get("hunger"),
                "fatigue_before": body.get("fatigue"),
                "exhausted": bool((gates.get("exhaustion") or {}).get("active")),
                "resting": bool((gates.get("fatigue_rest") or {}).get("active")),
            })
        line = json.dumps({
            "sim_time": round(float(self.simulation_time), 6),
            "timeline_epoch": self.timeline_epoch,
            "world_tick": self.habitat.tick,
            "player_seq": self.last_applied_player_seq,
            "actors": rows,
        }, sort_keys=True)
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    # --- Frontend state -----------------------------------------------------

    def get_world_state(self) -> WorldState:
        """Population WorldState (protocol 1.5) with ordered actor envelopes.

        The top-level mochling/debug_telemetry/recent_engrams/learning_plane
        remain the PRIMARY actor's compatibility views. Envelope order is the
        runtime actor order (mochi-1 first) and is never a frontend selection.
        """
        habitat = self.habitat
        sync_flag = self._pending_presentation_sync
        self._pending_presentation_sync = False

        envelopes: List[MochlingEnvelope] = []
        for actor in self.runtime.actors:
            envelopes.append(MochlingEnvelope(
                id=actor.id,
                name=actor.name,
                state=build_mochling_state_view(
                    habitat, actor.state, actor.cognition,
                    timeline_epoch=self.timeline_epoch, presentation_sync=sync_flag),
                debug_telemetry=build_debug_telemetry_view(actor.cognition),
                recent_engrams=build_recent_engrams(actor.cognition.memory_bank),
                learning_plane=build_learning_plane_view(actor.cognition),
                lineage=self.runtime.lineage_view(actor),
                explanation=copy.deepcopy(actor.cognition.last_explanation),
                control_lab=build_control_lab_view(
                    actor.state, actor.cognition, actor.cognition.brain),
            ))
        primary = envelopes[0]

        checkpoint_ident = None
        raw_ident = getattr(self.primary_actor.cognition.brain, "checkpoint_identity", None)
        if isinstance(raw_ident, dict):
            checkpoint_ident = {
                k: str(raw_ident[k])
                for k in ("checkpoint_id", "sha256")
                if k in raw_ident and isinstance(raw_ident[k], (str, int, float))
            }

        return WorldState(
            tick=habitat.tick,
            sim_time=round(self.simulation_time, 2),
            is_paused=self.is_paused,
            speed_multiplier=self.speed_multiplier,
            bounds={"width": habitat.width, "height": habitat.height},
            nest={"x": habitat.nest_pos.x, "y": habitat.nest_pos.y, "radius": habitat.nest_radius},
            entities=build_entity_views(habitat),
            mochling=primary.state,
            player=build_caretaker_view(habitat, self.primary_actor.cognition.last_caretaker_utterance),
            last_applied_player_seq=habitat.last_applied_player_seq,
            type="world_state",
            debug_telemetry=primary.debug_telemetry,
            recent_engrams=primary.recent_engrams,
            protocol_version=POPULATION_PROTOCOL_VERSION,
            habitat_profile=habitat.profile,
            topology=habitat.topology.to_dict() if getattr(habitat, "topology", None) else None,
            checkpoint_identity=checkpoint_ident,
            timeline_epoch=self.timeline_epoch,
            world_id=self.world_id,
            presentation_sync=sync_flag,
            day_cycle=build_day_cycle_view(habitat, self.primary_actor.cognition),
            learning_plane=primary.learning_plane,
            mochlings=envelopes,
            family=self.runtime.family_view(),
            care=self._build_care_view(habitat),
            ecology={"regrowing": [{
                "cue": f"{getattr(item['color'], 'value', item['color'])} {getattr(item['shape'], 'value', item['shape'])}",
                "seconds_remaining": round(max(0.0, item["time_left"]), 2),
                "position": copy.deepcopy(item.get("position")),
            } for item in habitat.replenishment_queue]},
            garden=(habitat.garden.summary()
                    if getattr(habitat, "garden", None) is not None else None),
            explanation=copy.deepcopy(primary.explanation),
            # Top-level compatibility view reuses the primary envelope's
            # already-built Control Lab view instead of rebuilding it.
            control_lab=copy.deepcopy(primary.control_lab),
            experiment_snapshot=(copy.deepcopy(self._experiment_snapshot["summary"])
                                 if self._experiment_snapshot is not None else None),
            # WS-B Causal Construction Sandbox: player-visible authoritative
            # device state (stock, cooldown, active signals, wiring). World
            # state only -- never a neural input.
            devices=self.devices.view(self.habitat.sim_clock,
                                      recent_events=list(self.device_events)),
            weather=habitat.weather_view(),
            bramblebounce=habitat.bramblebounce.snapshot(),
            daughter=self.daughter.snapshot(),
        )

    def _build_care_view(self, habitat: TerrariumHabitat) -> Dict[str, Any]:
        family = self.runtime.family_view()
        pairs = family.get("pairs") or []
        pair_reasons = list(pairs[0].get("reasons") or []) if pairs else []
        guiding_ids = set(family.get("guiding_actor_ids") or [])
        diag_ctx = {
            a.id: {
                "cognition": a.cognition,
                "is_guiding": a.id in guiding_ids,
                "family_reasons": [
                    r for r in pair_reasons
                    if r.startswith(f"{a.id} ") or r.startswith("pair ")
                ],
            }
            for a in self.actors
        }
        view = care_view(
            habitat,
            [(a.id, a.state) for a in self.actors],
            care_profile=self.runtime.family.care_profile,
            diagnostics_context=diag_ctx,
            traits_by_actor={
                a.id: derive_trait_labels(a.life.genome if a.life is not None else None)
                for a in self.actors
            },
        )
        # Additive WS-5 Field Notes projection: the full six-milestone list with
        # honest achieved flags, in the fixed authored order.
        view["milestones"] = copy.deepcopy(self._milestones)
        return view

    # --- Actor-targeted dialogue -------------------------------------------

    def handle_say(self, text: str, actor: Optional[CreatureActor] = None) -> str:
        """Caretaker dialogue with one explicit actor's brain, context and body.

        Speech consumes the same peer-inclusive observation helper as
        decisions, audits and novelty, so utterances and actions can never
        disagree about peers.
        """
        actor = actor if actor is not None else self.runtime.actors[0]
        return handle_caretaker_say(
            actor.cognition.brain, self.habitat, actor.cognition, actor.state, text,
            observation=self.runtime.observation_for(actor))

    # --- Reset ---------------------------------------------------------------

    def reset_world(self, seed: Optional[int] = None) -> None:
        """Reset shared world and every actor to fresh founder state in place.

        Actor i re-seeds its cognition with its founder seed (seed + i*1009
        for non-primary actors), matching `create_founders` exactly; the
        ambient Torch stream is then seeded once, as in the legacy session.
        """
        # A reset keeps an existing collection and the lineage it depends on.
        # Active descendants join that collection before the founder-only reset.
        if self.runtime.archive:
            from mochi.terrarium.collection import prepare_archive, prepare_restore
            staged = copy.copy(self.runtime)
            staged.family = copy.copy(self.runtime.family)
            staged.family.pending = None
            for actor in tuple(staged.actors):
                if actor.id not in staged.family.founder_ids:
                    staged = prepare_archive(staged, actor.id)
            for founder_id in staged.family.founder_ids:
                if founder_id in staged.archive:
                    staged = prepare_restore(staged, founder_id, resetting=True)
            self.runtime.actors, self.runtime.archive = staged.actors, staged.archive
        next_actor_number = self.runtime.family.next_actor_number
        new_seed = seed if seed is not None else self.seed
        self.seed = new_seed
        self.habitat.reset(seed=new_seed)
        for index, actor in enumerate(self.runtime.actors):
            actor.cognition.reset(seed=new_seed if index == 0 else new_seed + index * 1009)
            if index:
                self._reset_secondary_state(actor, index)
        self.runtime.family.scenario_seed = new_seed
        self.runtime.reset_family()
        self.runtime._sync_memory_lab_channels()
        if self.runtime.archive:
            self.runtime.family.birth_counter = sum(entry['life']['generation'] > 0 for entry in self.runtime.archive.values())
            self.runtime.family.next_actor_number = next_actor_number
        prepare_founder_scenario(self.habitat, self.runtime.actors,
                                 family_demo=self.runtime.family.family_demo,
                                 picnic_layout=self.habitat.picnic_layout)
        torch.manual_seed(new_seed)
        self.simulation_time = 0.0
        self.last_applied_player_seq = 0
        self._last_say_ack = None
        # A reset starts a fresh world: the previous world's Field Notes and
        # comfort-pet rate-limit bookkeeping do not belong to the new one.
        self._milestones = _fresh_milestones()
        self._taste_types_by_actor = {}
        self._comfort_last_pet = {}
        # A fresh world carries none of the previous world's constructions:
        # the device graph and its audit log reset cleanly.
        self.devices = DeviceGraph()
        self.device_events.clear()
        # Drop the previous world's Bramblebounce arch on reset.
        self.habitat.bramblebounce.place(None)
        # A reset invalidates any snapshot from the previous world.
        self._experiment_snapshot = None
        self.timeline_epoch += 1
        self.world_id = new_world_id()
        self.runtime.timeline_epoch = self.timeline_epoch
        self.window_epoch += 1
        self.window_identity.append({"epoch": self.window_epoch, "seed": int(self.seed),
                                     "profile": str(self.habitat.profile)})
        # A new world starts a new window. The old world's care and family history is
        # not this window's history, so adopt it as seen rather than replaying it.
        if self.history is not None:
            self.history.adopt({"care_events": self.habitat.care_events,
                                "caretaker": {"last_applied_player_seq":
                                              self.habitat.last_applied_player_seq}},
                               self.runtime.family.events, epoch=self.window_epoch)
        self._pending_presentation_sync = True

    def _reset_secondary_state(self, actor: CreatureActor, index: int) -> None:
        """Restore a non-primary actor's embodied state to founder defaults."""
        state = actor.state
        state.position = Vec2D(self.habitat.creature_pos.x + index * 2,
                              self.habitat.creature_pos.y)
        if self.habitat.topology is not None:
            state.position = self.habitat.topology.settle_position(state.position)
        state.heading = 0.0
        state.body_state = DEFAULT_BODY_STATE
        state.working_state = WorkingInteractionState()
        state.motor_mode = "stopped"
        state.motor_target_id = None
        state.motor_velocity = Vec2D(0.0, 0.0)
        state.current_waypoints = []
        state.current_waypoint_idx = 0
        state.seen_entity_ids = set()
        state.inspected_entity_ids = set()
        state.sleep_ticks = 0
        state.sleep_episode_count = 0
        state.is_sleeping = False
        state.sleep_consolidation_due = False
        state.is_resting = False
        state.rest_ticks = 0
        state.is_exhausted = False
        state.exhausted_ticks = 0

    # --- Load bookkeeping ------------------------------------------------------

    def _apply_load_meta(self, meta: Dict[str, Any]) -> None:
        """Apply canonical load metadata to shared session and primary cognition."""
        self._last_say_ack = None
        primary = self.primary_actor
        cognition = primary.cognition
        legacy = meta.get("population_format") == "legacy"
        if legacy:
            # A legacy save has no primary population cognition metadata:
            # restore the timing remainder and start a fresh presentation
            # timeline, exactly like the single-creature session load.
            if "time_since_last_cognition" in meta:
                cognition.time_since_last_cognition = float(meta["time_since_last_cognition"])
            cognition.decision_history = []
            cognition.last_engram_write = None
            cognition.consolidation_events = []
            cognition.latest_written_engram_id = None
            cognition.last_sleep_consolidation_audit = None
        if meta.get("appearance") is not None:
            cognition.appearance = meta["appearance"]
        if "simulation_time" in meta:
            self.simulation_time = float(meta["simulation_time"])
        if "last_applied_player_seq" in meta:
            self.last_applied_player_seq = int(meta["last_applied_player_seq"])
        if "last_caretaker_utterance" in meta:
            cognition.last_caretaker_utterance = meta["last_caretaker_utterance"]
        if "last_mochi_utterance" in meta:
            cognition.last_mochi_utterance = meta["last_mochi_utterance"]
        if "last_mochi_utterance_seq" in meta:
            cognition.last_mochi_utterance_seq = int(meta["last_mochi_utterance_seq"])
        if "action_event_seq" in meta:
            cognition.action_event_seq = int(meta["action_event_seq"])
        if "sleep_consolidation_count" in meta:
            cognition.sleep_consolidation_count = int(meta["sleep_consolidation_count"])
        if "seed" in meta and meta["seed"] is not None:
            self.seed = int(meta["seed"])
        if "is_paused" in meta and meta["is_paused"] is not None:
            self.is_paused = bool(meta["is_paused"])
        if "speed_multiplier" in meta and meta["speed_multiplier"] is not None:
            self.speed_multiplier = float(meta["speed_multiplier"])
        # WS-B causal construction sandbox: the additive save key. A save
        # that carries it restores the device graph exactly (devices, links,
        # stock, cooldown and counters); an older save without it restores an
        # empty graph, the honest legacy default.
        saved_devices = meta.get("devices")
        self.devices = (DeviceGraph.from_dict(saved_devices)
                        if saved_devices else DeviceGraph())
        self.device_events.clear()
        # Structural world replacement: advance the timeline epoch and flag
        # the presentation sync like the single-creature session.
        self.timeline_epoch += 1
        self.world_id = new_world_id()
        self.runtime.timeline_epoch = self.timeline_epoch
        self.window_epoch += 1
        self.window_identity.append({"epoch": self.window_epoch, "seed": int(self.seed),
                                     "profile": str(self.habitat.profile)})
        # The loaded world carries the previous timeline's care and family history.
        # Adopting it as seen keeps those events out of the new window instead of
        # replaying them at the first tick of the loaded world.
        if self.history is not None:
            self.history.adopt({"care_events": self.habitat.care_events,
                                "caretaker": {"last_applied_player_seq":
                                              self.habitat.last_applied_player_seq}},
                               self.runtime.family.events, epoch=self.window_epoch)
        self._pending_presentation_sync = True

    # --- Command dispatch ------------------------------------------------------

    def dispatch_command(self, cmd_input: PlayerCommand | Dict[str, Any] | str) -> Optional[Dict[str, Any]]:
        """Dispatch a player command with per-actor targeting where supported.

        Sequence/staleness and ownership rules match the single-creature
        session exactly. say/touch accept an optional `mochling_id` (default
        primary); an explicit unknown or wrong-type target is rejected BEFORE
        any sequence bookkeeping, so rejection never mutates session state.
        """
        if isinstance(cmd_input, (dict, str)):
            cmd = parse_player_command(cmd_input)
        else:
            cmd = cmd_input

        seq = getattr(cmd, "player_seq", 0)
        # Resolve actor targets before sequence bookkeeping: rejection of an
        # unknown/wrong-type target must not consume sequence numbers.
        target: Optional[CreatureActor] = None
        if isinstance(cmd, (SayCommand, TouchMochlingCommand, HandFeedCommand, RenameMochlingCommand)):
            if cmd.mochling_id is not None and not isinstance(cmd.mochling_id, str):
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": "mochling_id must be a string when provided",
                        "last_applied_player_seq": self.last_applied_player_seq}
            target = self._resolve_actor(cmd.mochling_id)
            if target is None:
                known = [a.id for a in self.runtime.actors]
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": f"Unknown mochling_id {cmd.mochling_id!r}; known actors: {known}",
                        "last_applied_player_seq": self.last_applied_player_seq}
        # Control Lab commands: exact actor resolution BEFORE sequence
        # bookkeeping; an unknown target is rejected without consuming seq.
        if isinstance(cmd, (SetBodyStateCommand, RestoreBodyBaselineCommand,
                            SetSteeringCommand, PreviewControlLabCommand)):
            if cmd.mochling_id is not None and not isinstance(cmd.mochling_id, str):
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": "mochling_id must be a string when provided",
                        "last_applied_player_seq": self.last_applied_player_seq}
            lab_target = self._resolve_actor(cmd.mochling_id)
            if lab_target is None:
                known = [a.id for a in self.runtime.actors]
                return {"type": "player_ack", "status": "error", "command": cmd.command,
                        "message": f"Unknown mochling_id {cmd.mochling_id!r}; known actors: {known}",
                        "last_applied_player_seq": self.last_applied_player_seq}
            return self._dispatch_control_lab_actor_command(cmd, lab_target)
        if isinstance(cmd, (CaptureExperimentSnapshotCommand, RestoreExperimentSnapshotCommand)):
            return self._dispatch_control_lab_world_command(cmd)
        cached_say = getattr(self, "_last_say_ack", None)
        if (isinstance(cmd, SayCommand) and seq > 0 and cached_say is not None
                and seq == cached_say["player_seq"]
                and seq <= self.last_applied_player_seq):
            if (cmd.text == cached_say["text"]
                    and target.id == cached_say.get("mochling_id")):
                return dict(cached_say)
            return {"type": "player_ack", "status": "stale", "command": "say",
                    "last_applied_player_seq": self.last_applied_player_seq}
        is_stale = (seq > 0 and
                    (seq < self.last_applied_player_seq or
                     (isinstance(cmd, (SayCommand, PairMochlingsCommand, HandFeedCommand, RenameMochlingCommand, ArchiveMochlingCommand)) and seq == self.last_applied_player_seq)))
        if is_stale:
            return {"type": "player_ack", "status": "stale", "command": cmd.command,
                    "last_applied_player_seq": self.last_applied_player_seq}
        if (isinstance(cmd, TouchMochlingCommand) and cmd.is_touching
                and target.state.position.distance_to(self.habitat.caretaker_pos) > 1.5):
            return {"type": "player_ack", "status": "error", "command": cmd.command,
                    "message": "Mochling is outside hand contact range",
                    "last_applied_player_seq": self.last_applied_player_seq}
        if isinstance(cmd, ArchiveMochlingCommand):
            from mochi.terrarium.collection import prepare_archive, prepare_restore, save_collection
            try:
                staged = (prepare_archive(self.runtime, cmd.mochling_id)
                          if cmd.command == 'archive_mochling' else prepare_restore(self.runtime, cmd.mochling_id))
                path = save_collection(self, staged, seq)
            except (ValueError, OSError) as err:
                return {'type': 'player_ack', 'status': 'error', 'command': cmd.command,
                        'message': str(err), 'last_applied_player_seq': self.last_applied_player_seq}
            self.runtime.actors, self.runtime.archive = staged.actors, staged.archive
            # The population changed: a snapshot of the previous population must
            # not be restorable into this one.
            self._experiment_snapshot = None
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            # Archiving or restoring an actor is a timeline event like reset and load:
            # the population changes, so the audit epoch must advance in step with the
            # session's own epoch. Without this line the runtime kept publishing the old
            # epoch while the IPC state and the JSONL envelope carried the new one, so a
            # dedupe key built from (epoch, tick) disagreed with itself.
            self.timeline_epoch += 1
            self.world_id = new_world_id()
            self.runtime.timeline_epoch = self.timeline_epoch
            self._pending_presentation_sync = True
            return {'type': 'player_ack', 'status': 'ok', 'command': cmd.command,
                    'world_id': self.world_id, 'timeline_epoch': self.timeline_epoch,
                    'mochling_id': cmd.mochling_id, 'saved_path': path,
                    'last_applied_player_seq': self.last_applied_player_seq}
        if isinstance(cmd, RenameMochlingCommand):
            object.__setattr__(target, 'name', cmd.name)
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {'type': 'player_ack', 'status': 'ok', 'command': cmd.command,
                    'mochling_id': target.id, 'name': cmd.name,
                    'last_applied_player_seq': self.last_applied_player_seq}
        if isinstance(cmd, HandFeedCommand):
            result = hand_feed(self.habitat, target.state, target.id, cmd.entity_id, seq,
                               regrow_at_origin=len(self.actors) > 1 and self.habitat.profile == 'layered_habitat',
                               care_profile=self.runtime.family.care_profile)
            if result['status'] == 'ok':
                self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
                self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
                self._pin_care_explanation(target, result['event'])
            return {'type': 'player_ack', **result, 'command': cmd.command,
                    'last_applied_player_seq': self.last_applied_player_seq}
        if isinstance(cmd, SetMemoryEnabledCommand):
            # Live H2 ablation. No actor ID means every actor (a global
            # ablation); an explicit ID targets one actor. An unknown ID is
            # rejected before any sequence bookkeeping.
            if cmd.mochling_id is not None:
                target = self._resolve_actor(cmd.mochling_id)
                if target is None:
                    known = [a.id for a in self.runtime.actors]
                    return {"type": "player_ack", "status": "error", "command": cmd.command,
                            "message": f"Unknown mochling_id {cmd.mochling_id!r}; known actors: {known}",
                            "last_applied_player_seq": self.last_applied_player_seq}
                actors = [target]
            else:
                actors = list(self.runtime.actors)
            for actor in actors:
                actor.cognition.brain.memory_enabled = cmd.enabled
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {"type": "player_ack", "status": "ok", "command": cmd.command,
                    "mochling_id": cmd.mochling_id,
                    "memory_enabled": cmd.enabled,
                    "applied_to": [actor.id for actor in actors],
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
        if isinstance(cmd, PairMochlingsCommand):
            result = self.runtime.request_pair(cmd.parent_a, cmd.parent_b)
            if result["status"] == "ok":
                self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
                self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {"type": "player_ack", **result, "command": cmd.command,
                    "last_applied_player_seq": self.last_applied_player_seq}
        if isinstance(cmd, GuideToNestCommand):
            result = self.runtime.request_guide_to_nest(cmd.mochling_id)
            if result["status"] == "ok":
                self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
                self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
            return {"type": "player_ack", **result, "command": cmd.command,
                    "last_applied_player_seq": self.last_applied_player_seq}
        # Loading must complete identity/schema preflight before live mutation.
        if not isinstance(cmd, LoadWorldCommand):
            self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
            self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)

        # WS-B Causal Construction Sandbox: world-side device edits. These
        # are typed, validated commands against the deterministic DeviceGraph;
        # every rejection is an explicit error ack, never a silent no-op.
        if isinstance(cmd, (PlaceDeviceCommand, MoveDeviceCommand, RemoveDeviceCommand,
                            ConnectDevicesCommand, DisconnectDevicesCommand,
                            TestDeviceCommand, LoadDevicePresetCommand, ClearDevicesCommand)):
            return self._dispatch_device_command(cmd)

        if isinstance(cmd, PlaceBrambleCommand):
            if cmd.x is not None and not (0.0 <= cmd.x <= float(self.habitat.width)):
                return {"type": "player_ack", "status": "error",
                        "command": cmd.command,
                        "message": f"place_bramble x {cmd.x!r} is outside the world horizontal bounds 0..{self.habitat.width}",
                        "last_applied_player_seq": self.last_applied_player_seq}
            try:
                self.habitat.bramblebounce.place(cmd.x)
            except ValueError as err:
                return {"type": "player_ack", "status": "error",
                        "command": cmd.command,
                        "message": str(err),
                        "last_applied_player_seq": self.last_applied_player_seq}
            return {"type": "player_ack", "status": "ok",
                    "command": "place_bramble", "x": cmd.x,
                    "last_applied_player_seq": self.last_applied_player_seq}

        if isinstance(cmd, DaughterReciteCommand):
            res = self.daughter.recite(prompt=cmd.prompt)
            recited_ok = bool(res.get("poem")) or bool(res.get("installed")) or bool(res.get("granddaughter_installed"))
            return {
                "type": "player_ack",
                "status": "ok" if recited_ok else "error",
                "command": "daughter_recite",
                "daughter": res,
                "message": "" if recited_ok else "No poetry sampler weights are installed yet.",
                "last_applied_player_seq": self.last_applied_player_seq,
            }

        if isinstance(cmd, DaughterInstallCommand):
            res = self.daughter.install_from_openai()
            return {
                "type": "player_ack",
                "status": "ok" if res.get("ok") else "error",
                "command": "daughter_install",
                "daughter": self.daughter.snapshot(),
                "message": "Daughter (花兒) has arrived at the Moon Pavilion." if res.get("ok") else str(res.get("error", "Download failed")),
                "last_applied_player_seq": self.last_applied_player_seq,
            }

        if isinstance(cmd, BeginGrabCommand):
            ok = self.habitat.begin_grab(cmd.entity_id, seq=seq, x=cmd.x, y=cmd.y)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "begin_grab",
                    "entity_id": cmd.entity_id}

        elif isinstance(cmd, MoveGrabbedCommand):
            ok = self.habitat.move_grabbed(cmd.entity_id, cmd.x, cmd.y, seq=seq)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "move_grabbed",
                    "entity_id": cmd.entity_id}

        elif isinstance(cmd, EndGrabCommand):
            is_cozy = self.runtime.family.care_profile != 'legacy'
            self.habitat.use_cozy_world_features = is_cozy
            ok = self.habitat.end_grab(cmd.entity_id, cmd.x, cmd.y, seq=seq, vx=cmd.vx)
            if ok and is_cozy:
                for actor in self.runtime.actors:
                    actor.state.seen_entity_ids.discard(cmd.entity_id)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "end_grab",
                    "entity_id": cmd.entity_id}

        elif isinstance(cmd, MoveHandCommand):
            ok = self.habitat.move_hand(cmd.x, cmd.y, seq=seq)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "move_hand"}

        elif isinstance(cmd, PointAtCommand):
            ok = self.habitat.point_at(cmd.entity_id, seq=seq)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "point_at",
                    "pointed_entity_id": cmd.entity_id}

        elif isinstance(cmd, TouchMochlingCommand):
            ok = self.habitat.touch_mochling(cmd.is_touching, seq=seq)
            # Touch targets one actor: the shared touching flag is world-level,
            # but only the target's sensory contact and soothing apply.
            if ok:
                self.habitat.touch_target_creature = target.state if cmd.is_touching else None
                if cmd.is_touching:
                    self._apply_comfort_pet(target)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "touch_mochling",
                    "is_touching": cmd.is_touching,
                    "mochling_id": target.id}

        elif isinstance(cmd, MoveObjectCommand):
            ok = self.habitat.move_entity(cmd.entity_id, cmd.x, cmd.y)
            return {"type": "player_ack",
                    "status": "ok" if ok else "entity_not_found",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "move_object"}

        elif isinstance(cmd, MovePointerCommand):
            ok = self.habitat.move_hand(cmd.x, cmd.y, seq=seq)
            return {"type": "player_ack",
                    "status": "ok" if ok else "error",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "move_pointer"}

        elif isinstance(cmd, SpawnObjectCommand):
            eid = self.habitat.spawn_entity(
                kind=cmd.kind, shape=cmd.shape, color=cmd.color, x=cmd.x, y=cmd.y)
            return {"type": "player_ack", "status": "ok",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "command": "spawn_object",
                    "entity_id": eid}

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
            # An explicit unknown actor target is rejected BEFORE stepping, so
            # a bad mochling_id never advances the world.
            if cmd.mochling_id is not None and self._resolve_actor(cmd.mochling_id) is None:
                return {"type": "player_ack", "status": "error", "command": "step",
                        "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                        "last_applied_player_seq": self.last_applied_player_seq,
                        "message": f"Unknown mochling_id: '{cmd.mochling_id}'"}
            # Single common decision interval while paused, exactly like the
            # single-creature session's manual step; the ACK attributes every
            # actor decision the step actually produced.
            seq_before = {a.id: a.cognition.action_event_seq for a in self.runtime.actors}
            state = self.step(force_step=True)
            actor_decisions: Dict[str, Dict[str, Any]] = {}
            for actor in self.runtime.actors:
                if actor.cognition.action_event_seq > seq_before.get(actor.id, 0):
                    last_row = actor.cognition.decision_history[-1] if actor.cognition.decision_history else None
                    if last_row is not None:
                        actor_decisions[actor.id] = build_step_decision_summary(
                            actor.id,
                            action_event_seq=actor.cognition.action_event_seq,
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
                target_actor_id=cmd.mochling_id or self.primary_actor.id,
            )

        elif isinstance(cmd, SetMaxCreaturesCommand):
            result = self.runtime.set_max_creatures(cmd.max_creatures)
            return {
                "type": "player_ack",
                "command": "set_max_creatures",
                "last_applied_player_seq": self.last_applied_player_seq,
                **result,
            }

        elif isinstance(cmd, SetSpeedCommand):
            self.set_speed(cmd.speed)
            return {"type": "player_ack", "status": "ok",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "speed": self.speed_multiplier}

        elif isinstance(cmd, SaveWorldCommand):
            path = cmd.filepath or f"saves/population_seed{self.seed}.json"
            saved_path = PopulationSaveManager.save_to_file(
                filepath=path,
                runtime=self.runtime,
                seed=self.seed,
                simulation_time=self.simulation_time,
                is_paused=self.is_paused,
                speed_multiplier=self.speed_multiplier,
                last_applied_player_seq=self.last_applied_player_seq,
                devices=self.devices.to_dict(),
            )
            return {"type": "player_ack", "status": "ok", "command": "save_world",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "saved_path": str(saved_path)}

        elif isinstance(cmd, ListSavesCommand):
            return {"type": "player_ack", "status": "ok", "command": "list_saves",
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "slots": _inspect_save_slots()}

        elif isinstance(cmd, LoadWorldCommand):
            path = cmd.filepath or f"saves/population_seed{self.seed}.json"
            meta = PopulationSaveManager.load_from_file(
                filepath=path, runtime=self.runtime,
                checkpoint_path=self.checkpoint_path)
            self.runtime.nest_guide_until.clear()
            self._apply_load_meta(meta)
            # A loaded world starts without the previous timeline's arch.
            self.habitat.bramblebounce.place(None)
            # A loaded world is a different timeline: any snapshot captured in
            # this world must not be restorable into it.
            self._experiment_snapshot = None
            return {"type": "player_ack", "status": "ok", "command": "load_world",
                    "world_id": self.world_id, "timeline_epoch": self.timeline_epoch,
                    "last_applied_player_seq": self.last_applied_player_seq,
                    "loaded_path": str(path), "tick": self.habitat.tick}

        elif isinstance(cmd, SayCommand):
            response = self.handle_say(cmd.text, actor=target)
            ack = {
                "type": "player_ack",
                "status": "ok",
                "last_applied_player_seq": self.last_applied_player_seq,
                "command": "say",
                "text": cmd.text,
                "mochling_id": target.id,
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

    # --- Causal Construction Sandbox commands -------------------------------

    def _dispatch_device_command(self, cmd) -> Dict[str, Any]:
        """Apply one typed device command to the world-side DeviceGraph.

        Validation happens inside the graph (unknown ids, wrong endpoint
        types, duplicates, self-links, cycles, out-of-bounds placements) and
        raises ``ValueError``; every rejection maps to an explicit error ack.
        A manual test records its events with ``source="caretaker_test"``
        so it can never be confused with autonomous creature occupancy.
        """
        habitat = self.habitat
        sim_clock = habitat.sim_clock
        try:
            detail: Dict[str, Any]
            if isinstance(cmd, PlaceDeviceCommand):
                device = self.devices.place_device(cmd.kind, cmd.x, cmd.y, habitat)
                detail = {"device": device.to_dict()}
            elif isinstance(cmd, MoveDeviceCommand):
                device = self.devices.move_device(cmd.device_id, cmd.x, cmd.y, habitat)
                detail = {"device": device.to_dict()}
            elif isinstance(cmd, RemoveDeviceCommand):
                device = self.devices.remove_device(cmd.device_id)
                detail = {"device": device.to_dict()}
            elif isinstance(cmd, ConnectDevicesCommand):
                link = self.devices.connect(cmd.source_id, cmd.target_id)
                detail = {"link": link.to_dict()}
            elif isinstance(cmd, DisconnectDevicesCommand):
                link = self.devices.disconnect(link_id=cmd.link_id,
                                               source_id=cmd.source_id,
                                               target_id=cmd.target_id)
                detail = {"link": link.to_dict()}
            elif isinstance(cmd, TestDeviceCommand):
                events = self.devices.manual_test(cmd.device_id, habitat, sim_clock)
                self.device_events.extend(events)
                detail = {"events": events,
                          "devices": [d.to_dict() for d in self.devices.devices.values()]}
            elif isinstance(cmd, LoadDevicePresetCommand):
                detail = {"preset": cmd.preset,
                           **self.devices.load_preset(cmd.preset, habitat)}
            elif isinstance(cmd, ClearDevicesCommand):
                self.devices.clear()
                self.device_events.clear()
                detail = {"cleared": True}
            else:  # pragma: no cover - guarded by the dispatch isinstance
                raise ValueError(f"Unsupported device command {cmd.command!r}")
        except ValueError as err:
            return {"type": "player_ack", "status": "error", "command": cmd.command,
                    "message": str(err),
                    "last_applied_player_seq": self.last_applied_player_seq}
        return {"type": "player_ack", "status": "ok", "command": cmd.command,
                "last_applied_player_seq": self.last_applied_player_seq, **detail}

    # --- Control Lab command handlers ----------------------------------------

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

    def _dispatch_control_lab_actor_command(self, cmd, target: CreatureActor) -> Dict[str, Any]:
        seq = getattr(cmd, "player_seq", 0)
        if self._control_lab_stale(seq):
            return self._control_lab_ack(cmd, "stale")
        cognition = target.cognition
        creature = target.state
        brain = cognition.brain
        care_profile = self.runtime.family.care_profile

        def make_observation():
            return self.runtime.observation_for(target)

        try:
            if isinstance(cmd, SetBodyStateCommand):
                intervention = apply_body_override(
                    creature, cognition, habitat_tick=self.habitat.tick,
                    care_profile=care_profile, brain=brain, make_observation=make_observation,
                    hunger=cmd.hunger, energy=cmd.energy, fatigue=cmd.fatigue,
                    curiosity=cmd.curiosity)
                detail = {"intervention": intervention, "body_state": creature.body_state.to_dict()}
            elif isinstance(cmd, RestoreBodyBaselineCommand):
                intervention = restore_body_baseline_for_actor(
                    creature, cognition, habitat_tick=self.habitat.tick,
                    care_profile=care_profile, brain=brain, make_observation=make_observation)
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
        # A completed steering preview or a snapshot/restore fork is the
        # player's first genuine causal experiment on this world.
        if isinstance(cmd, PreviewControlLabCommand):
            self._achieve_milestone("causal_scientist")
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
        log_control_lab_event(self.log_file, {
            "command": cmd.command, "mochling_id": target.id, "player_seq": seq,
            "tick": self.habitat.tick, "world_id": self.world_id,
            "timeline_epoch": self.timeline_epoch, "detail": detail,
        })
        return self._control_lab_ack(cmd, "ok", mochling_id=target.id, **detail)

    def _capture_experiment_snapshot(self) -> Dict[str, Any]:
        primary_brain = self.primary_actor.cognition.brain
        if getattr(primary_brain, "checkpoint_identity", None) is None:
            raise ValueError("cannot capture an experiment snapshot without a verified brain checkpoint identity")
        data = PopulationSaveManager.save_to_dict(
            self.runtime, seed=self.seed, simulation_time=self.simulation_time,
            is_paused=self.is_paused, speed_multiplier=self.speed_multiplier,
            last_applied_player_seq=self.last_applied_player_seq,
            devices=self.devices.to_dict(),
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
        meta = PopulationSaveManager.restore_population(
            data, self.runtime, checkpoint_path=self.checkpoint_path)
        self.runtime.nest_guide_until.clear()
        self._apply_load_meta(meta)
        # The restored timeline starts clean at baseline: no active steering.
        for actor in self.runtime.actors:
            clear_actor_steering(actor.cognition)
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
        # Capturing or restoring an experiment fork is a real causal
        # intervention on this world, exactly like a steering preview.
        self._achieve_milestone("causal_scientist")
        self.last_applied_player_seq = max(self.last_applied_player_seq, seq)
        self.habitat.last_applied_player_seq = max(self.habitat.last_applied_player_seq, seq)
        log_control_lab_event(self.log_file, {
            "command": cmd.command, "player_seq": seq, "tick": self.habitat.tick,
            "world_id": self.world_id, "timeline_epoch": self.timeline_epoch, "detail": detail,
        })
        return self._control_lab_ack(cmd, "ok", **detail)

    def _pin_care_explanation(self, actor: CreatureActor, care_event: Dict[str, Any]) -> None:
        """Assemble and pin the L1a care hand-feed receipt for one actor.

        A hand-feed runs no cognitive tick, so the actor's decision-row count
        is captured unchanged around the feed; the receipt says exactly that.
        """
        decisions = len(actor.cognition.decision_history)
        event = assemble_care_event({
            "actor_id": actor.id,
            "actor_name": actor.name,
            "timeline_epoch": self.timeline_epoch,
            "tick": self.habitat.tick,
            "sim_time": self.habitat.sim_clock,
            "care_event": care_event,
            "decisions_before": decisions,
            "decisions_after": decisions,
            "checkpoint_id": _checkpoint_label(actor.cognition.brain),
            "care_profile": self.runtime.family.care_profile,
            "environment_profile": self.habitat.profile,
        })
        if event is not None:
            actor.cognition.last_explanation = event


def _inspect_save_slots(saves_dir: str | Path = "saves", num_slots: int = 5) -> list[dict[str, Any]]:
    """Read lightweight metadata for savegame slots 1..num_slots without mutating state."""
    base = Path(saves_dir)
    slots: list[dict[str, Any]] = []
    for i in range(1, num_slots + 1):
        rel = f"saves/slot_{i}.json"
        fp = base / f"slot_{i}.json"
        if not fp.is_file():
            slots.append({"slot": i, "filepath": rel, "exists": False})
            continue
        names: list[str] = []
        count = 0
        sim_time = 0.0
        seed = None
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            sim_time = float(data.get("simulation_time", data.get("sim_time", 0.0)) or 0.0)
            seed = data.get("seed")
            pop = data.get("population")
            if isinstance(pop, dict):
                prim = pop.get("primary")
                if isinstance(prim, dict):
                    pnm = str(prim.get("name") or prim.get("id") or "").strip()
                    if pnm:
                        names.append(pnm)
                    count += 1
                others = pop.get("actors")
                if isinstance(others, list):
                    count += len(others)
                    for a in others:
                        if isinstance(a, dict):
                            nm = str(a.get("name") or a.get("id") or "").strip()
                            if nm:
                                names.append(nm)
            elif "mochling_name" in data or "habitat" in data or "creature" in data:
                count = 1
                nm = str(data.get("mochling_name") or "Mochling").strip()
                if nm:
                    names.append(nm)
        except Exception:
            pass
        slots.append({
            "slot": i,
            "filepath": rel,
            "exists": True,
            "names": names,
            "count": count,
            "sim_time": round(sim_time, 1),
            "seed": seed,
        })
    return slots

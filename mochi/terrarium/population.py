"""Headless shared-world cognition with smooth physics/cognition scheduling.

The population exclusively drives its habitat. All proposals use pre-action
observations; commit priority rotates by world tick. Controllers never mutate
body state, and shared time/ecology advance once, regardless of actor count.

`advance_physics(dt)` integrates shared physics for every actor in fixed
microsteps and runs one common cognitive decision exactly when the shared
cadence boundary is reached, so partial-frame continuation is deterministic.
The `PopulationSession` adapter (population_session.py) exposes this runtime
to the normal TCP server; population saves live in population_persistence.py.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import random
import time
from typing import Any

import torch

from mochi.actions.validator import within_contact
from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.experience import process_experience
from mochi.perception.observation import Observation
from mochi.perception.working_state import update_working_state
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.control_lab import (
    build_execution_diff,
    compute_counterfactual_preview,
    maybe_consume_one_shot,
)
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.day_cycle import (
    CARE_EXPENSE_SCALES,
    CARE_PROFILE_COZY_V2,
    CARE_PROFILE_COZY_V3,
    CARE_PROFILE_LEGACY,
    CARE_PROFILES,
    DAY_LENGTH_SECONDS,
    EXHAUSTION_ENTER_ENERGY,
    EXHAUSTION_RESCUE_ENERGY,
    EXHAUSTION_MINIMUM_TICKS,
    REST_ENTER_FATIGUE,
    REST_EXIT_FATIGUE,
    REST_MINIMUM_TICKS,
    care_pacing,
    profile_has_energy_exhaustion,
    profile_has_fatigue_rest,
)
from mochi.terrarium.explanation import assemble_for_tick
from mochi.terrarium.genetics import (
    ADULT_BODY_SCALE,
    ALL_LOCI,
    FOUNDER_ADULT_AGE_SECONDS,
    JUVENILE_BODY_SCALE,
    Genome,
    LifeRecord,
    apply_expression,
    inherited_pattern_seed,
    neutral_life,
)
from mochi.terrarium.names import generated_name
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import decode_perceptual_features
from mochi.terrarium.session import build_tick_evidence


@dataclass(frozen=True)
class CreatureActor:
    id: str
    name: str
    state: CreatureState
    cognition: CognitionState
    life: LifeRecord | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip() or self.id.strip() != self.id:
            raise ValueError('Actor IDs must be nonempty strings without surrounding spaces')
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('Actor names must be nonempty strings')
        if self.life is None:
            # Safe neutral default derived from the ACTUAL appearance; keeps all
            # existing positional constructors working unchanged.
            object.__setattr__(self, 'life', neutral_life(self.cognition.appearance))

    @property
    def boldness(self) -> float:
        """Narrow heritable exploration/novelty preference factor (1.0 baseline).

        Exposed for subtle presentation/research reads only; it is never a
        neural input and grants no new behaviour.
        """
        return self.life.genome.expressed_factor('boldness')

    @property
    def social_affinity(self) -> float:
        """Narrow heritable peer-comfort/rest-proximity factor (1.0 baseline)."""
        return self.life.genome.expressed_factor('social_affinity')


def coarse_color_category(base_color: str) -> ColorType:
    """Map a rendered base color deterministically onto the four color categories.

    Documented coarse approximation: hex -> RGB -> HSV. Near-neutral pastels
    (saturation < 0.25, e.g. mochi cream) fall back to YELLOW, the warm-neutral
    bucket; otherwise hue bands RED [315..45), YELLOW [45..80), GREEN [80..170),
    BLUE [170..315). Unparseable colors also map to YELLOW. The mapping reads
    only the actual rendered phenotype; it never encodes desired behaviour or
    actor identity.
    """
    try:
        digits = base_color.lstrip('#')
        r, g, b = (int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except (AttributeError, ValueError, IndexError, TypeError):
        return ColorType.YELLOW
    mx, mn = max(r, g, b), min(r, g, b)
    if mx <= 1e-9 or (mx - mn) / mx < 0.25:
        return ColorType.YELLOW
    if mx == r:
        hue = 60.0 * (((g - b) / (mx - mn)) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / (mx - mn) + 2.0)
    else:
        hue = 60.0 * ((r - g) / (mx - mn) + 4.0)
    hue %= 360.0
    if 45.0 <= hue < 80.0:
        return ColorType.YELLOW
    if 80.0 <= hue < 170.0:
        return ColorType.GREEN
    if 170.0 <= hue < 315.0:
        return ColorType.BLUE
    return ColorType.RED


def peer_entity_view(actor: CreatureActor) -> Entity:
    """Derived immutable-position perception view of one actor's body.

    A peer is presented as a coarse rounded-body CIRCLE whose color category
    is mapped deterministically from the actor's actual rendered base_color.
    The audit type is CREATURE with no edible or movable affordances
    (inspectable only), so LOOK/APPROACH/RETREAT can bind peer geometry while
    EAT/PUSH clamp safely via the validator. The position is a snapshot; the
    view is never registered in world.entities or serialized.
    """
    return Entity(
        id=actor.id,
        name=actor.name,
        entity_type=EntityType.CREATURE,
        shape=ShapeType.CIRCLE,
        color=coarse_color_category(actor.cognition.appearance.base_color),
        position=Vec2D(actor.state.position.x, actor.state.position.y),
        affordances=Affordance(is_edible=False, is_movable=False, is_inspectable=True),
        radius=0.5 * actor.cognition.appearance.body_scale,
    )


# Authored world-owned family rules (transparent simulator mechanics, not a
# learned mating/social model). Default cap is 6 (configurable 2..12 via
# --max-creatures or live set_max_creatures).
FAMILY_CAP = 6
MIN_FAMILY_CAP = 2
MAX_FAMILY_CAP = 12
BIRTH_DELAY_SECONDS = 8.0
BIRTH_COOLDOWN_SECONDS = 60.0
PAIR_MIN_ENERGY = 0.65
PAIR_MAX_FATIGUE = 0.65
PAIR_MAX_HUNGER = 0.6
PAIR_MAX_SEPARATION = 2.5
FAMILY_EVENT_LIMIT = 24


@dataclass(frozen=True)
class BirthScenario:
    """An explicitly named research environment for births. Off by default.

    Nothing in this dataclass changes the controller, its body, its memory or the
    reward rule. It changes only the *world*: where a child is born and whether a
    real food entity is placed there.

    - `offset`: child spawn displacement from the nest, metres.
    - `food`: `none` (nothing), `once` (one entity that never regrows) or `patch`
      (an ordinary food entity whose consumption queues replenishment at its origin).
    - `food_offset`: the food's displacement from the child's spawn point, metres.
    - `rooted`: the authored food is not movable, so a push cannot displace it.
    """

    name: str = "default"
    offset: tuple[float, float] = (0.0, 0.0)
    food: str = "none"
    food_offset: tuple[float, float] = (0.0, 0.0)
    rooted: bool = False
    entity_prefix: str = "birth_food_"

    def __post_init__(self) -> None:
        if self.food not in ("none", "once", "patch"):
            raise ValueError(f"BirthScenario.food {self.food!r} is unknown")


@dataclass
class FamilyState:
    """Mutable family bookkeeping owned by the runtime.

    The birth RNG is a private local stream derived from the explicit scenario
    seed; the global Python/Torch RNGs are never reseeded. `pending` carries a
    stable birth identity that survives save/load unchanged.
    """
    scenario_seed: int
    founder_ids: tuple[str, ...]
    founder_genomes: dict[str, Genome]
    ancestor_name: str = 'qyxu1994/instanton-childes-heavy'
    checkpoint_path: str | None = None
    birth_rng: random.Random = field(default_factory=lambda: random.Random(0))
    pending: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    birth_counter: int = 0
    cooldown_until_sim: float = 0.0
    # Per-parent breeding cooldowns (sim-clock deadlines keyed by actor id).
    # The legacy `cooldown_until_sim` stays as a derived mirror of the latest
    # deadline so older readers and saves keep working unchanged.
    parent_cooldowns: dict[str, float] = field(default_factory=dict)
    next_actor_number: int = 3
    max_creatures: int = FAMILY_CAP
    family_demo: bool = False
    # Care pacing profile ('legacy' or 'cozy-v1'): authored world pacing rules,
    # never a gene and never a player-editable runtime command. Missing on
    # old saves, which therefore restore 'legacy'.
    care_profile: str = CARE_PROFILE_LEGACY
    # Explicitly named research birth scenario (off by default). See
    # `BirthScenario`; it changes only the world a child is born into.
    birth_scenario: BirthScenario | None = None
    # Scenario option (off by default): when a birth is delivered, place one
    # real, ordinary food entity at the child's spawn position. This is an
    # authored *environment*, not a memory and not a reward: the entity has the
    # same cue, nutrition and consumption rules as world food, the caretaker
    # does nothing, the controller chooses every verb, and only a real executed
    # `eat` can consume it. Missing on old saves, which therefore restore False.
    starter_food: bool = False

    def fresh_birth_rng(self) -> None:
        self.birth_rng = random.Random(self.scenario_seed * 1000003 + 17)


class SharedWorldRuntime:
    """Synchronous CPU-first population with real, independently owned controllers.

    All actors share one habitat, one day clock and one ecology; every brain,
    memory bank, body and RNG stream is owned by exactly one actor. Scheduling
    is synchronous: all actors share one cadence and one cognition offset
    (which may be mid-interval after a partial-frame save/load).
    """

    def __init__(self, habitat: TerrariumHabitat, actors: list[CreatureActor],
                 *, care_profile: str = CARE_PROFILE_LEGACY,
                 max_creatures: int = FAMILY_CAP,
                 research_rejection_engram_reward: float | None = None,
                 speech_adapter_path: str | Path | None = None,
                 motor_adapter_path: str | Path | None = None):
        if research_rejection_engram_reward is not None:
            # RESEARCH-ONLY (docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md). It changes
            # the outcome number stored in the engram of a genuine rejected `eat`,
            # and nothing else: the world reward stays 0.0, salience is untouched,
            # and every other action, body, gate, mask and controller path is
            # identical. Default None keeps the historical behaviour exactly.
            value = float(research_rejection_engram_reward)
            if not math.isfinite(value) or value > 0:
                raise ValueError(
                    'research_rejection_engram_reward must be a finite non-positive '
                    f'number, got {research_rejection_engram_reward!r}')
            research_rejection_engram_reward = value
        if care_profile not in CARE_PROFILES:
            raise ValueError(
                f'Unknown care profile {care_profile!r}; known profiles: {CARE_PROFILES}')
        if isinstance(max_creatures, bool) or not isinstance(max_creatures, int) \
                or not (MIN_FAMILY_CAP <= max_creatures <= MAX_FAMILY_CAP):
            raise ValueError(
                f'max_creatures must be an integer in [{MIN_FAMILY_CAP}, {MAX_FAMILY_CAP}], got {max_creatures!r}')
        if not actors or len(actors) > MAX_FAMILY_CAP:
            raise ValueError(f'The population requires one to {MAX_FAMILY_CAP} actors')
        if len({a.id for a in actors}) != len(actors) or any(not a.id for a in actors):
            raise ValueError('Actor IDs must be nonempty and unique')
        # Aliasing any of these would cross physiology, memories, or RNG streams.
        for objects in ([a.state for a in actors], [a.cognition for a in actors],
                        [a.cognition.brain for a in actors],
                        [a.cognition.memory_bank for a in actors],
                        [a.cognition.brain.context for a in actors],
                        [a.cognition.brain.action_selector for a in actors],
                        [a.cognition.brain.action_selector.rng for a in actors],
                        [a.state.physiology for a in actors],
                        [a.cognition.appearance for a in actors]):
            if len({id(obj) for obj in objects}) != len(objects):
                raise ValueError('Actors must have independent physical and cognitive state')
        for actor in actors:
            if actor.cognition.brain.memory_bank is not actor.cognition.memory_bank:
                raise ValueError('Actor brain must be attached to its own memory bank')
        intervals = {a.cognition.cognition_interval for a in actors}
        if len(intervals) != 1 or not all(math.isfinite(x) and x > 0 for x in intervals):
            raise ValueError('This synchronous slice requires a common positive cadence')
        offsets = {a.cognition.time_since_last_cognition for a in actors}
        interval = actors[0].cognition.cognition_interval
        if len(offsets) != 1 or not all(math.isfinite(x) and 0 <= x < interval for x in offsets):
            raise ValueError('Actors must share one cognition offset in [0, interval)')
        if actors[0].state is not habitat.primary_creature:
            raise ValueError('The first actor must own the legacy primary creature')
        # Actor identities double as derived peer target IDs; a collision with
        # a shared world object would make perception and motor resolution
        # ambiguous, so it fails before any step can mutate state.
        collisions = sorted(a.id for a in actors if a.id in habitat.entities)
        if collisions:
            raise ValueError(
                f'Actor IDs must not collide with shared world object IDs: {collisions}')
        self.habitat = habitat
        self.actors = tuple(actors)
        self.research_rejection_engram_reward = research_rejection_engram_reward
        self.archive: dict[str, dict[str, Any]] = {}
        self.interval = interval
        self.last_step_audits: dict[str, dict[str, Any]] | None = None

        # The founder scenario is snapshotted once at construction so
        # reset_family never has to infer founders from live actors.
        self.family = FamilyState(
            scenario_seed=int(habitat.seed if habitat.seed is not None else 0),
            founder_ids=tuple(a.id for a in actors),
            founder_genomes={a.id: copy.deepcopy(a.life.genome) for a in actors},
            ancestor_name=(getattr(actors[0].cognition.brain, 'model_name', '')
                            or 'qyxu1994/instanton-childes-heavy'),
            next_actor_number=len(actors) + 1,
            max_creatures=max_creatures,
            care_profile=care_profile,
        )
        self.speech_adapter_path = (
            str(Path(speech_adapter_path)) if speech_adapter_path is not None else None
        )
        self.motor_adapter_path = (
            str(Path(motor_adapter_path)) if motor_adapter_path is not None else None
        )
        self.nest_guide_until: dict[str, float] = {}
        self.family.fresh_birth_rng()
        self._sync_memory_lab_channels()

    def _memory_lab_active(self) -> bool:
        """Whether deduplicating memory writes, reconsolidation and pointer bias are active."""
        return self.family.care_profile != CARE_PROFILE_LEGACY

    def _sync_memory_lab_channels(self) -> None:
        """Point every actor brain's pointer-bias switch at the current lab mode.

        Called whenever the care profile or the garden can change (construction,
        save restore, world reset); the switch itself is deliberately not part
        of the saved runtime configuration fingerprint.
        """
        active = self._memory_lab_active()
        for actor in self.actors:
            brain = getattr(actor.cognition, "brain", None)
            if brain is not None:
                if hasattr(brain, "memory_target_bias_enabled"):
                    brain.memory_target_bias_enabled = active
                if hasattr(brain, "memory_reconsolidation_enabled"):
                    brain.memory_reconsolidation_enabled = active
            bank = getattr(actor.cognition, "memory_bank", None)
            if bank is not None and hasattr(bank, "merge_requires_target_match"):
                bank.merge_requires_target_match = active

    def _actor_views(self, exclude: 'CreatureActor | None' = None) -> dict[str, Entity]:
        """Snapshot derived perception views of actor bodies (optionally minus one).

        Positions are immutable snapshots taken at call time. Views are never
        registered in `world.entities`, serialized, or given edible/movable
        affordances; `exclude` enforces self-exclusion for perception and
        validation.
        """
        return {a.id: peer_entity_view(a) for a in self.actors if a is not exclude}

    def observation_for(self, actor: CreatureActor) -> Observation:
        """Peer-inclusive observation shared by decisions, audits and speech.

        One helper feeds neural decisions, experience/audit records, novelty
        and grounded caretaker dialogue, so actions and utterances can never
        disagree about peers.
        """
        return self.habitat.get_observation(
            creature=actor.state, extra_targets=self._actor_views(exclude=actor))

    def advance_physics(self, dt: float) -> float:
        """Advance shared physics by dt, stopping exactly at the next cognition boundary.

        Every actor's creature is integrated with the same fixed microsteps;
        mote motion and replenishment run once per microstep. Cognition runs
        when the common cadence boundary is reached. Returns the simulated
        duration actually consumed.
        """
        if not math.isfinite(dt) or dt < 0:
            raise ValueError('Physics duration must be finite and nonnegative')
        world = self.habitat
        consumed = 0.0
        remaining = dt
        while remaining > 1e-12:
            ts = self.actors[0].cognition.time_since_last_cognition
            if ts >= self.interval - 1e-12:
                # Near-boundary guard: a restored offset within float noise of
                # the boundary (e.g. interval-1e-14) would otherwise produce
                # zero-length steps forever. Normalize, decide, continue.
                for actor in self.actors:
                    actor.cognition.time_since_last_cognition = 0.0
                self._run_cognition()
                continue
            step_dt = min(.05, remaining, self.interval - ts)
            # One snapshot of all peer bodies per microstep, taken before any
            # body moves: every creature's motor route this microstep resolves
            # the same start-of-step peer positions; a moving peer re-resolves
            # on the next microstep.
            world.step_creatures_physics(
                step_dt, [a.state for a in self.actors], extra_targets=self._actor_views())
            for actor in self.actors:
                actor.cognition.time_since_last_cognition += step_dt
            consumed += step_dt
            remaining -= step_dt
            if self.actors[0].cognition.time_since_last_cognition >= self.interval - 1e-12:
                # The boundary can be reached exactly as the frame budget is
                # exhausted; the decision must still fire this call.
                for actor in self.actors:
                    actor.cognition.time_since_last_cognition = 0.0
                self._run_cognition()
        return consumed

    def step(self) -> dict[str, dict[str, Any]]:
        """Advance one decision interval and return seven-part actor audit records.

        From a decision boundary this is exactly the historical behavior:
        physics for one full interval, then one common cognitive decision.
        From a mid-interval offset (partial-frame continuation) it integrates
        the same interval of simulated time, firing cognition at the boundary
        it crosses, mirroring the legacy session's stepping semantics.
        """
        self.advance_physics(self.interval)
        return self.last_step_audits

    def _run_cognition(self) -> None:
        """One common cognitive decision for every actor, on pre-action snapshots.

        Physics for the interval has already been integrated by
        `advance_physics`; this method never advances the shared clock, tick
        or ecology more than once.
        """
        world = self.habitat
        # Pre-action peer snapshots: one peer-inclusive observation per actor
        # feeds decisions, validation, novelty, working/contact state, audits
        # and experience writes; self is excluded, out-of-range peers are
        # filtered by the shared view-distance limit.
        is_cozy = (self.family.care_profile != 'legacy')
        world.use_line_of_sight = is_cozy
        world.use_cozy_world_features = is_cozy
        if is_cozy:
            world.step_conch_tide_motes([a.state for a in self.actors])
        peer_targets = {a.id: self._actor_views(exclude=a) for a in self.actors}
        observations = {a.id: world.get_observation(
            creature=a.state, extra_targets=peer_targets[a.id]) for a in self.actors}
        world_before = {
            'tick': world.tick, 'sim_clock': world.sim_clock,
            'seed': world.seed, 'world_rng_state': world.rng.getstate(),
            'configuration': {k: getattr(world, k) for k in (
                'profile', 'width', 'height', 'view_distance', 'reach_distance',
                'move_speed', 'walk_speed', 'dt', 'contact_distance', 'day_length', 'nest_radius')},
            'nest_pos': asdict(world.nest_pos), 'mote_velocity': asdict(world.mote_velocity),
            'replenishment_queue': copy.deepcopy(world.replenishment_queue),
            'replenishment_counter': world.replenishment_counter,
            'care_events': copy.deepcopy(world.care_events),
            'caretaker': {'position': asdict(world.caretaker_pos),
                          'is_touching': world.is_caretaker_touching,
                          'gesture': world.caretaker_gesture,
                          'pointed_entity_id': world.pointed_entity_id,
                          'held_entity_id': world.held_entity_id,
                          'last_applied_player_seq': world.last_applied_player_seq},
            'entities': {eid: asdict(entity) for eid, entity in world.entities.items()},
            'actors': {a.id: {**asdict(a.state),
                             'physiology': dict(vars(a.state.physiology)),
                             'seen_entity_ids': sorted(a.state.seen_entity_ids),
                             'inspected_entity_ids': sorted(a.state.inspected_entity_ids)}
                       for a in self.actors},
        }
        world_before['family_pending'] = copy.deepcopy(self.family.pending)
        world_before['configuration'].update(
            care_profile=self.family.care_profile,
            expense_scale=CARE_EXPENSE_SCALES[self.family.care_profile],
            movement_expense_scale=care_pacing(self.family.care_profile)['movement_expense_scale'],
            exhaustion_recovery_energy=care_pacing(self.family.care_profile)['exhaustion_recovery_energy'],
            research_rejection_engram_reward=self.research_rejection_engram_reward)
        proposals, inputs, telemetry, memories = {}, {}, {}, {}
        # Control Lab pre-decision state per actor: pre-decision body and, only
        # while steering is ACTIVE, a non-mutating counterfactual preview from
        # this exact pre-decision state (zero extra passes when steering off).
        cl_body_before, cl_preview, cl_active = {}, {}, {}
        for actor in self.actors:
            brain, observation = actor.cognition.brain, observations[actor.id]
            clab = actor.cognition.control_lab
            cl_body_before[actor.id] = actor.state.body_state.to_dict()
            steering_cfg = getattr(brain, "steering_config", None)
            active = steering_cfg is not None and steering_cfg.is_active
            cl_active[actor.id] = active
            cl_preview[actor.id] = None
            if active:
                preview = compute_counterfactual_preview(
                    brain, observation, steering_cfg,
                    direction_id=clab.get("steering_direction_id", "satiety_action_query"))
                clab["last_preview"] = preview
                cl_preview[actor.id] = preview
            inputs[actor.id] = {
                'controller': type(brain).__name__,
                'checkpoint_identity': getattr(brain, 'checkpoint_identity', None),
                'context_tokens': list(brain.context.token_ids),
                'selector_rng_before': brain.action_selector.rng.getstate(),
            }
            if hasattr(brain, 'encoder'):
                batch = brain.encoder.encode([observation])
                inputs[actor.id]['encoded_sensory_batch'] = {
                    k: v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v
                    for k, v in vars(batch).items()}
            started = time.perf_counter()
            proposals[actor.id] = brain.decide(observation)
            actor.cognition.last_decision_latency_ms = (time.perf_counter() - started) * 1000
            if not isinstance(proposals[actor.id], Action):
                raise TypeError('Controllers must propose typed Actions')
            telemetry[actor.id] = copy.deepcopy(brain.get_last_selection_telemetry() or {})
            memories[actor.id] = copy.deepcopy(brain.get_last_memory_state() or {})
            inputs[actor.id]['memory_state'] = memories[actor.id]
            # The brain consumes `retrieve()` output in similarity-ranked order and
            # the causal transformer is order-sensitive, so the audited engrams must
            # follow that rank, not the bank's insertion order. Filtering the bank by
            # membership silently re-orders the memory tokens and makes a faithful
            # replay impossible.
            retrieved_order = [m.get('id') for m in
                               memories[actor.id].get('engrams_retrieved', [])]
            bank_by_id = {e.id: e for e in actor.cognition.memory_bank.engrams}
            inputs[actor.id]['memories_retrieved'] = copy.deepcopy([
                bank_by_id[mid].to_dict() for mid in retrieved_order if mid in bank_by_id])
            inputs[actor.id]['selection_telemetry'] = telemetry[actor.id]
        # Body gates: deterministic world physiology, not learned policies and not
        # neural inputs. Evaluated per actor on the PRE-ACTION body, after every
        # controller has proposed, so a decision that spends the last energy still
        # executes normally and the gate fires on the next boundary.
        #
        # Precedence (explicit and tested):
        #   1. family nesting ceremony (world rule, unchanged)
        #   2. energy exhaustion (cozy-v2)
        #   3. fatigue rest reflex (cozy-v1, cozy-v2)
        #   4. explicit caretaker nest-guidance (player-requested assistance)
        #   5. ordinary controller execution
        # Exhaustion is NOT sleep: entering it ends any fatigue-rest episode, and
        # the exhaustion tick never counts toward sleep or consolidation.
        for aid in [k for k, until in self.nest_guide_until.items()
                    if world.sim_clock >= until or self.family.pending is not None]:
            self.nest_guide_until.pop(aid, None)
        active_actor_ids = {a.id for a in self.actors}
        for aid in [k for k in self.nest_guide_until if k not in active_actor_ids]:
            self.nest_guide_until.pop(aid, None)
        fatigue_rest_enabled = profile_has_fatigue_rest(self.family.care_profile)
        exhaustion_enabled = profile_has_energy_exhaustion(self.family.care_profile)
        # Per-profile authored pacing (movement price, passive recovery rate, gate
        # release threshold). Older profiles resolve to the historical constants, so
        # this lookup changes nothing for cozy-v2 and legacy.
        pacing = care_pacing(self.family.care_profile)
        resting = {}
        exhausted = {}
        for actor in self.actors:
            state = actor.state
            if exhaustion_enabled:
                if state.is_exhausted:
                    rescued = state.body_state.energy >= EXHAUSTION_RESCUE_ENERGY
                    if state.body_state.energy >= pacing['exhaustion_exit_energy'] \
                            and (rescued or state.exhausted_ticks >= EXHAUSTION_MINIMUM_TICKS):
                        state.is_exhausted = False
                        state.exhausted_ticks = 0
                elif state.body_state.energy <= EXHAUSTION_ENTER_ENERGY:
                    state.is_exhausted = True
                    state.exhausted_ticks = 0
                    # Exhaustion supersedes an in-progress fatigue-rest episode.
                    # A fresh rest episode can begin after recovery.
                    state.is_resting = False
                    state.rest_ticks = 0
            else:
                state.is_exhausted = False
                state.exhausted_ticks = 0
            if fatigue_rest_enabled and not state.is_exhausted:
                if state.is_resting and state.rest_ticks >= REST_MINIMUM_TICKS \
                        and state.body_state.fatigue <= REST_EXIT_FATIGUE:
                    state.is_resting = False
                    state.rest_ticks = 0
                if not state.is_resting and state.body_state.fatigue >= REST_ENTER_FATIGUE:
                    state.is_resting = True
                    state.rest_ticks = 0
            elif not fatigue_rest_enabled:
                state.is_resting = False
                state.rest_ticks = 0
            # While exhausted the fatigue episode is frozen (it was cleared on
            # entry); rest_ticks advances only on an actual rest tick below.
            resting[actor.id] = state.is_resting
            exhausted[actor.id] = state.is_exhausted
        # No action has been committed while any other controller was deciding.
        offset = world.tick % len(self.actors)
        order = self.actors[offset:] + self.actors[:offset]
        ceremony = set(self.family.pending['parent_ids']) if self.family.pending and self.family.pending.get('ceremony', False) else set()
        guided = {a.id for a in self.actors if a.id in self.nest_guide_until}
        # While guided inside the nest, an organism whose own brain proposes EAT
        # when it still needs energy/food executes normally as 'controller' rather
        # than starving inside a forced caretaker WAIT lock.
        guided_eat_in_nest = {
            a.id for a in self.actors
            if (a.id in guided and world.is_in_nest(a.state)
                and not exhausted[a.id] and not resting[a.id]
                and proposals[a.id].verb == ActionVerb.EAT
                and (a.state.body_state.energy < PAIR_MIN_ENERGY
                     or a.state.body_state.hunger >= 0.30))
        }
        sources = {a.id: 'family' if a.id in ceremony else
                   'physiology' if (exhausted[a.id] or resting[a.id]) else
                   'caretaker' if (a.id in guided and a.id not in guided_eat_in_nest) else 'controller'
                   for a in self.actors}
        results = {}
        for actor in order:
            if actor.id in ceremony:
                self._stop_motor(actor.state)
                results[actor.id] = (ActionOutcome(
                    proposed_action=proposals[actor.id], executed_action=Action(ActionVerb.WAIT),
                    status=ActionStatus.FAMILY_CEREMONY, message='Player-requested nesting ceremony'),
                    {'reward': 0.0, 'nutrition_gained': 0.0, 'displacement': 0.0})
                continue
            if exhausted[actor.id]:
                results[actor.id] = self._apply_exhaustion_tick(actor, proposals[actor.id])
                continue
            if resting[actor.id]:
                results[actor.id] = self._apply_rest_tick(actor, proposals[actor.id])
            elif actor.id in guided and actor.id not in guided_eat_in_nest:
                results[actor.id] = self._apply_caretaker_guide_tick(
                    actor, proposals[actor.id], peer_targets[actor.id])
            else:
                results[actor.id] = world.apply_cognitive_action(
                    proposals[actor.id], creature=actor.state, actor_id=actor.id, extra_targets=peer_targets[actor.id],
                    regrow_at_origin=len(self.actors) > 1 and world.profile == 'layered_habitat')
        expense_scale = CARE_EXPENSE_SCALES[self.family.care_profile]
        for actor in self.actors:
            state = actor.state
            outcome, deltas = results[actor.id]
            # Passive recovery is granted only by the exhaustion body gate and is
            # applied on top of every ordinary expense; every other actor and
            # profile passes 0.0, reproducing the historical balance exactly.
            recovery_energy = pacing['exhaustion_recovery_energy'] if exhausted[actor.id] else 0.0
            state.body_state, physiology = state.physiology.step(
                current=state.body_state, action_verb=outcome.executed_action.verb.value,
                nutrition_gained=outcome.nutrition_gained,
                novel_stimuli_count=world.count_novel_stimuli(
                    state, extra_targets=peer_targets[actor.id]),
                in_nest=world.is_in_nest(state),
                expense_scale=expense_scale,
                recovery_energy=recovery_energy,
                movement_expense_scale=pacing['movement_expense_scale'],
                curiosity_rebound=(self.family.care_profile != 'legacy'))
            deltas.update(physiology)
            # A body with no energy left refuses to keep walking on the route it
            # committed to before it ran dry. The exhaustion STATE starts on the
            # next decision boundary (the audit attributes that WAIT to
            # physiology); stopping the motor here means the interval in between
            # has no residual glide, so "the motor stops" is physically true
            # rather than true only from the next boundary onwards.
            if exhaustion_enabled and not exhausted[actor.id] \
                    and state.body_state.energy <= EXHAUSTION_ENTER_ENERGY:
                self._stop_motor(state)
        world.sim_clock += self.interval
        world.tick += 1
        audits = {}
        for actor in self.actors:
            state, cognition = actor.state, actor.cognition
            action, before = proposals[actor.id], observations[actor.id]
            outcome, deltas = results[actor.id]
            pending = state.sleep_consolidation_due
            # Exhaustion must not manufacture sleep or memory consolidation: the
            # exhaustion tick is never sleep-eligible, even at night in the nest,
            # and it resets the consecutive-sleep streak so a mixed streak can
            # never trip SLEEP_CONSOLIDATION_TICKS. Genuine independent sleep for
            # a non-exhausted actor is unaffected.
            world.apply_circadian_rest(outcome.executed_action.verb.value, deltas,
                                      world.sim_clock, creature=state,
                                      resting_in_place=fatigue_rest_enabled and resting[actor.id],
                                      sleep_eligible=not exhausted[actor.id])
            if pending or state.sleep_consolidation_due:
                state.sleep_consolidation_due = False
                cognition.sleep_consolidation_count += 1
                cognition.last_sleep_consolidation_audit = cognition.memory_bank.sleep_consolidate()
                cognition.consolidation_events.append({
                    'tick': world.tick, 'sim_time': round(world.sim_clock, 2),
                    'consolidation_index': cognition.sleep_consolidation_count,
                    **(cognition.last_sleep_consolidation_audit or {})})
                del cognition.consolidation_events[:-8]
            after = world.get_observation(outcome.executed_action.target_id, creature=state,
                                          extra_targets=peer_targets[actor.id])
            target_id = action.target_id or outcome.executed_action.target_id
            target = next((e for e in before.perceived_entities if e.id == target_id), None)
            state.working_state = update_working_state(
                current=state.working_state, proposed_action=action,
                executed_action=outcome.executed_action, outcome_status=outcome.status,
                target_entity=target,
                is_at_contact=any(within_contact(e.distance, world.contact_distance) for e in after.perceived_entities))
            # Caretaker touch reaction is actor-specific: only the targeted
            # creature (or the primary when no explicit target was recorded,
            # matching the legacy default) receives the calming effect, and
            # only within honest touch distance of the shared hand.
            touch_target = world.touch_target_creature
            if (world.is_caretaker_touching
                    and (touch_target is state
                         or (touch_target is None and state is world.primary_creature))
                    and state.position.distance_to(world.caretaker_pos) <= 1.5):
                state.body_state = BodyState(
                    energy=state.body_state.energy, hunger=state.body_state.hunger,
                    fatigue=max(0, state.body_state.fatigue - .01),
                    curiosity=min(1, state.body_state.curiosity + .02))
                deltas['delta_curiosity'] = deltas.get('delta_curiosity', 0) + .02
                deltas['delta_fatigue'] = deltas.get('delta_fatigue', 0) - .01
            # Control Lab post-decision telemetry: pre/post diff for this
            # actor's decision, then auto-clear a one-shot intervention so the
            # next boundary returns strictly to baseline.
            cl_steering_now = getattr(cognition.brain, 'steering_config', None)
            cognition.control_lab['last_execution_diff'] = build_execution_diff(
                decision_tick=world.tick,
                direction_id=cognition.control_lab.get('steering_direction_id', 'satiety_action_query'),
                mode=cognition.control_lab.get('steering_mode', 'continuous'),
                steering_was_active=cl_active[actor.id],
                steering_alpha=float(cl_steering_now.alpha) if cl_steering_now is not None else 0.0,
                preview=cl_preview[actor.id],
                telemetry=telemetry[actor.id],
                proposed_action=action,
                executed_action=outcome.executed_action,
                action_status=outcome.status.value,
                execution_source=sources[actor.id],
                body_before=cl_body_before[actor.id],
                body_after=state.body_state.to_dict())
            maybe_consume_one_shot(cognition, world.tick, steering_was_active=cl_active[actor.id])
            if sources[actor.id] != 'controller':
                # Body rest must not be credited to the controller: recovery
                # and the clamped intent form no engram. The proposal, the
                # executed typed WAIT and all deltas stay fully audited.
                engram, salience, wrote = None, 0.0, False
            else:
                # Deduplicating write path (M-B1 G6), garden-lab worlds only:
                # one trace per (target, verb, outcome bucket), refreshed on
                # repeat, so a genuine success is not evicted by later
                # repetitive writes. Legacy and non-lab worlds keep the raw
                # historical write path.
                engram, salience, wrote, _ = process_experience(
                    before, action, outcome.executed_action, outcome, deltas,
                    state.body_state, cognition.memory_bank, tick=world.tick - 1,
                    rejection_engram_reward=self.research_rejection_engram_reward,
                    dedup=self._memory_lab_active())
            cognition.action_event_seq += 1
            if wrote and engram:
                cognition.latest_written_engram_id = engram.id
                out = engram.content.outcome_delta
                cognition.last_engram_write = {
                    'tick': world.tick, 'id': engram.id,
                    'cue': decode_perceptual_features(engram.content.perceptual_features),
                    'action_verb': engram.content.action_verb, 'target_id': engram.content.target_id,
                    'outcome_status': out.get('status', ''),
                    'delta_hunger': round(out.get('delta_hunger', 0), 3),
                    'delta_energy': round(out.get('delta_energy', 0), 3),
                    'reward': round(out.get('reward', 0), 2), 'salience': round(salience, 3)}
            selected = telemetry[actor.id]
            cognition.decision_history.append({
                'tick': world.tick, 'selected_verb': action.verb.value, 'target_id': action.target_id,
                'action_status': outcome.status.value,
                'execution_source': sources[actor.id],
                'executed_action': outcome.executed_action.to_dict(),
                'raw_verb_probs': {k: round(v, 4) for k, v in selected.get('raw_verb_probs', {}).items()},
                'post_mask_verb_probs': {k: round(v, 4) for k, v in selected.get('post_mask_verb_probs', {}).items()},
                'exploration_fired': bool(selected.get('exploration_fired', False)),
                'retrieved_memories': [
                    {'id': m.get('id'), 'similarity': round(float(m.get('similarity', 0)), 3)}
                    for m in memories[actor.id].get('engrams_retrieved', [])],
                'memory_written': engram.id if wrote and engram else None})
            del cognition.decision_history[:-32]
            # L1a: assemble this actor's pinned explanation event (read-side,
            # from the values just recorded). A quiet tick pins nothing; the
            # previous event stays until the actor's next notable one.
            gate = None
            if sources[actor.id] == 'physiology':
                gate = 'exhaustion' if exhausted[actor.id] else 'fatigue_rest'
            elif sources[actor.id] == 'family':
                gate = 'family_ceremony'
            explanation = assemble_for_tick(build_tick_evidence(
                actor_id=actor.id,
                actor_name=actor.name,
                timeline_epoch=int(getattr(self, 'timeline_epoch', 1)),
                tick=world.tick,
                sim_time=world.sim_clock,
                observation=before,
                action=action,
                executed_action=outcome.executed_action,
                status=outcome.status.value,
                source=sources[actor.id],
                body_gate=gate,
                telemetry=telemetry[actor.id],
                engram_write=cognition.last_engram_write if wrote else None,
                memory_written=engram.id if wrote and engram else None,
                body_after=state.body_state.to_dict(),
                checkpoint_identity=getattr(actor.cognition.brain, 'checkpoint_identity', None),
                care_profile=self.family.care_profile,
                environment_profile=world.profile,
            ))
            if explanation is not None:
                cognition.last_explanation = explanation
            audits[actor.id] = {
                'mochling_id': actor.id,
                'timeline_epoch': int(getattr(self, 'timeline_epoch', 1)),
                'tick': world.tick,
                'world_state': copy.deepcopy(world_before),
                'observation': before.to_dict(), 'body_state': before.body_state.to_dict(),
                'model_inputs': inputs[actor.id], 'proposed_action': action.to_dict(),
                'executed_action': {**outcome.executed_action.to_dict(), 'status': outcome.status.value,
                                    'source': sources[actor.id]},
                'body_gates': {'exhaustion': {'active': bool(exhausted[actor.id]),
                                              'ticks': int(state.exhausted_ticks)},
                               'fatigue_rest': {'active': bool(resting[actor.id]),
                                                'ticks': int(state.rest_ticks)}},
                'outcome': {**outcome.to_dict(), 'deltas': dict(deltas),
                            'body_state_after': state.body_state.to_dict(),
                            'memory_written': engram.id if wrote and engram else None},
            }
        self.last_step_audits = audits
        # Family time advances once per shared cadence boundary, after every
        # current actor has completed decisions, validation and audits: ages
        # grow by the shared interval and an accepted birth is delivered here,
        # so the child's history starts empty at the next boundary.
        self._advance_family()


    @staticmethod
    def _stop_motor(state):
        state.motor_mode = 'stopped'
        state.motor_target_id = None
        state.motor_velocity = Vec2D(0.0, 0.0)
        state.current_waypoints = []
        state.current_waypoint_idx = 0

    def _apply_rest_tick(self, actor: CreatureActor, proposal: Action):
        """Execute one body-gated rest tick: typed WAIT, zero reward/nutrition.

        The neural proposal stays unmodified and fully audited; the body gate
        only replaces world execution. The motor is stopped so no physics
        microstep can move a resting body, and rest_ticks advances exactly
        once per cognitive boundary. No world, ecology or RNG advance happens
        here beyond the ordinary single boundary this method is part of.
        """
        state = actor.state
        state.motor_mode = "stopped"
        state.motor_target_id = None
        state.motor_velocity = Vec2D(0.0, 0.0)
        state.current_waypoints = []
        state.current_waypoint_idx = 0
        state.rest_ticks += 1
        outcome = ActionOutcome(
            proposed_action=proposal,
            executed_action=Action(ActionVerb.WAIT),
            status=ActionStatus.PHYSIOLOGICAL_REST,
            message='Body fatigue rest (cozy-v1, cozy-v2)',
        )
        return outcome, {"reward": 0.0, "nutrition_gained": 0.0, "displacement": 0.0}

    def _apply_exhaustion_tick(self, actor: CreatureActor, proposal: Action):
        """Execute one nonlethal exhaustion tick: typed WAIT, zero reward/nutrition.

        This is a body CAPACITY limit, not a learned policy, preference, sleep or
        penalty. The neural controller still produced its ordinary typed proposal
        at the ordinary cadence and it stays unmodified and fully audited; the
        body gate only replaces world execution. The motor is stopped, including
        every outstanding waypoint, so no physics microstep can move an exhausted
        body. The creature keeps its identity, memories, brain context and
        lineage. `exhausted_ticks` advances exactly once per cognitive boundary;
        the passive recovery itself is applied by PhysiologyEngine.step() with
        recovery_energy, after all ordinary expenses.
        """
        state = actor.state
        self._stop_motor(state)
        state.exhausted_ticks += 1
        outcome = ActionOutcome(
            proposed_action=proposal,
            executed_action=Action(ActionVerb.WAIT),
            status=ActionStatus.PHYSIOLOGICAL_EXHAUSTION,
            message='Body energy exhaustion (cozy-v2): nonlethal passive recovery',
        )
        return outcome, {"reward": 0.0, "nutrition_gained": 0.0, "displacement": 0.0}

    def _is_settled_for_nest_guide(self, state) -> bool:
        """True once a caretaker-guided creature has walked close enough to the
        nest centre that two founders approaching from opposite sides still
        satisfy PAIR_MAX_SEPARATION (not just the outer nest_radius perimeter)."""
        world = self.habitat
        arrive_radius = min(world.nest_radius * 0.45, PAIR_MAX_SEPARATION * 0.4)
        return world.is_in_nest(state) and state.position.distance_to(world.nest_pos) <= arrive_radius

    def _apply_caretaker_guide_tick(
        self, actor: CreatureActor, proposal: Action, extra_targets: dict[str, Entity]
    ):
        """Execute one player-requested caretaker nest-guidance tick.

        Honest player assistance: the creature's neural proposal remains
        unmodified in audits, physiology dynamics continue normally, and
        no engram is created because execution source is 'caretaker'.
        """
        world = self.habitat
        state = actor.state
        if self._is_settled_for_nest_guide(state):
            self._stop_motor(state)
            outcome = ActionOutcome(
                proposed_action=proposal,
                executed_action=Action(ActionVerb.WAIT),
                status=ActionStatus.CARETAKER_INTERVENTION,
                message='Caretaker guiding: waiting gently in the nest',
            )
            return outcome, {'reward': 0.0, 'nutrition_gained': 0.0, 'displacement': 0.0}
        if 'nest' in world.entities:
            target_pos = world.entities['nest'].position
            # Caretaker guidance is not limited by the creature's visual view_distance:
            # engage the habitat's existing waypoint motor toward 'nest' directly.
            if state.motor_mode != 'walking' or state.motor_target_id != 'nest' or not state.current_waypoints:
                state.motor_mode = 'walking'
                state.motor_target_id = 'nest'
                if world.topology is not None:
                    state.current_waypoints = world.topology.find_path(state.position, target_pos)
                    state.current_waypoint_idx = 0
                    if state.current_waypoints:
                        state.heading = state.position.angle_to(state.current_waypoints[0][1])
                else:
                    state.heading = state.position.angle_to(target_pos)
            outcome = ActionOutcome(
                proposed_action=proposal,
                executed_action=Action(ActionVerb.APPROACH, 'nest'),
                status=ActionStatus.CARETAKER_INTERVENTION,
                nutrition_gained=0.0,
                displacement=0.0,
                reward=0.0,
                message='Caretaker guiding Mochling to the nest',
            )
            return outcome, {'reward': 0.0, 'nutrition_gained': 0.0, 'displacement': 0.0}
        disp_vec = world.nest_pos - state.position
        dist = disp_vec.norm()
        step = min(dist, world.walk_speed * self.interval)
        if dist > 1e-6 and step > 0.0:
            state.position = state.position + disp_vec.normalized() * step
        self._stop_motor(state)
        outcome = ActionOutcome(
            proposed_action=proposal,
            executed_action=Action(ActionVerb.APPROACH, None),
            status=ActionStatus.CARETAKER_INTERVENTION,
            displacement=step,
            message='Caretaker guiding Mochling to the nest',
        )
        return outcome, {'reward': 0.0, 'nutrition_gained': 0.0, 'displacement': step}

    # ------------------------------------------------------------------
    # Family API (contract, 22 October 2026). Authored world rules; not a
    # learned social model and no label/lineage/genome information enters
    # perception or prompts.
    # ------------------------------------------------------------------

    def _pair_reasons(self, a: CreatureActor, b: CreatureActor) -> list[str]:
        """Unmet-condition reasons for one explicit pair; mutates nothing."""
        world = self.habitat
        reasons: list[str] = []
        if a is b:
            reasons.append('parents must be two distinct creatures')
        for parent in (a, b):
            body = parent.state.body_state
            if parent.life.stage != 'adult':
                reasons.append(f'{parent.id} is not an adult')
            if body.energy < PAIR_MIN_ENERGY:
                reasons.append(f'{parent.id} energy below {PAIR_MIN_ENERGY}')
            if body.fatigue > PAIR_MAX_FATIGUE:
                reasons.append(f'{parent.id} fatigue above {PAIR_MAX_FATIGUE}')
            if body.hunger > PAIR_MAX_HUNGER:
                reasons.append(f'{parent.id} hunger above {PAIR_MAX_HUNGER}')
            if not world.is_in_nest(parent.state):
                reasons.append(f'{parent.id} is not in the nest')
        if a is not b:
            separation = a.state.position.distance_to(b.state.position)
            if separation > PAIR_MAX_SEPARATION:
                reasons.append(f'pair separation {separation:.2f} above {PAIR_MAX_SEPARATION}')
        cap = self.family.max_creatures
        if len(self.actors) >= cap:
            reasons.append(f'family cap of {cap} reached')
        if self.family.pending is not None:
            reasons.append('a birth is already pending')
        if self.family.parent_cooldowns:
            # Cooldowns belong to the parents that just gave birth; unrelated
            # rested adults stay free to pair immediately.
            for parent in (a, b):
                if world.sim_clock < self.family.parent_cooldowns.get(parent.id, 0.0):
                    reasons.append(f'{parent.id} birth cooldown in progress')
        elif world.sim_clock < self.family.cooldown_until_sim:
            # Legacy saves without per-parent records keep the global cooldown.
            reasons.append('birth cooldown in progress')
        return reasons

    def request_pair(self, parent_a: str, parent_b: str) -> dict[str, Any]:
        """Explicit player pairing; acceptance never depends on learned policy.

        Rejections mutate no state and consume no RNG (checked against the
        family RNG stream itself in tests). Acceptance only schedules a fixed
        world-owned delay; the accepted birth is never silently cancelled by
        later parent behaviour.
        """
        world = self.habitat
        by_id = {a.id: a for a in self.actors}
        unknown = [repr(p) for p in (parent_a, parent_b)
                   if not isinstance(p, str) or p not in by_id]
        if unknown:
            return {'status': 'error',
                    'message': f'unknown parent id(s): {", ".join(unknown)}'}
        reasons = self._pair_reasons(by_id[parent_a], by_id[parent_b])
        if reasons:
            return {'status': 'error', 'message': '; '.join(reasons)}
        if not self.family.checkpoint_path or not Path(self.family.checkpoint_path).is_file():
            return {'status': 'error', 'message': 'The trained checkpoint is unavailable for birth'}
        pending = {
            'id': f'birth-{self.family.birth_counter + 1}',
            'parent_ids': (parent_a, parent_b),
            'due_at_sim': world.sim_clock + BIRTH_DELAY_SECONDS,
            'ceremony': True,
        }
        self.family.pending = pending
        self.nest_guide_until.clear()
        for actor in (by_id[parent_a], by_id[parent_b]):
            self._stop_motor(actor.state)
        self._record_family_event({
            'id': pending['id'], 'kind': 'pairing', 'sim_time': world.sim_clock,
            'parent_ids': [parent_a, parent_b], 'child_id': None})
        return {'status': 'ok', 'message': 'birth scheduled',
                'birth_id': pending['id']}

    def request_guide_to_nest(self, mochling_id: str | None = None,
                              duration_seconds: float = 90.0) -> dict[str, Any]:
        """Explicit player caretaker command guiding Mochling(s) to the nest.

        Marks the targeted actors as caretaker-guided for up to `duration_seconds`
        of simulated time (cleared earlier by pairing, birth, reset, or load).
        """
        world = self.habitat
        if self.family.pending is not None:
            return {'status': 'error', 'message': 'a birth is already pending'}
        by_id = {a.id: a for a in self.actors}
        if mochling_id is not None:
            if not isinstance(mochling_id, str) or mochling_id not in by_id:
                return {'status': 'error', 'message': f'unknown actor id: {mochling_id!r}'}
            targets = [by_id[mochling_id]]
        else:
            adults = [a for a in self.actors if a.life.stage == 'adult']
            targets = adults if adults else list(self.actors)
        if not targets:
            return {'status': 'error', 'message': 'no actors available to guide'}
        until = world.sim_clock + float(duration_seconds)
        guided_ids: list[str] = []
        for actor in targets:
            self.nest_guide_until[actor.id] = until
            guided_ids.append(actor.id)
            if not actor.state.is_exhausted and not actor.state.is_resting and not self._is_settled_for_nest_guide(actor.state):
                self._stop_motor(actor.state)
                if 'nest' in world.entities and world.topology is not None:
                    actor.state.motor_mode = 'walking'
                    actor.state.motor_target_id = 'nest'
                    actor.state.current_waypoints = world.topology.find_path(
                        actor.state.position, world.entities['nest'].position)
                    actor.state.current_waypoint_idx = 0
        return {'status': 'ok', 'message': 'guiding to nest',
                'guided_actor_ids': guided_ids, 'until_sim_time': round(until, 2)}

    def _record_family_event(self, event: dict[str, Any]) -> None:
        self.family.events.append(event)
        del self.family.events[:-FAMILY_EVENT_LIMIT]

    def set_max_creatures(self, cap: int) -> dict[str, Any]:
        """Update the world's live population cap (never deletes existing actors)."""
        if isinstance(cap, bool) or not isinstance(cap, int) or not (MIN_FAMILY_CAP <= cap <= MAX_FAMILY_CAP):
            return {
                'status': 'error',
                'message': f'max_creatures must be an integer between {MIN_FAMILY_CAP} and {MAX_FAMILY_CAP}',
            }
        self.family.max_creatures = cap
        return {'status': 'ok', 'max_creatures': cap}

    def family_view(self) -> dict[str, Any]:
        """Read-only family snapshot for the client (IPC WorldState.family)."""
        world = self.habitat
        adults = [a for a in self.actors if a.life.stage == 'adult']
        pairs = []
        for i in range(len(adults)):
            for j in range(i + 1, len(adults)):
                reasons = self._pair_reasons(adults[i], adults[j])
                pairs.append({'parent_ids': [adults[i].id, adults[j].id],
                              'ready': not reasons, 'reasons': reasons})
        pending = self.family.pending
        pending_view = None
        if pending is not None:
            pending_view = {
                'id': pending['id'], 'parent_ids': list(pending['parent_ids']),
                'seconds_remaining': max(0.0, pending['due_at_sim'] - world.sim_clock),
                'duration_seconds': BIRTH_DELAY_SECONDS,
                'progress': max(0.0, min(1.0, 1.0 - (pending['due_at_sim'] - world.sim_clock) / BIRTH_DELAY_SECONDS)),
                'ceremony': pending.get('ceremony', False)}
        from mochi.terrarium.collection import collection_view
        return {
            'archive': collection_view(self),
            'pairs': pairs,
            'pending_birth': pending_view,
            'events': copy.deepcopy(self.family.events),
            'cap': self.family.max_creatures,
            'min_cap': MIN_FAMILY_CAP,
            'max_cap': MAX_FAMILY_CAP,
            'count': len(self.actors),
            'guiding_actor_ids': sorted(
                aid for aid, until in self.nest_guide_until.items() if until > world.sim_clock),
        }

    def lineage_view(self, actor: 'CreatureActor | str') -> dict[str, Any]:
        """Read-only lineage record for one actor (IPC MochlingEnvelope.lineage)."""
        if isinstance(actor, CreatureActor):
            target = actor
        else:
            target = next((a for a in self.actors if a.id == actor), None)
            if target is None:
                raise ValueError(f'Unknown actor {actor!r}')
        life = target.life
        return {
            'parent_ids': list(life.parent_ids),
            'generation': life.generation,
            'age_seconds': life.age_seconds,
            'stage': life.stage,
            'traits': {
                'coat': target.cognition.appearance.base_color,
                'pattern_type': target.cognition.appearance.pattern_type,
                # A migrated legacy body can have custom parameters unrelated
                # to its neutral metadata. Do not present those as inherited.
                'metabolic_rate': None if life.legacy_phenotype else life.genome.expressed_factor('metabolic_rate'),
                'fatigue_recovery': None if life.legacy_phenotype else life.genome.expressed_factor('fatigue_recovery'),
            },
            'inheritance': {
                locus: {'alleles': [allele.to_dict()
                                    for allele in life.genome.locus(locus)]}
                for locus in ALL_LOCI} if not life.legacy_phenotype else {},
        }

    def reset_family(self) -> dict[str, Any]:
        """Return to the snapshotted founder scenario; drop child and family state.

        Physical world/body state is NOT reset here: the session layer owns
        that reset and calls this afterwards, at which point founder expression
        (baseline-derived physiology factors and actual founder coats) is
        re-applied exactly once.
        """
        fam = self.family
        by_id = {a.id: a for a in self.actors}
        founders = []
        for founder_id in fam.founder_ids:
            actor = by_id.get(founder_id)
            if actor is None:
                raise ValueError(f'Founder {founder_id!r} is not present; cannot reset family')
            founders.append(actor)
        for actor in founders:
            genome = fam.founder_genomes[actor.id]
            legacy = actor.life.legacy_phenotype
            object.__setattr__(actor, 'life', LifeRecord(
                genome=copy.deepcopy(genome), parent_ids=(), generation=0,
                age_seconds=FOUNDER_ADULT_AGE_SECONDS, legacy_phenotype=legacy))
            if not legacy:
                apply_expression(actor.state.physiology, genome)
            appearance = actor.cognition.appearance
            appearance.base_color = genome.coat_base[0].value
            appearance.accent_color = genome.coat_accent[0].value
            if not legacy:
                appearance.body_scale = ADULT_BODY_SCALE
        fam.pending = None
        fam.events = []
        fam.birth_counter = 0
        fam.cooldown_until_sim = 0.0
        fam.parent_cooldowns.clear()
        fam.next_actor_number = len(fam.founder_ids) + 1
        fam.fresh_birth_rng()
        dropped = {id(a.state) for a in self.actors} - {id(a.state) for a in founders}
        self.actors = tuple(founders)
        if self.habitat.touch_target_creature is not None \
                and id(self.habitat.touch_target_creature) in dropped:
            self.habitat.touch_target_creature = None
        self.last_step_audits = None
        self.nest_guide_until.clear()
        return {'status': 'ok', 'founder_ids': list(fam.founder_ids)}

    def _advance_family(self) -> None:
        """Advance per-actor ages once per shared boundary; deliver due births."""
        world = self.habitat
        for actor in self.actors:
            actor.life.age_seconds += self.interval
            if actor.life.legacy_phenotype:
                continue
            target_scale = ADULT_BODY_SCALE if actor.life.stage == 'adult' \
                else JUVENILE_BODY_SCALE
            if actor.cognition.appearance.body_scale != target_scale:
                actor.cognition.appearance.body_scale = target_scale
        pending = self.family.pending
        if pending is not None and world.sim_clock >= pending['due_at_sim'] - 1e-9:
            self._deliver_birth(pending)

    def _deliver_birth(self, pending: dict[str, Any]) -> None:
        """Construct the child at a cognition boundary: genuine new owner.

        The child gets the exact trained checkpoint on CPU (no untrained or
        random fallback, no copied parental memories), its own body, brain,
        context, RNG, physiology and an empty history. Added after all
        current actors completed this boundary, it first acts at the next one.
        """
        world = self.habitat
        fam = self.family
        by_id = {a.id: a for a in self.actors}
        occupied_ids = set(by_id) | set(self.archive)
        parents = [by_id[p] for p in pending['parent_ids'] if p in by_id]
        if len(parents) != 2 or {a.id for a in parents} != set(pending['parent_ids']):
            raise RuntimeError(
                f"Pending birth {pending['id']} lacks its parents; refusing to fabricate a child")
        parent_a, parent_b = parents
        if fam.checkpoint_path is None:
            raise ValueError('No stored checkpoint for births; construct via create_founders')
        checkpoint = Path(fam.checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        # Stage randomness until construction succeeds. A failed load must not
        # consume alleles and change the still-pending child's identity.
        birth_rng = random.Random()
        birth_rng.setstate(fam.birth_rng.getstate())
        genome = Genome.sample_child_genome(
            parent_a.life.genome, parent_b.life.genome,
            parent_a.id, parent_b.id, birth_rng, allow_mutation=True)
        coat_base = genome.expressed_coat('coat_base', birth_rng)
        coat_accent = genome.expressed_coat('coat_accent', birth_rng)
        child_number = fam.next_actor_number
        while f'mochi-{child_number}' in world.entities or f'mochi-{child_number}' in occupied_ids:
            child_number += 1
        child_id = f'mochi-{child_number}'
        child_seed = fam.scenario_seed + 1009 * child_number
        # Construction must not re-seed the ambient Torch stream.
        with torch.random.fork_rng(devices=[]):
            brain = MochiCausalBrain(fam.ancestor_name, device='cpu', seed=child_seed)
            brain.load_bridge_checkpoint(checkpoint)
            if getattr(self, 'speech_adapter_path', None):
                brain.load_speech_adapter(self.speech_adapter_path)
            if getattr(self, 'motor_adapter_path', None):
                brain.load_motor_adapter(self.motor_adapter_path)
        bank = EngramMemoryBank(capacity=50)
        brain.attach_memory_bank(bank)
        # A newborn brain starts on the class defaults; point its pointer-bias
        # switch and consolidation predicate at this world's lab mode like
        # every other actor's.
        brain.memory_target_bias_enabled = self._memory_lab_active()
        brain.memory_reconsolidation_enabled = self._memory_lab_active()
        bank.merge_requires_target_match = self._memory_lab_active()
        appearance = MochlingAppearance(
            pattern_seed=inherited_pattern_seed(
                parent_a.cognition.appearance, parent_b.cognition.appearance,
                birth_index=fam.birth_counter),
            base_color=coat_base, accent_color=coat_accent,
            body_scale=JUVENILE_BODY_SCALE,
            ear_shape=genome.expressed_discrete('ear_shape', birth_rng),
            tail_shape=genome.expressed_discrete('tail_shape', birth_rng),
            eye_color=genome.expressed_discrete('eye_color', birth_rng),
            pattern_type=genome.expressed_discrete('pattern_type', birth_rng),
            ear_size=genome.expressed_factor('ear_size'),
            head_scale=genome.expressed_factor('head_scale'),
            eye_scale=genome.expressed_factor('eye_scale'))
        scenario = _birth_scenario(fam)
        position = Vec2D(world.nest_pos.x, world.nest_pos.y)
        if scenario is not None:
            position = Vec2D(position.x + scenario.offset[0], position.y + scenario.offset[1])
        if world.topology is not None:
            position = world.topology.settle_position(position)
        state = CreatureState(position=position)
        apply_expression(state.physiology, genome)
        life = LifeRecord(
            genome=genome,
            parent_ids=(parent_a.id, parent_b.id),
            generation=max(parent_a.life.generation, parent_b.life.generation) + 1,
            age_seconds=0.0)
        cognition = CognitionState(brain, bank, appearance)
        child = CreatureActor(child_id, generated_name(fam.scenario_seed, child_id,
                                                    [a.name for a in self.actors] + [e['record']['name'] for e in self.archive.values()]),
                              state, cognition, life)
        fam.birth_rng.setstate(birth_rng.getstate())
        fam.pending = None
        fam.birth_counter += 1
        # Authored environment (off by default). Any food is placed *after* the
        # child exists, at the position the child was born into; nothing about the
        # child's body, brain or memory changes, and the child must still choose to
        # eat it.
        if scenario is not None and scenario.food != "none":
            self._place_birth_food(child, world, scenario)
        fam.parent_cooldowns[parent_a.id] = world.sim_clock + BIRTH_COOLDOWN_SECONDS
        fam.parent_cooldowns[parent_b.id] = world.sim_clock + BIRTH_COOLDOWN_SECONDS
        fam.cooldown_until_sim = max(fam.parent_cooldowns.values(), default=0.0)
        fam.next_actor_number = child_number + 1
        self._record_family_event({
            'id': pending['id'], 'kind': 'birth', 'sim_time': world.sim_clock,
            'parent_ids': list(pending['parent_ids']), 'child_id': child_id})
        self.actors = tuple(self.actors) + (child,)
        self._sync_memory_lab_channels()

    def _place_birth_food(self, child, world, scenario: BirthScenario) -> None:
        """Place the scenario's real food entity relative to the child's spot.

        Deliberately minimal and honest: the entity is created by the same
        `spawn_entity` factory as any other world food (same cue family, same
        0.40 nutrition, same eat validation and consumption), it carries a
        recognisable authored id so its provenance is visible in every trace, and
        nothing else changes. It is *not* a memory, a reward or a caretaker feed:
        the child must select `eat` itself, and if it never does, the food simply
        stays there.
        """
        entity_id = f"{scenario.entity_prefix}{self.family.birth_counter}"
        while entity_id in world.entities or entity_id in world.seen_entity_ids:
            entity_id += "x"
        position = child.state.position
        world.spawn_entity(
            kind="food", shape=ShapeType.CIRCLE, color=ColorType.RED,
            x=position.x + scenario.food_offset[0],
            y=position.y + scenario.food_offset[1],
            entity_id=entity_id,
            regrows=(scenario.food == "patch"),
            movable=(None if not scenario.rooted else False),
            authored=True)



#: The scenario E1 actually ran under, kept as the compatibility meaning of the
#: historical `starter_food=True` flag: one berry at the nest, regrowing at origin.
STARTER_FOOD_SCENARIO = BirthScenario(name="starter-food-e1", food="patch",
                                      entity_prefix="starter_berry_")


def _birth_scenario(fam) -> BirthScenario | None:
    """Resolve the effective birth scenario, preserving the E1 alias exactly."""
    if fam.birth_scenario is not None:
        return fam.birth_scenario
    if fam.starter_food:
        return STARTER_FOOD_SCENARIO
    return None


def prepare_founder_scenario(world: TerrariumHabitat, actors, *,
                             family_demo: bool = False,
                             picnic_layout: bool | None = None) -> None:
    """Authored starting positions and meals; no body/policy override.

    When `picnic_layout` is enabled on a multi_biome world, places the bouncy
    ball centered in the flat Meadow clearing, moves the two existing red berries
    onto fixed patch origins flanking the lane (regrowing at those patch origins
    even if dragged away before eating), and starts two founders on the clearing
    edges. Otherwise preserves the historical nest-side setup byte-for-byte.
    """
    use_picnic = world.picnic_layout if picnic_layout is None else bool(picnic_layout)
    if use_picnic and world.profile == TerrariumHabitat.PROFILE_MULTI_BIOME and world.topology is not None:
        bx, by = world.PICNIC_BALL_POS
        if 'bouncy_ball' in world.entities:
            world.move_entity('bouncy_ball', bx, by)
        lx, ly = world.PICNIC_BERRY_LEFT_POS
        rx, ry = world.PICNIC_BERRY_RIGHT_POS
        world.picnic_patch_origins.clear()
        if 'red_berry' in world.entities:
            world.move_entity('red_berry', lx, ly)
            world.picnic_patch_origins['red_berry'] = (lx, ly)
        if 'red_berry_2' in world.entities:
            world.move_entity('red_berry_2', rx, ry)
            world.picnic_patch_origins['red_berry_2'] = (rx, ry)
        if len(actors) == 2:
            for fx, actor in zip(world.PICNIC_FOUNDER_XS, actors):
                actor.state.position = world.topology.settle_position(Vec2D(fx, by))
        return
    if len(actors) > 1 and world.topology is not None:
        if family_demo and len(actors) == 2:
            for index, actor in enumerate(actors):
                actor.state.position = world.topology.settle_position(
                    Vec2D(world.nest_pos.x - 1 + index * 2, world.nest_pos.y))
        for entity_id, actor in zip(('red_berry', 'red_berry_2'), actors):
            world.move_entity(entity_id, actor.state.position.x + .5, actor.state.position.y)


def create_founders(*, seed: int = 42, count: int = 2,
                    checkpoint_path: str | Path | None = None,
                    profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG,
                    ancestor_name: str = 'qyxu1994/instanton-childes-heavy',
                    day_length: float = DAY_LENGTH_SECONDS,
                    family_demo: bool = False,
                    starter_food: bool = False,
                    birth_scenario=None,
                    care_profile: str | None = None,
                    max_creatures: int = FAMILY_CAP,
                    research_rejection_engram_reward: float | None = None,
                    speech_adapter_path: str | Path | None = None,
                    motor_adapter_path: str | Path | None = None,
                    picnic_layout: bool = False) -> SharedWorldRuntime:
    """Load actual controllers on CPU, with no bridge download or untrained fallback.

    `care_profile` selects the authored world pacing bundle. `None` keeps the
    historical default (cozy-v2 for the prepared family demo, legacy otherwise);
    an explicit profile name overrides it, e.g. `cozy-v3` for the activity-audit
    pacing. A profile only scales authored body/economy numbers: it is not a
    neural input and it grants no new behaviour.

    `starter_food` is an authored scenario option, off by default: when a birth is
    delivered, one ordinary food entity is placed at the newborn's spawn position.
    It changes no body, brain, memory or reward rule, and the child must still
    choose to eat it. `birth_scenario` (a `BirthScenario`) generalises the same
    idea for named research contrasts (birth offset, one-time vs patch food,
    rooted food); it is `None` unless a caller asks for it.
    """
    if count not in (1, 2, 3):
        raise ValueError('Founder count must be one to three')
    if family_demo and count != 2:
        raise ValueError('The prepared family scenario requires two founders')
    checkpoint = (resolve_checkpoint(explicit_path=checkpoint_path, allow_download=False)
                  if checkpoint_path is not None else
                  resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False))
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    world = TerrariumHabitat(seed=seed, profile=profile, day_length=day_length,
                             picnic_layout=picnic_layout)
    actors = []
    for i in range(count):
        actor_seed = seed if i == 0 else seed + i * 1009
        # Construction must not re-seed another actor's ambient Torch stream.
        with torch.random.fork_rng(devices=[]):
            brain = MochiCausalBrain(ancestor_name, device='cpu', seed=actor_seed)
            brain.load_bridge_checkpoint(checkpoint)
            if speech_adapter_path is not None:
                brain.load_speech_adapter(speech_adapter_path)
            if motor_adapter_path is not None:
                brain.load_motor_adapter(motor_adapter_path)
        bank = EngramMemoryBank(capacity=50)
        brain.attach_memory_bank(bank)
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(world.creature_pos.x + i * 2, world.creature_pos.y))
        if i and world.topology is not None:
            state.position = world.topology.settle_position(state.position)
        appearance = MochlingAppearance(pattern_seed=actor_seed)
        founder_rng = random.Random(seed * 1000003 + 17 + i)
        if count > 1:
            # Visible founder variation, also distinguishable in the existing
            # coarse four-colour perception. Seed 42 preserves the canonical
            # legacy trio for deterministic tests; any other seed draws distinct
            # harmonious founder palettes so every new game feels fresh.
            if seed == 42:
                appearance.base_color, appearance.accent_color = (
                    ('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'), ('#FFDFD3', '#FF9AA2'))[i]
            else:
                founder_palettes = (
                    ('#A5D8F3', '#6A85D6'),  # sky blue
                    ('#9CDCB4', '#6AAB7B'),  # sage mint
                    ('#FFDFD3', '#FF9AA2'),  # peach blossom
                    ('#E6D7FF', '#9F86FF'),  # soft lavender
                    ('#FFE6C7', '#E9B44C'),  # warm apricot-gold
                    ('#FFF3C4', '#D9A441'),  # buttercream honey
                    ('#F8D7E8', '#D17BA6'),  # sakura rose
                    ('#C8ECE6', '#2EC4B6'),  # seafoam teal
                    ('#D8E2B8', '#7FB069'),  # matcha moss
                    ('#F3C8B8', '#D97B66'),  # warm terracotta
                    ('#D2D8F2', '#7C88C4'),  # misty periwinkle
                    ('#E8D3C5', '#A67C68'),  # toasted cinnamon
                )
                palette_rng = random.Random(seed * 1000003 + 7)
                chosen = palette_rng.sample(founder_palettes, k=min(count, len(founder_palettes)))
                appearance.base_color, appearance.accent_color = chosen[i]
        # Multi-founder demo scenario: seed 42 keeps the canonical 1.0 / 1.05
        # baseline pair for tests; other seeds gently vary founder physiology
        # within [0.94, 1.06] so each game starts with distinct parents.
        if seed == 42 or count == 1:
            meta_rate = 1.0 if i != 1 else 1.05
            rec_rate = 1.0 if i != 1 else 1.05
        else:
            meta_rate = round(founder_rng.uniform(0.94, 1.06), 3)
            rec_rate = round(founder_rng.uniform(0.94, 1.06), 3)
        life = LifeRecord(genome=Genome.founder_genome(
            appearance,
            metabolic_rate=meta_rate,
            fatigue_recovery=rec_rate,
            rng=founder_rng,
            sample_pattern_type=seed != 42))
        appearance.ear_shape = life.genome.expressed_discrete('ear_shape', founder_rng)
        appearance.tail_shape = life.genome.expressed_discrete('tail_shape', founder_rng)
        appearance.eye_color = life.genome.expressed_discrete('eye_color', founder_rng)
        # Seed 42 keeps the canonical homozygous "dappled" founders so existing
        # deterministic tests stay identical; every other seed expresses the
        # sampled coat-pattern locus like the other discrete morphology loci.
        appearance.pattern_type = life.genome.expressed_discrete('pattern_type', founder_rng)
        appearance.ear_size = life.genome.expressed_factor('ear_size')
        appearance.head_scale = life.genome.expressed_factor('head_scale')
        appearance.eye_scale = life.genome.expressed_factor('eye_scale')
        apply_expression(state.physiology, life.genome)
        cognition = CognitionState(brain, bank, appearance)
        actors.append(CreatureActor(f'mochi-{i + 1}',
                                   generated_name(seed, f'mochi-{i + 1}', (a.name for a in actors)),
                                    state, cognition, life))
    prepare_founder_scenario(world, actors, family_demo=family_demo,
                             picnic_layout=picnic_layout)
    # The prepared family demo runs the cozy-v3 care pacing profile (cheaper
    # movement stride, faster passive recovery from nonlethal exhaustion, and
    # fatigue rest); cozy-v2 stays explicitly selectable via --care-profile for
    # comparative research, and non-family scenarios default to legacy.
    if care_profile is None:
        care_profile = CARE_PROFILE_COZY_V3 if family_demo else CARE_PROFILE_LEGACY
    if care_profile not in CARE_PROFILES:
        raise ValueError(
            f'Unknown care profile {care_profile!r}; known profiles: {CARE_PROFILES}')
    runtime = SharedWorldRuntime(world, actors, care_profile=care_profile,
                                 max_creatures=max_creatures,
                                 research_rejection_engram_reward=research_rejection_engram_reward,
                                 speech_adapter_path=speech_adapter_path,
                                 motor_adapter_path=motor_adapter_path)
    # Births construct the exact same trained checkpoint on CPU; no fallback.
    runtime.family.checkpoint_path = str(checkpoint)
    runtime.family.ancestor_name = ancestor_name
    runtime.family.family_demo = family_demo
    runtime.family.starter_food = bool(starter_food)
    runtime.family.birth_scenario = birth_scenario
    return runtime


def main() -> None:
    """Run a reproducible local preview; this is not a multi-creature game launcher."""
    import argparse
    import json
    import platform
    import statistics
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--actors', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--profile', choices=TerrariumHabitat.KNOWN_PROFILES, default='flat_debug')
    parser.add_argument('--audit-path', type=Path, help='Optional seven-part JSONL actor decision records')
    args = parser.parse_args()
    if not 1 <= args.steps <= 10000:
        parser.error('--steps must be between 1 and 10000')
    population = create_founders(seed=args.seed, count=args.actors,
                                 checkpoint_path=args.checkpoint, profile=args.profile)
    timings = []
    output = args.audit_path.open('w') if args.audit_path else None
    started = time.perf_counter()
    try:
        for _ in range(args.steps):
            records = population.step()
            timings.extend(a.cognition.last_decision_latency_ms for a in population.actors)
            if output:
                for record in records.values():
                    output.write(json.dumps(record, sort_keys=True) + '\n')
    finally:
        if output:
            output.close()
    elapsed = time.perf_counter() - started
    rss = None
    if sys.platform.startswith('linux'):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({
        'seed': args.seed, 'profile': args.profile,
        'tick': population.habitat.tick, 'sim_clock': population.habitat.sim_clock,
        'wall_seconds': elapsed, 'decisions_per_second_per_actor': args.steps / elapsed,
        'decision_p95_ms': statistics.quantiles(timings, n=20, method='inclusive')[18]
                           if len(timings) > 1 else timings[0],
        'peak_rss_mib': rss, 'machine': platform.machine(),
        'actors': [{'id': a.id, 'position': asdict(a.state.position),
                    'body': a.state.body_state.to_dict(), 'memory_count': len(a.cognition.memory_bank),
                    'decision_count': a.cognition.action_event_seq} for a in population.actors],
        'limitations': 'Headless shared-world preview with mutual peer perception; breeding pending.'
    }, sort_keys=True))


if __name__ == '__main__':
    main()

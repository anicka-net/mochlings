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
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import torch

from mochi.actions.validator import within_contact
from mochi.actions.schema import Action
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
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.day_cycle import DAY_LENGTH_SECONDS
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import decode_perceptual_features


@dataclass(frozen=True)
class CreatureActor:
    id: str
    name: str
    state: CreatureState
    cognition: CognitionState

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip() or self.id.strip() != self.id:
            raise ValueError('Actor IDs must be nonempty strings without surrounding spaces')
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('Actor names must be nonempty strings')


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
        radius=0.5,
    )


class SharedWorldRuntime:
    """Synchronous CPU-first population with real, independently owned controllers.

    All actors share one habitat, one day clock and one ecology; every brain,
    memory bank, body and RNG stream is owned by exactly one actor. Scheduling
    is synchronous: all actors share one cadence and one cognition offset
    (which may be mid-interval after a partial-frame save/load).
    """

    def __init__(self, habitat: TerrariumHabitat, actors: list[CreatureActor]):
        if not actors or len(actors) > 3:
            raise ValueError('The demo population requires one to three actors')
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
        self.interval = interval
        self.last_step_audits: dict[str, dict[str, Any]] | None = None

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
        proposals, inputs, telemetry, memories = {}, {}, {}, {}
        for actor in self.actors:
            brain, observation = actor.cognition.brain, observations[actor.id]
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
            retrieved_ids = {m['id'] for m in memories[actor.id].get('engrams_retrieved', [])}
            inputs[actor.id]['memories_retrieved'] = copy.deepcopy([
                e.to_dict() for e in actor.cognition.memory_bank.engrams if e.id in retrieved_ids])
            inputs[actor.id]['selection_telemetry'] = telemetry[actor.id]
        # No action has been committed while any other controller was deciding.
        offset = world.tick % len(self.actors)
        order = self.actors[offset:] + self.actors[:offset]
        results = {a.id: world.apply_cognitive_action(
                       proposals[a.id], creature=a.state, extra_targets=peer_targets[a.id],
                       regrow_at_origin=len(self.actors) > 1 and world.profile == 'layered_habitat')
                   for a in order}
        for actor in self.actors:
            state = actor.state
            outcome, deltas = results[actor.id]
            state.body_state, physiology = state.physiology.step(
                current=state.body_state, action_verb=outcome.executed_action.verb.value,
                nutrition_gained=outcome.nutrition_gained,
                novel_stimuli_count=world.count_novel_stimuli(
                    state, extra_targets=peer_targets[actor.id]),
                in_nest=world.is_in_nest(state))
            deltas.update(physiology)
        world.sim_clock += self.interval
        world.tick += 1
        audits = {}
        for actor in self.actors:
            state, cognition = actor.state, actor.cognition
            action, before = proposals[actor.id], observations[actor.id]
            outcome, deltas = results[actor.id]
            pending = state.sleep_consolidation_due
            world.apply_circadian_rest(outcome.executed_action.verb.value, deltas,
                                      world.sim_clock, creature=state)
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
            engram, salience, wrote, _ = process_experience(
                before, action, outcome.executed_action, outcome, deltas,
                state.body_state, cognition.memory_bank, tick=world.tick - 1)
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
                'raw_verb_probs': {k: round(v, 4) for k, v in selected.get('raw_verb_probs', {}).items()},
                'post_mask_verb_probs': {k: round(v, 4) for k, v in selected.get('post_mask_verb_probs', {}).items()},
                'exploration_fired': bool(selected.get('exploration_fired', False)),
                'retrieved_memories': [
                    {'id': m.get('id'), 'similarity': round(float(m.get('similarity', 0)), 3)}
                    for m in memories[actor.id].get('engrams_retrieved', [])],
                'memory_written': engram.id if wrote and engram else None})
            del cognition.decision_history[:-32]
            audits[actor.id] = {
                'mochling_id': actor.id, 'timeline_epoch': 1, 'tick': world.tick,
                'world_state': copy.deepcopy(world_before),
                'observation': before.to_dict(), 'body_state': before.body_state.to_dict(),
                'model_inputs': inputs[actor.id], 'proposed_action': action.to_dict(),
                'executed_action': {**outcome.executed_action.to_dict(), 'status': outcome.status.value},
                'outcome': {**outcome.to_dict(), 'deltas': dict(deltas),
                            'body_state_after': state.body_state.to_dict(),
                            'memory_written': engram.id if wrote and engram else None},
            }
        self.last_step_audits = audits


def prepare_founder_food(world: TerrariumHabitat, count: int) -> None:
    """Two reachable starter meals; ordinary world layout, never a policy override."""
    if count > 1 and world.profile == TerrariumHabitat.PROFILE_LAYERED_HABITAT:
        for entity_id, offset in (('red_berry', .5), ('red_berry_2', 2.5)):
            world.move_entity(entity_id, world.creature_pos.x + offset, world.creature_pos.y)


def create_founders(*, seed: int = 42, count: int = 2,
                    checkpoint_path: str | Path | None = None,
                    profile: str = TerrariumHabitat.PROFILE_FLAT_DEBUG,
                    ancestor_name: str = 'qyxu1994/instanton-childes-heavy',
                    day_length: float = DAY_LENGTH_SECONDS) -> SharedWorldRuntime:
    """Load actual controllers on CPU, with no bridge download or untrained fallback."""
    if count not in (1, 2, 3):
        raise ValueError('Founder count must be one to three')
    checkpoint = (resolve_checkpoint(explicit_path=checkpoint_path, allow_download=False)
                  if checkpoint_path is not None else
                  resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False))
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    world = TerrariumHabitat(seed=seed, profile=profile, day_length=day_length)
    actors = []
    for i in range(count):
        actor_seed = seed if i == 0 else seed + i * 1009
        # Construction must not re-seed another actor's ambient Torch stream.
        with torch.random.fork_rng(devices=[]):
            brain = MochiCausalBrain(ancestor_name, device='cpu', seed=actor_seed)
            brain.load_bridge_checkpoint(checkpoint)
        bank = EngramMemoryBank(capacity=50)
        brain.attach_memory_bank(bank)
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(world.creature_pos.x + i * 2, world.creature_pos.y))
        if i and world.topology is not None:
            state.position = world.topology.settle_position(state.position)
        appearance = MochlingAppearance(pattern_seed=actor_seed)
        if count > 1:
            # Visible founder variation, also distinguishable in the existing
            # coarse four-colour perception. This is not inherited yet.
            appearance.base_color, appearance.accent_color = (
                ('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'), ('#FFDFD3', '#FF9AA2'))[i]
        cognition = CognitionState(brain, bank, appearance)
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Mochling {i + 1}', state, cognition))
    prepare_founder_food(world, count)
    return SharedWorldRuntime(world, actors)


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

"""Reversible frozen creature collection; no offscreen simulation or duplicated weights."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import tempfile
import uuid

from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.day_cycle import profile_has_energy_exhaustion
from mochi.terrarium.genetics import LifeRecord


def archive_reason(runtime, actor) -> str:
    if runtime.family.pending:
        return 'Wait until the nesting ceremony and birth are complete'
    if actor is runtime.actors[0]:
        return 'The first founder anchors this habitat and stays here for now'
    if runtime.habitat.is_caretaker_touching and runtime.habitat.touch_target_creature is actor.state:
        return 'Release the caretaker hand first'
    return ''


def restore_reason(runtime) -> str:
    from mochi.terrarium.population import FAMILY_CAP
    if runtime.family.pending:
        return 'Wait until the nesting ceremony and birth are complete'
    cap = getattr(runtime.family, 'max_creatures', FAMILY_CAP)
    if len(runtime.actors) >= cap:
        return 'Archive another Mochling to make room first'
    return ''


def collection_view(runtime) -> dict:
    reason = restore_reason(runtime)
    return {
        'actors': [{'id': aid, 'name': entry['record']['name'],
                    'generation': entry['life']['generation'],
                    'stage': LifeRecord.from_dict(entry['life']).stage,
                    'archived_at_sim': entry['archived_at_sim']}
                   for aid, entry in runtime.archive.items()],
        'candidates': [{'id': a.id, 'name': a.name, 'allowed': not archive_reason(runtime, a),
                        'reason': archive_reason(runtime, a)} for a in runtime.actors],
        'can_restore': not reason, 'restore_reason': reason,
    }


def validate_archive(entries, runtime, active_ids, topology, *, sim_time, tick, care_profile):
    """Validate dormant state on lightweight shells; never load another model."""
    from mochi.terrarium.population_persistence import (
        _apply_record_cognition, _restore_actor_record, _stage_brain, _validate_brain_identity)
    if not isinstance(entries, list):
        raise ValueError('Creature archive must be a list')
    parsed = {}
    primary = runtime.actors[0]
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('record'), dict):
            raise ValueError('Archived creature requires a record')
        record = entry['record']
        aid, name = record.get('id'), record.get('name')
        if not isinstance(aid, str) or not aid.strip() or aid.strip() != aid or aid in active_ids or aid in parsed:
            raise ValueError('Archived creature IDs must be nonempty, distinct and inactive')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Archived creature requires a name')
        when, at_tick = entry.get('archived_at_sim'), entry.get('archived_at_tick')
        if (isinstance(when, bool) or not isinstance(when, (float, int)) or not math.isfinite(when)
                or when < 0 or isinstance(at_tick, bool)
                or not isinstance(at_tick, int) or at_tick < 0):
            raise ValueError('Archive snapshot time and tick must be finite and nonnegative')
        if entry.get('care_profile') != care_profile:
            raise ValueError('Archived creature care profile differs from the habitat')
        if not isinstance(entry.get('life'), dict):
            raise ValueError('Archived creature requires life metadata')
        life = LifeRecord.from_dict(entry['life'])
        if not isinstance(record.get('cognition'), dict):
            raise ValueError('Archived creature requires cognition state')
        _validate_brain_identity(record['cognition'].get('brain', {}), primary.cognition.brain, aid)
        state, bank, brain = CreatureState(), EngramMemoryBank(capacity=50), _stage_brain(primary.cognition.brain)
        _restore_actor_record(record, state, bank, brain, topology)
        cognition = copy.copy(primary.cognition)
        cognition.brain = brain
        offset = record['cognition'].get('time_since_last_cognition')
        interval = record['cognition'].get('cognition_interval')
        if (isinstance(offset, bool) or not isinstance(offset, (float, int))
                or not math.isfinite(offset) or not 0 <= offset < runtime.interval
                or interval != runtime.interval):
            raise ValueError('Invalid archived cognition cadence')
        _apply_record_cognition(cognition, record, runtime.interval, offset)
        if state.rest_ticks > at_tick or (state.is_resting and (care_profile == 'legacy'
                or state.motor_mode != 'stopped' or state.motor_velocity.norm() > 0 or state.current_waypoints)):
            raise ValueError('Invalid archived body rest state')
        # Nonlethal energy exhaustion is per-creature archived state: it must be
        # cozy-v2, consistent with its counter, stopped, and never overlap rest.
        if state.is_exhausted and (not profile_has_energy_exhaustion(care_profile)
                                   or state.motor_mode != 'stopped'
                                   or state.motor_velocity.norm() > 0
                                   or state.current_waypoints
                                   or state.is_resting):
            raise ValueError('Invalid archived body exhaustion state')
        # Episode-local counter: an archived creature may carry more gated ticks
        # than the (possibly reset) world has. An active gate needs >= 1 tick.
        if state.is_exhausted and state.exhausted_ticks < 1:
            raise ValueError('Invalid archived body exhaustion counter')
        from mochi.terrarium.genetics import check_expressed_consistency
        check_expressed_consistency(life, cognition.appearance, vars(state.physiology))
        parsed[aid] = copy.deepcopy(entry)
    return parsed


def prepare_archive(runtime, actor_id):
    from mochi.terrarium.population_persistence import _serialize_actor_record
    actor = next((a for a in runtime.actors if a.id == actor_id), None)
    if actor is None:
        raise ValueError('Unknown active Mochling')
    reason = archive_reason(runtime, actor)
    if reason:
        raise ValueError(reason)
    staged = copy.copy(runtime)
    staged.archive = dict(runtime.archive)
    staged.archive[actor.id] = {
        'record': _serialize_actor_record(actor), 'life': actor.life.to_dict(),
        'archived_at_sim': runtime.habitat.sim_clock, 'archived_at_tick': runtime.habitat.tick,
        'care_profile': runtime.family.care_profile,
    }
    staged.actors = tuple(a for a in runtime.actors if a is not actor)
    return staged


def prepare_restore(runtime, actor_id, *, resetting=False):
    from mochi.terrarium.population_persistence import (
        PopulationSaveManager, _apply_record_cognition, _restore_actor_record)
    reason = restore_reason(runtime)
    if reason and not resetting:
        raise ValueError(reason)
    if actor_id not in runtime.archive:
        raise ValueError('Unknown archived Mochling')
    entry = runtime.archive[actor_id]
    actor = PopulationSaveManager._construct_actor(entry['record'], runtime, runtime.family.checkpoint_path)
    _restore_actor_record(entry['record'], actor.state, actor.cognition.memory_bank,
                          actor.cognition.brain, runtime.habitat.topology)
    _apply_record_cognition(actor.cognition, entry['record'], runtime.interval,
                           runtime.actors[0].cognition.time_since_last_cognition)
    object.__setattr__(actor, 'life', LifeRecord.from_dict(entry['life']))
    # Re-entry is an explicit world placement at the nest, not a learned action.
    actor.state.position = Vec2D(runtime.habitat.nest_pos.x, runtime.habitat.nest_pos.y)
    if runtime.habitat.topology is not None:
        actor.state.position = runtime.habitat.topology.settle_position(actor.state.position)
    runtime._stop_motor(actor.state)
    staged = copy.copy(runtime)
    staged.actors = runtime.actors + (actor,)
    staged._sync_memory_lab_channels()
    staged.archive = {key: value for key, value in runtime.archive.items() if key != actor_id}
    return staged


def save_collection(session, staged, seq):
    """Persist the resulting whole world before replacing any live actor owners."""
    import json
    from mochi.terrarium.population_persistence import PopulationSaveManager
    path = Path('saves/collections') / f'collection-{uuid.uuid4().hex}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = PopulationSaveManager.save_to_dict(
        staged, seed=session.seed, simulation_time=session.simulation_time,
        is_paused=session.is_paused, speed_multiplier=session.speed_multiplier,
        last_applied_player_seq=max(seq, session.last_applied_player_seq))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.collection-', suffix='.json', delete=False) as out:
            temporary = Path(out.name)
            json.dump(bundle, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(path)

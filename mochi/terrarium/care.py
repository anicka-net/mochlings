"""Explicit physical caretaker feeding, separate from neural actions and memory."""
from __future__ import annotations

import copy

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator
from mochi.core.physiology import BodyState
from mochi.terrarium.day_cycle import (
    CARE_EXPENSE_SCALES,
    CARE_PROFILES,
    EXHAUSTION_WARNING_ENERGY,
    REST_MINIMUM_TICKS,
    care_pacing,
    profile_has_energy_exhaustion,
)


def feeding_offer(habitat, creature, mochling_id, *, care_profile: str = 'legacy'):
    """Player-only affordance; never pass this view to a brain or encoder.

    The exhaustion row is authored physiology state (per-creature body gate), not
    controller inference. It exists so the care panel can explain why a body
    stopped and whether hand-feeding helps. `care_profile` decides whether this
    world HAS an exhaustion gate at all: under legacy/cozy-v1 a low-energy body
    keeps acting and receives no passive recovery, so those profiles must never
    promise exhaustion or a rescue.
    """
    exhaustion_gate = profile_has_energy_exhaustion(care_profile)
    pacing = care_pacing(care_profile)
    row = dict(mochling_id=mochling_id, can_feed=False, reason="", entity_id=None, cue="")
    row['rest'] = {
        'active': bool(creature.is_resting),
        'ticks': int(creature.rest_ticks),
        'minimum_ticks': REST_MINIMUM_TICKS,
        'source': 'physiology' if creature.is_resting else 'none',
    }
    exhausted = exhaustion_gate and bool(getattr(creature, 'is_exhausted', False))
    row['exhaustion'] = {
        'active': exhausted,
        'enabled': exhaustion_gate,
        'ticks': int(getattr(creature, 'exhausted_ticks', 0)) if exhaustion_gate else 0,
        # GROSS authored credit, before basal metabolism and WAIT costs. The net
        # gain is that value minus the ordinary expenses the same tick pays, so it
        # must never be presented to a player as "energy recovered per decision".
        'gross_recovery_energy_per_decision':
            pacing['exhaustion_recovery_energy'] if exhaustion_gate else 0.0,
        'exit_energy': pacing['exhaustion_exit_energy'] if exhaustion_gate else 0.0,
        'warning_energy': EXHAUSTION_WARNING_ENERGY if exhaustion_gate else 0.0,
        'source': 'physiology' if exhaustion_gate else 'none',
    }
    if creature.body_state.energy >= .95 and creature.body_state.hunger <= .05:
        row['reason'] = 'This Mochling is already full'
    elif creature.position.distance_to(habitat.caretaker_pos) > 1.5:
        row['reason'] = ('Exhausted \u2014 move the hand within 1.5m to hand-feed'
                         if exhausted else 'Move hand within 1.5m of the selected Mochling')
    else:
        candidates = [e for e in habitat.entities.values()
                      if e.affordances.is_edible and e.affordances.nutrition > 0
                      and e.position.distance_to(creature.position) <= habitat.reach_distance + e.radius
                      and e.position.distance_to(habitat.caretaker_pos) <= 1.5 + e.radius]
        if candidates:
            entity = min(candidates, key=lambda e: (e.position.distance_to(creature.position), e.id))
            row.update(can_feed=True, entity_id=entity.id,
                       cue=f'{entity.color.value} {entity.shape.value}')
            if exhausted:
                row['hint'] = 'Exhausted \u2014 hand-feed to help this Mochling recover'
        else:
            row['reason'] = ('Exhausted \u2014 place food within reach and hand'
                             if exhausted else
                             'Place food within reach of the selected Mochling and hand')
    if exhausted:
        # Plain player language, deliberately without a numeric rate: the authored
        # gross credit (0.0030) is not what a body actually gains once its own
        # metabolism and WAIT cost are paid, and the true net rate varies with the
        # creature's expressed physiology. Quoting the gross number here overstated
        # the visible recovery by roughly 2x.
        row['warning'] = ('Energy exhausted: the body cannot act and recovers slowly '
                          'on its own. Hand-feeding is faster.')
    elif exhaustion_gate and creature.body_state.energy <= EXHAUSTION_WARNING_ENERGY:
        row['warning'] = ('Energy critically low: at 0% this Mochling will become '
                          'exhausted and stop acting until it recovers or is fed.')
    return row


def care_view(habitat, actors, *, care_profile: str = 'legacy'):
    """Care panel snapshot; the profile names the world's authored pacing rules.

    The single-creature session keeps the default legacy profile; population
    sessions pass their runtime profile. The rest rows read the creatures'
    actual body-gate state (is_resting/rest_ticks); they add no controller
    inference of their own.
    """
    if care_profile not in CARE_PROFILES:
        raise ValueError(
            f'Unknown care profile {care_profile!r}; known profiles: {CARE_PROFILES}')
    return {'profile': {'name': care_profile,
                        'expense_scale': CARE_EXPENSE_SCALES[care_profile]},
            'actors': [feeding_offer(habitat, state, actor_id, care_profile=care_profile)
                       for actor_id, state in actors],
            'events': copy.deepcopy(habitat.care_events)}


def hand_feed(habitat, creature, mochling_id, entity_id, player_seq, *, regrow_at_origin,
              care_profile: str = 'legacy'):
    """Consume one real reachable resource without inventing a neural decision.

    No cognitive tick, action/context/memory write, reward or metabolic step is
    generated. The next ordinary observation includes the changed physical body.
    """
    offer = feeding_offer(habitat, creature, mochling_id, care_profile=care_profile)
    if not offer['can_feed']:
        return {'status': 'error', 'message': offer['reason']}
    target = habitat.entities.get(entity_id)
    if target is None:
        return {'status': 'error', 'message': 'Food is no longer available'}
    _, status, reason = ActionValidator.validate_and_clamp(
        Action(ActionVerb.EAT, entity_id), creature.position, habitat.entities,
        habitat.reach_distance, habitat.view_distance)
    if status != ActionStatus.SUCCESS or target.affordances.nutrition <= 0:
        return {'status': 'error', 'message': reason}
    if target.position.distance_to(habitat.caretaker_pos) > 1.5 + target.radius:
        return {'status': 'error', 'message': 'Food is outside hand contact range'}
    before = creature.body_state
    nutrition = target.affordances.nutrition
    after = BodyState(energy=before.energy + nutrition, hunger=before.hunger - nutrition * 1.5,
                      fatigue=before.fatigue, curiosity=before.curiosity)
    garden = getattr(habitat, 'garden', None)
    if garden is not None and entity_id in garden.plants:
        # A persistent plant keeps its entity, position and identity; hand-feeding takes
        # one portion and lets the garden own regrowth (no delete, no replenishment
        # queue). The nutrition is the portion actually harvested.
        harvested = garden.harvest(habitat, entity_id)
        if harvested is None:
            return {'status': 'error', 'message': 'That plant has no ripe fruit'}
        nutrition = harvested
        after = BodyState(energy=before.energy + nutrition,
                          hunger=before.hunger - nutrition * 1.5,
                          fatigue=before.fatigue, curiosity=before.curiosity)
    else:
        habitat.queue_replenishment(target, delay=4.0 if regrow_at_origin else 10.0,
                                    at_origin=regrow_at_origin)
        del habitat.entities[entity_id]
    if habitat.held_entity_id == entity_id:
        habitat.held_entity_id = None
    if habitat.pointed_entity_id == entity_id:
        habitat.pointed_entity_id = None
    creature.body_state = after
    # Receipt identity: care_seq is the habitat's monotonic hand-feed counter
    # (never reset by a world reset, unlike player_seq), so two feeds inside
    # one tick keep distinct receipts. neural_action/memory_written record
    # the L1a contract fact that a hand-feed runs no cognitive tick: no neural
    # decision was skipped-and-replaced and no engram was written.
    habitat.care_seq = int(getattr(habitat, 'care_seq', 0)) + 1
    event = dict(source='caretaker', kind='hand_feed', mochling_id=mochling_id,
                 entity_id=entity_id, tick=habitat.tick, sim_time=habitat.sim_clock,
                 nutrition=nutrition, body_before=before.to_dict(), body_after=after.to_dict(),
                 care_seq=habitat.care_seq, neural_action='none', memory_written=None,
                 player_seq=player_seq)
    habitat.care_events.append(event)
    del habitat.care_events[:-24]
    return {'status': 'ok', 'event': copy.deepcopy(event)}

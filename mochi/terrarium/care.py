"""Explicit physical caretaker feeding, separate from neural actions and memory."""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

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

# WS-5 heritable personality trait badges. Compact, honest, threshold-based
# labels read from the WS-1 personality loci (`mochi/terrarium/genetics.py`).
# A label appears only when the expressed factor meaningfully differs from the
# 1.0 baseline; the thresholds deliberately sit inside the authored locus band
# (0.85..1.15) so a near-baseline genome never earns a badge. The labels are
# presentation-only: no trait is a neural input, and none claims subjective
# experience (nothing says 'loving' or 'anxious').
TRAIT_FACTOR_LABELS = (
    # (locus, high threshold, high label, low threshold, low label)
    ('curiosity_drive', 1.05, 'Curious', 0.95, 'Reflective'),
    ('boldness', 1.05, 'Bold', 0.95, 'Cautious'),
    ('social_affinity', 1.05, 'Social', 0.95, 'Independent'),
)
TRAIT_BALANCED_LABEL = 'Balanced'


def derive_trait_labels(genome) -> List[str]:
    """Threshold-based personality labels from a real genome, or [] without one.

    Reads only the expressed factors of the WS-1 personality loci. A genome
    whose factors all sit near 1.0 yields ['Balanced']; a genome without
    lineage metadata (None, or a caller outside the population runtime) yields
    [] so the caller can omit the badges entirely instead of guessing.
    """
    if genome is None:
        return []
    labels: List[str] = []
    all_near_baseline = True
    for locus, high, high_label, low, low_label in TRAIT_FACTOR_LABELS:
        try:
            factor = float(genome.expressed_factor(locus))
        except (AttributeError, ValueError, KeyError):
            return []
        if factor >= high:
            labels.append(high_label)
            all_near_baseline = False
        elif factor <= low:
            labels.append(low_label)
            all_near_baseline = False
    if all_near_baseline:
        labels.append(TRAIT_BALANCED_LABEL)
    return labels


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


def build_actor_diagnostic(
    habitat,
    creature,
    mochling_id: str,
    *,
    care_profile: str = 'legacy',
    cognition=None,
    is_guiding: bool = False,
    family_reasons=None,
) -> dict:
    """Read-side, epistemically modest observed explanation for why a creature
    is not eating, not reaching the nest, or not ready to pair.

    Strictly player-only: reads recorded world entities, decision history, body
    state, and family readiness; never leaks into perception or neural inputs
    and never claims subjective intentions (never 'wanted', 'tried', etc.).
    """
    exhaustion_gate = profile_has_energy_exhaustion(care_profile)
    exhausted = exhaustion_gate and bool(getattr(creature, 'is_exhausted', False))
    resting = bool(getattr(creature, 'is_resting', False))
    body = creature.body_state
    reasons_list = [str(r) for r in (family_reasons or [])]

    history = getattr(cognition, 'decision_history', None) or []
    last_row = history[-1] if history else None
    proposed_verb = str(last_row.get('selected_verb') or '').lower() if last_row else ''
    proposed_target = last_row.get('target_id') if last_row else None
    last_status = str(last_row.get('action_status') or '') if last_row else ''
    executed = (last_row.get('executed_action') or {}) if last_row else {}
    executed_verb = str(executed.get('verb') or '').lower()

    view_dist = float(getattr(habitat, 'view_distance', 12.0))
    reach_dist = float(getattr(habitat, 'reach_distance', 1.0))
    visible_foods = [
        (e, creature.position.distance_to(e.position))
        for e in habitat.entities.values()
        if e.affordances.is_edible and e.affordances.nutrition > 0
        and creature.position.distance_to(e.position) <= view_dist
    ]
    visible_foods.sort(key=lambda item: (item[1], item[0].id))
    reachable_foods = [(e, d) for e, d in visible_foods if d <= reach_dist + e.radius]

    category = 'nominal'
    summary = ''

    # 1. Physical body gates (exhaustion / fatigue rest)
    if exhausted:
        category = 'physical_exhaustion'
        summary = (f"Physical exhaustion prevented execution "
                   f"({int(getattr(creature, 'exhausted_ticks', 0))} ticks recovering).")
    elif resting:
        category = 'physical_exhaustion'
        summary = (f"Fatigue rest reflex active "
                   f"({int(creature.rest_ticks)}/{REST_MINIMUM_TICKS} ticks WAIT).")
    # 2. Validator rejections (out of reach / inedible / blocked target)
    elif last_status == 'rejected_out_of_range' and proposed_verb == 'eat':
        category = 'food_out_of_reach'
        summary = (f"Proposed EAT on {proposed_target or 'target'}, outside "
                   f"{reach_dist:.1f}m reach.")
    elif last_status == 'rejected_not_edible' and proposed_verb == 'eat':
        category = 'food_inedible'
        summary = f"Proposed EAT on {proposed_target or 'target'}, which is inedible."
    elif last_status in ('rejected_unknown_target', 'rejected_out_of_range', 'already_at_target'):
        category = 'movement_blocked_or_incomplete'
        summary = (f"Last {proposed_verb.upper() or 'ACTION'} on "
                   f"{proposed_target or 'target'} was incomplete ({last_status}).")
    # 3. Guided nest movement in progress
    elif is_guiding and not habitat.is_in_nest(creature):
        category = 'movement_blocked_or_incomplete'
        summary = (f"Moving to nest via Call to Nest "
                   f"(motor: {creature.motor_mode}, energy {body.energy:.0%}).")
    # 4. Hunger / low energy without an executed meal on last tick
    elif (body.hunger >= 0.35 or body.energy <= 0.25) and not (
        executed_verb == 'eat' and last_status == 'success'
    ):
        if not visible_foods:
            category = 'no_food_perceived'
            summary = (f"Hunger {body.hunger:.0%}: no edible food is within "
                       f"{view_dist:.0f}m view.")
        elif reachable_foods:
            if proposed_verb and proposed_verb != 'eat':
                category = 'brain_proposed_other'
                summary = (f"Food is within reach ({reachable_foods[0][0].id}), "
                           f"but the brain proposed {proposed_verb.upper()} instead of EAT.")
        else:
            nearest_food, nearest_dist = visible_foods[0]
            if proposed_verb == 'approach' and proposed_target == nearest_food.id:
                category = 'movement_blocked_or_incomplete'
                summary = (f"Walking toward {nearest_food.id} ({nearest_dist:.1f}m); "
                           f"not yet within {reach_dist:.1f}m reach.")
            elif proposed_verb:
                category = 'brain_proposed_other'
                summary = (f"Food visible ({nearest_food.id}, {nearest_dist:.1f}m), "
                           f"but the brain proposed {proposed_verb.upper()} "
                           f"({proposed_target or 'none'}).")
    # 5. Movement in progress toward another target
    elif creature.motor_mode == 'walking':
        category = 'movement_blocked_or_incomplete'
        summary = f"Moving toward {creature.motor_target_id or 'target'}."
    # 6. Family prerequisites unmet (when caller passes family reasons)
    elif reasons_list:
        category = 'family_prereqs_unmet'
        summary = f"Family prerequisites unmet: {'; '.join(reasons_list)}."

    return {
        'category': category,
        'summary': summary,
        'food_perceived_count': len(visible_foods),
        'food_reachable_count': len(reachable_foods),
        'last_proposed_verb': proposed_verb or None,
        'last_proposed_target': proposed_target,
        'last_status': last_status or None,
        'family_reasons': reasons_list,
    }


def care_view(habitat, actors, *, care_profile: str = 'legacy', diagnostics_context=None,
              traits_by_actor: Optional[Dict[str, List[str]]] = None):
    """Care panel snapshot; the profile names the world's authored pacing rules.

    The single-creature session keeps the default legacy profile; population
    sessions pass their runtime profile. The rest rows read the creatures'
    actual body-gate state (is_resting/rest_ticks); they add no controller
    inference of their own.

    `traits_by_actor` (WS-5, additive) maps actor ids to genome-derived trait
    labels; when provided, each actor row carries a `traits` list. Callers
    without genome information omit the mapping and the rows keep their exact
    historical shape.
    """
    if care_profile not in CARE_PROFILES:
        raise ValueError(
            f'Unknown care profile {care_profile!r}; known profiles: {CARE_PROFILES}')
    diag_ctx = diagnostics_context or {}
    actor_rows = []
    for actor_id, state in actors:
        row = feeding_offer(habitat, state, actor_id, care_profile=care_profile)
        if traits_by_actor is not None and actor_id in traits_by_actor:
            row['traits'] = list(traits_by_actor[actor_id])
        if actor_id in diag_ctx:
            ctx = diag_ctx[actor_id] or {}
            row['diagnostic'] = build_actor_diagnostic(
                habitat, state, actor_id,
                care_profile=care_profile,
                cognition=ctx.get('cognition'),
                is_guiding=bool(ctx.get('is_guiding', False)),
                family_reasons=ctx.get('family_reasons'),
            )
        actor_rows.append(row)
    return {'profile': {'name': care_profile,
                        'expense_scale': CARE_EXPENSE_SCALES[care_profile]},
            'actors': actor_rows,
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

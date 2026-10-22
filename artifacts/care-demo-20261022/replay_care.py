"""Fixed saved-state engineering replay; no training or policy mutation.

Run with the repository's offline, two-thread CPU environment. The counterfactual
changes only the APPROACH verb mask on captured logits; pointer slots stay fixed.
It predicts one greedy choice, not a successful feeding trajectory.
"""
import json
from pathlib import Path

import torch
from mochi.brain.selection import apply_target_validity_mask
from mochi.actions.schema import ActionVerb
from mochi.terrarium.population_session import PopulationSession

ROOT = Path(__file__).resolve().parents[2]
SAVE = ROOT / 'artifacts/family-demo-20261022/newborn-family.json'


def replay(capture=False):
    session = PopulationSession(seed=42, count=2, habitat_profile='layered_habitat', family_demo=True)
    session.dispatch_command(dict(command='load_world', filepath=str(SAVE)))
    child = session.actors[-1]
    selector = child.cognition.brain.action_selector
    original = selector.select_action
    captured = []

    def observe_selection(**kwargs):
        if not captured:
            captured.append(kwargs)
        return original(**kwargs)

    if capture:
        selector.select_action = observe_selection
    records = []
    for _ in range(12):
        session.step(force_step=True)
        audit = session.runtime.last_step_audits[child.id]
        records.append({k: audit[k] for k in ('tick', 'proposed_action', 'executed_action')})
        records[-1].update(body_after=child.state.body_state.to_dict(),
                           nutrition=audit['outcome']['nutrition_gained'],
                           selection=audit['model_inputs']['selection_telemetry'],
                           slots=audit['model_inputs']['encoded_sensory_batch']['slot_to_entity_id'][0],
                           visible=audit['observation']['perceived_entities'])
    counterfactual = None
    if capture:
        cap = captured[0]
        logits = cap['verb_logits'][0].detach().cpu().clone()
        mask = records[0]['selection']['valid_verb_mask']
        for i, verb in enumerate(selector.verb_list):
            if not mask[verb.value]:
                logits[i] = -1e9
        baseline = selector.verb_list[int(logits.argmax())].value
        # A single selector policy intervention, using existing observable geometry.
        i = selector.verb_list.index(ActionVerb.APPROACH)
        assert any(e.distance > selector.contact_threshold for e in cap['observation'].perceived_entities)
        logits[i] = cap['verb_logits'][0, i].item()
        verb = selector.verb_list[int(logits.argmax())]
        target_logits = apply_target_validity_mask(
            verb, cap['target_logits'][0].detach().cpu(), cap['observation'],
            cap['slot_to_entity_id'], selector.contact_threshold, selector.reach_distance)
        target_logits[0] = -1e9
        target = cap['slot_to_entity_id'][int(target_logits.argmax()) - 1]
        counterfactual = dict(kind='captured-logit greedy prediction only', baseline_verb=baseline,
                              changed_only='allow APPROACH verb; retain original target-slot map and target mask',
                              verb=verb.value, target=target,
                              successful_feeding_established=False)
    return records, counterfactual


if __name__ == '__main__':
    first, control = replay(True)
    second, _ = replay()
    assert first == second, 'Saved-state replay diverged'
    print(json.dumps(dict(records=first, identical_replays=True, mask_counterfactual=control), indent=2))

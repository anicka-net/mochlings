"""Matched step-budget and learning-rate tests after training-wording correction."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/word-optimization-v2-plan-20261014.json')
ROOT = Path('runs/word-optimization-20261014-v2')


def load_continuation(plan, reset=False):
    brain = retention.TerrariumSession(checkpoint_path=plan['starting_candidate'], habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    payload = torch.load(plan['starting_candidate'], map_location='cpu', weights_only=True)
    assert torch.equal(brain.speech_utterance_conditioner.weight, payload['speech_utterance_conditioner']['weight'])
    retention.word_configure(brain, 'readout', plan['rates'])
    return brain


def restore_optimizer(optimizer, state, expected_step, expected_rate):
    assert len(state['param_groups']) == 1 and len(state['state']) == 1
    assert state['param_groups'][0]['lr'] == expected_rate
    value = next(iter(state['state'].values()))
    assert int(value['step']) == expected_step
    parameter = optimizer.param_groups[0]['params'][0]
    assert all(value[key].shape == parameter.shape for key in ['exp_avg', 'exp_avg_sq'])
    assert all(v.device.type == 'cpu' for v in value.values() if isinstance(v, torch.Tensor))
    optimizer.load_state_dict(state)


def prepare(plan):
    retention.prepare(plan)
    for name in ('rehearsal', 'contrast'):
        rows = original.rows(name)
        schedule = original.covering_schedule(history.groups(rows), plan['steps'], plan['batch_'+name], plan['extension_seed']+(name=='contrast'))
        write_json(ROOT/('extension-schedule.json' if name=='rehearsal' else 'extension-contrast-schedule.json'), schedule)
    files = list(json.loads((ROOT/'manifest.json').read_text())['sha256'])
    for arm in ['budget', 'rate']:
        parent = ROOT/arm; parent.mkdir(); child = parent/'anchored'; child.mkdir()
        for folder in (parent, child):
            for name in files:
                source = ('extension-'+name) if arm=='budget' and name in ['schedule.json', 'contrast-schedule.json'] else name
                (folder/name).symlink_to((ROOT/source).resolve())
            manifest = json.loads((ROOT/'manifest.json').read_text())
            manifest['sha256'] = {name: sha256_file(folder/name) for name in files}
            write_json(folder/'manifest.json', manifest)
    write_json(ROOT/'preparation.json', {'schedule_policy': 'Rate arm reuses exact corrected2048 schedule; budget arm uses new2048 covering extension.',
        'starting_candidate_sha256': sha256_file(Path(plan['starting_candidate'])),
        'starting_optimizer_sha256': sha256_file(Path(plan['starting_optimizer'])),
        'schedule_sha256': {arm: {name: sha256_file(ROOT/arm/name) for name in ['schedule.json', 'contrast-schedule.json']} for arm in ['budget', 'rate']}})


def train(plan, arm):
    root = ROOT/arm; initial_step = plan['starting_steps'] if arm=='budget' else 0
    optimizer_init = torch.optim.AdamW.__init__; loaded = False
    state = torch.load(plan['starting_optimizer'], map_location='cpu', weights_only=True) if arm=='budget' else None
    def initialize(optimizer, *args, **kwargs):
        nonlocal loaded
        optimizer_init(optimizer, *args, **kwargs)
        if arm=='budget':
            restore_optimizer(optimizer, state, initial_step, plan['rates']['speech_utterance_conditioner']); loaded = True
    active = dict(plan)
    if arm=='rate': active['rates'] = {**plan['rates'], 'speech_utterance_conditioner': plan['higher_rate']}
    else: active['wall_seconds_per_arm'] -= plan['starting_optimizer_seconds']
    with patch.object(retention, 'ROOT', root), patch.object(torch.optim.AdamW, '__init__', initialize):
        if arm=='budget':
            with patch.object(retention, 'preserved_loader', load_continuation): retention.train(active, 'anchored')
        else: retention.train(active, 'anchored')
    final = torch.load(root/'anchored/embedding/optimizer-final.pt', map_location='cpu', weights_only=True)
    actual_steps = [int(value['step']) for value in final['state'].values()]
    assert actual_steps == [initial_step+plan['steps']]
    assert loaded == (arm=='budget')
    write_json(root/'optimization-check.json', {'actual_initial_adamw_step': initial_step, 'actual_final_adamw_steps': actual_steps,
        'serialized_optimizer_restored': loaded, 'rate': active['rates']['speech_utterance_conditioner'],
        'new_response_presentations': plan['steps']*(plan['batch_rehearsal']+plan['batch_contrast']),
        'cumulative_response_presentations': (initial_step+plan['steps'])*(plan['batch_rehearsal']+plan['batch_contrast']),
        'checkpoint_weight_exact_at_continuation_boot': True if arm=='budget' else None,
        'starting_candidate_sha256': sha256_file(Path(plan['starting_candidate'])),
        'starting_optimizer_sha256': sha256_file(Path(plan['starting_optimizer']))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'train', 'control', 'baseline']); parser.add_argument('--arm', choices=['budget', 'rate'])
    args = parser.parse_args(); plan = json.loads(PLAN.read_text()); retention.check(plan)
    assert sha256_file(Path(__file__)) == plan['optimization_source_sha256']
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    with patch.object(retention, 'ROOT', ROOT), patch.object(retention, 'PLAN', PLAN), patch.object(original, 'ROOT', ROOT), patch.object(original, 'PLAN', PLAN):
        if args.operation=='prepare': prepare(plan)
        elif args.operation=='train':
            assert args.arm is not None; train(plan, args.arm)
        else:
            original.check(plan); out = ROOT/args.operation; out.mkdir(exist_ok=False)
            brain = retention.LOADER(plan) if args.operation=='baseline' else retention.TerrariumSession(checkpoint_path=plan['starting_candidate'], habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain, plan, out, 'embedding')


if __name__=='__main__': main()

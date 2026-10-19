"""Frozen development controls for the intent-contrast experiment; no promotion."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent, evaluate, metrics
from mochi.experiments.terrarium_dialogue_audit import replay_turn
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


TRAINED = {'speech_readout', 'speech_readout_conditioner',
           'speech_body_conditioner', 'speech_utterance_conditioner'}


def payload_parity(parent_path, candidate_path):
    parent = torch.load(parent_path, map_location='cpu', weights_only=True)
    child = torch.load(candidate_path, map_location='cpu', weights_only=True)
    assert parent.keys() == child.keys()
    checked = []

    def check(left, right, name):
        if isinstance(left, torch.Tensor):
            assert isinstance(right, torch.Tensor) and torch.equal(left, right), name
            checked.append(name)
        elif isinstance(left, dict):
            assert left.keys() == right.keys(), name
            for key in left:
                check(left[key], right[key], f'{name}.{key}')
        else:
            assert left == right, name

    for key in parent:
        if key not in TRAINED and key != 'metadata':
            check(parent[key], child[key], key)
    for key in ['enabled', 'use_text_query', 'use_care_body_features', 'use_care_body_categories']:
        check(parent['speech_readout'][key], child['speech_readout'][key], f'speech_readout.{key}')
    for key in ['0.weight', '0.bias']:
        check(parent['speech_body_conditioner'][key], child['speech_body_conditioner'][key], f'speech_body_conditioner.{key}')
    return {'exact': True, 'checked_tensor_count': len(checked), 'checked_tensor_names': checked,
            'parent_sha256': sha256_file(parent_path), 'candidate_sha256': sha256_file(candidate_path)}


def evaluate_controls(root, checkpoint, output):
    if output.exists():
        raise ValueError('Output exists; preserve earlier evidence')
    plan = json.loads((root / 'plan.json').read_text())
    controls_plan = json.loads((root / 'controls-plan.json').read_text())
    for name in ['first', 'warm']:
        assert sha256_file(root / f'{name}-controls.json') == controls_plan[f'{name}_controls_sha256']
    assert sha256_file(root / 'plan.json') == controls_plan['plan_sha256']
    dataset_plan = json.loads((root / 'data/plan.json').read_text())
    assert sha256_file(root / 'data/development.json') == dataset_plan['data_sha256']['development']
    episodes = json.loads((root / 'data/development.json').read_text())
    assert [ep['seed'] for ep in episodes] == plan['seeds']['development']
    original = json.loads(Path('runs/terrarium-dialogue-data-v5-20261010/development.json').read_text())
    torch.set_num_threads(2)
    session = TerrariumSession(checkpoint_path=checkpoint,
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    output.mkdir(parents=True)
    results = {'checkpoint_sha256': sha256_file(checkpoint)}
    for name, fixture in [('original', original), ('fresh', episodes),
                          ('first', json.loads((root / 'first-controls.json').read_text()))]:
        rows = evaluate(brain, fixture)
        write_json(output / f'{name}-transcripts.json', rows)
        results[name] = metrics(rows)
        if name == 'fresh':
            fresh = rows
        print(name, results[name], flush=True)
    warm = []
    familiar = []
    words = plan['phrases']['train']
    with torch.no_grad():
        for ep, transcript in zip(episodes, fresh, strict=True):
            replies = [t['generated'] for t in transcript['turns']]
            w = deepcopy(ep)
            turn = deepcopy(w['turns'][-1])
            turn.update(question='Hi!', target='Hi!', kind='greeting')
            w['turns'].append(turn)
            result = replay_turn(brain, w, 5, replies,
                observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)._asdict()
            warm.append({'seed': ep['seed'], **result, 'correct': equivalent(result['generated'], 'Hi!')})
            for index, turn in enumerate(ep['turns']):
                kind = 'ambiguous' if turn['kind'] == 'clarify' else turn['kind']
                result = replay_turn(brain, ep, index, replies[:index], words[kind][0],
                    observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)._asdict()
                familiar.append({'seed': ep['seed'], 'turn_index': index, 'kind': turn['kind'],
                                 'target': turn['target'], **result,
                                 'correct': equivalent(result['generated'], turn['target'])})
    write_json(output / 'warm-transcripts.json', warm)
    write_json(output / 'familiar-transcripts.json', familiar)
    results.update(warm_hi_correct=sum(r['correct'] for r in warm), warm_hi_total=len(warm),
                   familiar_correct=sum(r['correct'] for r in familiar), familiar_total=len(familiar),
                   familiar_by_kind={k: {'correct': sum(r['correct'] for r in familiar if r['kind'] == k),
                                        'total': sum(r['kind'] == k for r in familiar)}
                                     for k in sorted({r['kind'] for r in familiar})},
                   raw_language_losses=language_loss(brain), reserved_evaluated=False)
    write_json(output / 'results.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate_controls(args.root, args.checkpoint, args.output)


if __name__ == '__main__':
    main()

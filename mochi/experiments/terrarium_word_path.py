"""Conditional input-path diagnosis; researcher paraphrases are not runtime fixes."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn
from mochi.experiments.terrarium_repair import write_json
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def run(root, plan_path, output):
    plan = json.loads(plan_path.read_text())
    assert sha256_file(root / 'training/candidate.pt') == plan['checkpoint_sha256']
    assert sha256_file(root / 'data/development.json') == plan['fixture_sha256']
    assert sha256_file(root / 'training/transcripts.json') == plan['archive_sha256']
    assert sha256_file(Path(__file__)) == plan['source_sha256']
    if output.exists():
        raise ValueError('Output exists; preserve evidence')
    episodes = {e['seed']: e for e in json.loads((root / 'data/development.json').read_text())}
    archive = {e['seed']: e for e in json.loads((root / 'training/transcripts.json').read_text())}
    torch.set_num_threads(2)
    brain = TerrariumSession(checkpoint_path=root / 'training/candidate.pt',
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    output.mkdir(parents=True)
    rows = []
    with torch.no_grad():
        for case in plan['cases']:
            ep = episodes[case['seed']]
            index = case['turn_index']
            turn = ep['turns'][index]
            prior = [t['generated'] for t in archive[ep['seed']]['turns'][:index]]
            original = turn['question']
            familiar = plan['substitutions'][turn['kind']]
            case_rows = {}
            for arm in plan['arms']:
                text_question = familiar if arm in ['both_familiar', 'text_only'] else original
                feature_question = familiar if arm in ['both_familiar', 'features_only'] else original
                original_method = brain.speech_utterance_features
                trace = {}

                def features(samples):
                    assert len(samples) == 1 and samples[0]['question'] == text_question
                    modified = [{**samples[0], 'question': feature_question}]
                    vector = original_method(modified)
                    trace.update(feature_sha256=hashlib.sha256(vector.detach().cpu().numpy().tobytes()).hexdigest(),
                                 feature_shape=list(vector.shape), calls=trace.get('calls', 0) + 1)
                    return vector

                with patch.object(brain, 'speech_utterance_features', new=features):
                    result = replay_turn(brain, ep, index, prior, text_question,
                        observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)._asdict()
                assert trace['calls'] == 1
                row = {**case, **result, **trace, 'arm': arm, 'kind': turn['kind'],
                       'target': turn['target'], 'original_question': original,
                       'feature_question': feature_question,
                       'correct': equivalent(result['generated'], turn['target'])}
                if arm == 'original':
                    assert row['generated'] == archive[ep['seed']]['turns'][index]['generated']
                case_rows[arm] = row
                rows.append(row)
            assert case_rows['original']['input_token_ids'] == case_rows['features_only']['input_token_ids']
            assert case_rows['original']['feature_sha256'] == case_rows['text_only']['feature_sha256']
            assert case_rows['both_familiar']['input_token_ids'] == case_rows['text_only']['input_token_ids']
            assert case_rows['both_familiar']['feature_sha256'] == case_rows['features_only']['feature_sha256']
    write_json(output / 'rows.json', rows)
    summaries = {}
    for arm in plan['arms']:
        arm_rows = [r for r in rows if r['arm'] == arm]
        summaries[arm] = {'correct': sum(r['correct'] for r in arm_rows), 'total': len(arm_rows),
            'rescued_errors': sum(r['correct'] for r in arm_rows if r['population'] == 'error'),
            'harmed_controls': sum(not r['correct'] for r in arm_rows if r['population'] == 'positive')}
    assert sha256_file(root / 'training/candidate.pt') == plan['checkpoint_sha256']
    write_json(output / 'results.json', {'summaries': summaries, 'selection': plan['selection'],
        'checkpoint_sha256': plan['checkpoint_sha256'], 'baseline_archive_exact': True,
        'path_separation_assertions_passed': True, 'reserved_evaluated': False,
        'scope': 'conditional researcher-selected error/positive cases; mismatched text/feature controls; no layer localization or deployment claim'})
    print(summaries, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.plan, args.output)


if __name__ == '__main__':
    main()

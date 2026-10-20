"""Frozen description-specific wording diagnosis on consumed snapshots, CPU only."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn, strip_first_line
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN = Path('research/tasks/description-specificity-20261019.json')
ROOT = Path('runs/description-specificity-20261019')


def specific_questions(rows):
    counts = Counter(row['question'] for row in rows if row['kind'] == 'see'
                     and 'shape' in row['question'].lower()
                     and any(word in row['question'].lower() for word in ['color', 'colour']))
    selected = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:2]
    if len(selected) != 2:
        raise ValueError('Need two observed shape-and-colour questions')
    return selected


def description_cases(fixture):
    return [(5*i+j, ep, deepcopy(t)) for i, ep in enumerate(fixture)
            for j, t in enumerate(ep['turns']) if t['kind'] == 'see']


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    p = json.loads(PLAN.read_text())
    for name, expected in p['input_sha256'].items():
        assert sha256_file(Path(name)) == expected, name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    rows = [r for name in p['training_rows'] for r in json.loads(Path(name).read_text())]
    selected = specific_questions(rows)
    assert [list(value) for value in selected] == p['specific_selection']
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = description_cases(fixture)
    assert len(fixture) == 48 and len(cases) == 16
    assert [i for i, _, _ in cases] == p['flat_turns']
    archived = [json.loads(line) for line in Path(p['prior_attempts']).read_text().splitlines()]
    historical = {(r['arm'], r['flat_turn'], r['condition']): r
                  for r in archived if r['phase'] != 'repeat'}
    assert equivalent('A red circle.', 'A red circle.')
    assert not equivalent('invalid diagnostic reply', 'A red circle.')
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    records, receipts, originals = [], [], {}
    for phase in ['controls', 'specific', 'repeat']:
        for arm, checkpoint in p['heads'].items():
            brain = load_gated(json.loads(Path(p['training_plan']).read_text()), Path(checkpoint))
            assert not any(v.requires_grad for v in brain.parameters())
            assert brain.context.max_tokens == p['context_max_tokens']
            before = frozen_digest(brain)
            completed = []
            for flat, ep, turn in cases:
                conditions = {'original': turn['question'],
                              'familiar1': p['generic_selection'][0][0],
                              'familiar2': p['generic_selection'][1][0],
                              'specific1': selected[0][0], 'specific2': selected[1][0]}
                names = (list(conditions)[:3] if phase == 'controls' else
                         list(conditions)[3:] if phase == 'specific' else list(conditions))
                choices = [(name, conditions[name]) for name in names]
                for condition, question in choices:
                    assert time.perf_counter() - started < p['wall_seconds']
                    capture = {'raw': [], 'token_ids': [], 'first_inputs': None, 'memory': []}
                    generate = brain.generate_grounded_speech
                    logits = brain.speech_logits
                    project = brain.memory_projector.project_engrams
                    def speech(h, f, u=None):
                        assert u is not None and torch.count_nonzero(u[:, brain.d_model:]) == 0
                        if capture['first_inputs'] is None:
                            capture['first_inputs'] = {k: tensor_sha(v) for k, v in [('hidden', h), ('sensory', f), ('words', u)]}
                        value = logits(h, f, u)
                        decision = value.clone()
                        assert not bool(brain.speech_start_head.vocabulary_only)
                        ids = brain.speech_start_head.token_ids
                        if not capture['token_ids'] and bool((ids >= 0).all()):
                            decision[:, ids] += brain.speech_start_head(f[:, :4])
                        capture['token_ids'].append(int(decision.argmax(-1).item()))
                        return value
                    def generated(*args, **kwargs):
                        assert kwargs['current_question'] == question and kwargs['previous_question'] == ''
                        value = generate(*args, **kwargs)
                        capture['raw'].append(value)
                        return value
                    def projected(batch, *args, **kwargs):
                        assert len(batch) == 1
                        assert [v.to_dict() for v in batch[0]] == turn['memories']
                        emb, mask = project(batch, *args, **kwargs)
                        capture['memory'].append({'embedding': tensor_sha(emb), 'mask': tensor_sha(mask)})
                        return emb, mask
                    cold = {'seed': ep['seed'], 'family': ep['family'], 'turns': [turn]}
                    with patch.object(brain, 'speech_logits', speech), patch.object(brain, 'generate_grounded_speech', generated), patch.object(brain.memory_projector, 'project_engrams', projected), torch.no_grad():
                        result = replay_turn(brain, cold, 0, [], question,
                            observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)
                    row = {'phase': phase, 'arm': arm, 'flat_turn': flat, 'seed': ep['seed'],
                           'kind': turn['kind'], 'target': turn['target'], 'condition': condition,
                           **result._asdict(), 'capture': capture, 'correct': equivalent(result.generated, turn['target'])}
                    with (ROOT / 'attempts.jsonl').open('a') as out:
                        out.write(json.dumps(row) + '\n')
                    assert len(capture['raw']) == 1 and strip_first_line(capture['raw'][0]) == result.generated
                    tokens = capture['token_ids'][:]
                    if tokens and tokens[-1] == brain.tokenizer.eos_token_id:
                        tokens.pop()
                    assert brain.tokenizer.decode(tokens, skip_special_tokens=True).strip() == capture['raw'][0]
                    assert len(capture['token_ids']) <= 16 and result.previous_question == ''
                    assert result.input_token_ids == brain.tokenizer.encode(f'Caretaker: {question}\nMochi:', add_special_tokens=False)[-brain.context.max_tokens:]
                    assert len(capture['memory']) == bool(turn['memories'])
                    if phase == 'controls':
                        old = historical[arm, flat, condition]
                        assert all(row[k] == old[k] for k in [
                            'seed', 'kind', 'target', 'generated', 'correct',
                            'input_token_ids', 'current_question', 'previous_question', 'digest', 'capture'])
                        if condition == 'original':
                            originals[arm, flat] = row
                    control = originals[arm, flat]
                    assert capture['first_inputs']['sensory'] == control['capture']['first_inputs']['sensory']
                    assert capture['memory'] == control['capture']['memory']
                    if phase == 'repeat':
                        old = next(r for r in records if r['arm'] == arm and r['flat_turn'] == flat and r['condition'] == condition)
                        assert all(row[k] == old[k] for k in row if k not in ['phase', 'seconds'])
                    completed.append(row)
            assert before == frozen_digest(brain)
            receipts.append({'arm': arm, 'phase': phase, 'calls': len(completed), 'parameter_sha256': before, 'unchanged': True})
            records.extend(completed)
            print(phase, arm, 'calls', len(completed), 'correct', sum(r['correct'] for r in completed), flush=True)
            del brain
    assert len(records) == 320
    for name, expected in p['input_sha256'].items():
        assert sha256_file(Path(name)) == expected, name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    (ROOT / 'execution.json').write_text(json.dumps({'protocol_sha256': sha256_file(PLAN), 'calls': len(records),
        'seconds': time.perf_counter()-started, 'receipts': receipts, 'all_prior_controls_match': 96,
        'clean_repeats_exact': 160, 'input_and_reserved_hashes_unchanged': True}, indent=2)+'\n')


if __name__ == '__main__':
    main()

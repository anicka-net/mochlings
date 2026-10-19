"""Frozen full-cohort cold wording diagnosis on consumed snapshots, CPU only."""
from collections import Counter, defaultdict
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

PLAN = Path('research/tasks/cold-wording-replay-20261019.json')
ROOT = Path('runs/cold-wording-replay-20261019')


def familiar_questions(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row['kind']][row['question']] += 1
    selected = {kind: sorted(values.items(), key=lambda x: (-x[1], x[0]))[:2]
                for kind, values in sorted(counts.items())}
    if not selected or any(len(v) != 2 for v in selected.values()):
        raise ValueError('Each intent needs two observed training phrases')
    return selected


def cold_turn(turn):
    value = deepcopy(turn)
    if value['kind'] == 'why':
        value['target'] = 'Why what?'
    return value


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    p = json.loads(PLAN.read_text())
    for name, expected in p['input_sha256'].items():
        assert sha256_file(Path(name)) == expected, name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    rows = [r for name in p['training_rows'] for r in json.loads(Path(name).read_text())]
    selected = familiar_questions(rows)
    assert {k: [list(v) for v in values] for k, values in selected.items()} == p['selection_counts']
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = [(5*i+j, ep, cold_turn(t)) for i, ep in enumerate(fixture) for j, t in enumerate(ep['turns'])]
    assert len(fixture) == 48 and len(cases) == 240
    assert Counter(t['kind'] for _, _, t in cases) == p['kind_counts']
    archives = {a: json.loads(Path(name).read_text()) for a, name in p['archives'].items()}
    repeat = {next(i for i, _, t in cases if t['kind'] == kind) for kind in selected}
    assert len(repeat) == 11
    assert equivalent('Hi!', 'Hi!') and not equivalent('invalid diagnostic reply', 'Hi!')
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    records, receipts, originals = [], [], {}
    for phase in ['controls', 'familiar', 'repeat']:
        for arm, checkpoint in p['heads'].items():
            brain = load_gated(json.loads(Path(p['training_plan']).read_text()), Path(checkpoint))
            assert not any(v.requires_grad for v in brain.parameters())
            assert brain.context.max_tokens == p['context_max_tokens']
            before = frozen_digest(brain)
            completed = []
            for flat, ep, turn in cases:
                if phase == 'repeat' and flat not in repeat:
                    continue
                choices = [('original', turn['question'])] if phase != 'familiar' else []
                if phase != 'controls':
                    choices += [(f'familiar{n+1}', q) for n, (q, _) in enumerate(selected[turn['kind']])]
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
                        archived = archives[arm][flat]
                        assert archived['seed'] == ep['seed'] and archived['family'] == ep['family']
                        old = archived['turns'][0]
                        assert all(row[k] == old[k] for k in ['target', 'kind', 'generated', 'correct'])
                        assert old['question'] == question
                        originals[arm, flat] = row
                    else:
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
    assert len(records) == 1506
    for name, expected in p['input_sha256'].items():
        assert sha256_file(Path(name)) == expected, name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    (ROOT / 'execution.json').write_text(json.dumps({'protocol_sha256': sha256_file(PLAN), 'calls': len(records),
        'seconds': time.perf_counter()-started, 'receipts': receipts, 'all_original_controls_match': 480,
        'clean_repeats_exact': 66, 'input_and_reserved_hashes_unchanged': True}, indent=2)+'\n')


if __name__ == '__main__':
    main()

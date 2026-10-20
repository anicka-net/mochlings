"""Frozen familiar-question exchange test on newly constructed physical seeds."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_description_specificity import tensor_sha
from mochi.experiments.terrarium_dialogue import evaluate, equivalent
from mochi.experiments.terrarium_speech_adapter import frozen_digest

PLAN = Path('research/tasks/familiar-exchanges-20261019.json')
ROOT = Path('runs/familiar-exchanges-20261019')


def questions(fixture, selected, condition):
    result = deepcopy(fixture)
    if condition != 'original':
        rank = int(condition[-1])-1
        for episode in result:
            for turn in episode['turns']:
                turn['question'] = selected[turn['kind']][rank][0]
    return result


def main():
    p = json.loads(PLAN.read_text())
    for name, digest in p['input_sha256'].items():
        assert sha256_file(Path(name)) == digest, name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    consumed = json.loads(Path(p['consumed_fixture']).read_text())
    fresh = json.loads(Path(p['fresh_fixture']).read_text())
    assert [ep['seed'] for ep in fresh] == p['fresh_seeds']
    assert len(consumed) == 48 and len(fresh) == 24
    archives = {arm:json.loads(Path(path).read_text()) for arm,path in p['archives'].items()}
    assert equivalent('A red circle.', 'A red circle.') and not equivalent('bad reply','A red circle.')
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    start = time.perf_counter()
    receipts, records = [], []
    for phase in ['controls','fresh','repeat']:
        for arm, checkpoint in p['heads'].items():
            brain = load_gated(json.loads(Path(p['training_plan']).read_text()),Path(checkpoint))
            assert not any(v.requires_grad for v in brain.parameters())
            before = frozen_digest(brain)
            completed = 0
            fixture = consumed if phase == 'controls' else fresh if phase == 'fresh' else fresh[:3]
            for condition in (['original'] if phase == 'controls' else ['original','familiar1','familiar2']):
                episodes = questions(fixture,p['selected'],condition)
                schedule = [(ep,j,t) for ep in episodes for j,t in enumerate(ep['turns'])]
                captures = []
                generate, logits, project = brain.generate_grounded_speech, brain.speech_logits, brain.memory_projector.project_engrams
                current = None
                def speech(h,f,u=None):
                    assert current is not None and u is not None
                    if current['first_inputs'] is None:
                        current['first_inputs'] = {k:tensor_sha(v) for k,v in [('hidden',h),('sensory',f),('words',u)]}
                    value = logits(h,f,u)
                    decision = value.clone()
                    ids = brain.speech_start_head.token_ids
                    assert not bool(brain.speech_start_head.vocabulary_only)
                    if not current['token_ids'] and bool((ids >= 0).all()):
                        decision[:,ids] += brain.speech_start_head(f[:,:4])
                    current['token_ids'].append(int(decision.argmax(-1).item()))
                    return value
                def projected(batch,*args,**kwargs):
                    ep,j,t = schedule[len(captures)]
                    assert len(batch) == 1 and [m.to_dict() for m in batch[0]] == t['memories']
                    emb,mask = project(batch,*args,**kwargs)
                    current['memory'].append({'embedding':tensor_sha(emb),'mask':tensor_sha(mask)})
                    return emb,mask
                def generated(observation,*args,**kwargs):
                    nonlocal current
                    assert time.perf_counter()-start < p['wall_seconds']
                    ep,j,t = schedule[len(captures)]
                    q,prev = t['question'],episodes[len(captures)//5]['turns'][j-1]['question'] if j else ''
                    assert kwargs['current_question'] == q and kwargs['previous_question'] == prev
                    assert observation.to_dict() == t['observation']
                    assert [m.to_dict() for m in kwargs['explicit_memories']] == t['memories']
                    input_ids = list(brain.context.token_ids)
                    current = {'raw':[], 'token_ids':[], 'first_inputs':None, 'memory':[]}
                    raw = generate(observation,*args,**kwargs)
                    current['raw'].append(raw)
                    cleaned = raw.split('\n')[0].strip() or '...'
                    payload = {'observation':t['observation'],'memories':t['memories'],'input_token_ids':input_ids,
                               'current_question':q,'previous_question':prev}
                    row = {'phase':phase,'arm':arm,'condition':condition,'seed':ep['seed'],'turn':j,
                           'kind':t['kind'],'target':t['target'],'generated':cleaned,'correct':equivalent(cleaned,t['target']),
                           'current_question':q,'previous_question':prev,'input_token_ids':input_ids,
                           'digest':hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                           'capture':current}
                    with (ROOT/'attempts.jsonl').open('a') as output:
                        output.write(json.dumps(row)+'\n')
                    ids = current['token_ids'][:]
                    assert 1 <= len(ids) <= p['max_new_tokens']
                    if ids[-1] == brain.tokenizer.eos_token_id: ids.pop()
                    assert brain.tokenizer.decode(ids,skip_special_tokens=True).strip() == raw
                    if phase == 'controls':
                        old = archives[arm][len(captures)//5]
                        assert old['seed'] == ep['seed'] and old['family'] == ep['family']
                        assert all(row[k] == old['turns'][j][k] for k in ['generated','correct','target','kind'])
                        assert q == old['turns'][j]['question']
                    if phase == 'repeat':
                        old = next(r for r in records if r['phase']=='fresh' and all(r[k]==row[k] for k in ['arm','condition','seed','turn']))
                        assert all(row[k] == old[k] for k in row if k != 'phase')
                    captures.append(row)
                    return raw
                with patch.object(brain,'generate_grounded_speech',generated),patch.object(brain,'speech_logits',speech),patch.object(brain.memory_projector,'project_engrams',project),torch.no_grad():
                    output = evaluate(brain,episodes)
                assert len(captures) == len(episodes)*5
                (ROOT/f'{phase}-{arm}-{condition}.json').write_text(json.dumps(output,indent=2)+'\n')
                records.extend(captures)
                completed += len(captures)
                print(phase,arm,condition,'turns',sum(r['correct'] for r in captures),'/',len(captures),'exchanges',sum(ep['correct'] for ep in output),'/',len(output),flush=True)
            assert before == frozen_digest(brain)
            receipts.append({'arm':arm,'phase':phase,'calls':completed,'parameter_sha256':before,'unchanged':True})
            del brain
    assert len(records) == p['schedule']['total'] == 1290
    for name,digest in p['input_sha256'].items():
        assert sha256_file(Path(name)) == digest,name
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'calls':len(records),'seconds':time.perf_counter()-start,
        'protocol_sha256':sha256_file(PLAN),'receipts':receipts,'prior_parsed_controls':480,'clean_repeats':90},indent=2)+'\n')


if __name__ == '__main__':
    main()

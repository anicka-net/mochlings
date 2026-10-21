"""Independent drive-group assignment, selection, token and component audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from mochi.experiments.terrarium_dialogue import equivalent

PLAN=Path('research/tasks/why-drive-factorial-20261020.json')
ROOT=Path('runs/why-drive-factorial-20261020')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text());original=json.loads(Path(p['exchange_plan']).read_text())
    from mochi.brain.causal import MochiCausalBrain
    from mochi.perception.encoder import SensoryEncoder
    from mochi.perception.observation import Observation
    from mochi.experiments.terrarium_description_specificity import tensor_sha
    encoder=SensoryEncoder()
    class FeatureOwner:
        device='cpu'
    def feature_tensor(observation):
        return MochiCausalBrain.speech_features(FeatureOwner(),encoder.encode([Observation.from_dict(observation)]))
    tokenizer=AutoTokenizer.from_pretrained(original['ancestor'],local_files_only=True)
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    profile=json.loads(Path(p['support_profile']).read_text())
    selection=json.loads(Path(p['support_plan']).read_text())['selection'];pairs=[]
    for case in profile['cases']:
        candidates=[]
        for name,j in selection:
            r=sources[name][j];b=r['observation']['body_state']
            if (r['question'],r['previous_question'],r['target'],b['hunger']>=.35,b['fatigue']>=.85)==(case['question'],case['previous_question'],case['target'],*case['hungry_sleepy']):candidates.append((name,j))
        if candidates:
            name,j=min(candidates)
            pairs.append({k:case[k] for k in ['condition','seed','turn']}|{'source':name,'index':j})
    assert pairs==p['pairs'] and len(pairs)==23
    old={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in map(json.loads,Path(p['fresh_attempts']).read_text().splitlines()) if r['phase']=='fresh'}
    prior={(r['arm'],r['condition'],r['seed'],r['turn'],r['cell']):r for r in map(json.loads,Path(p['prior_attempts']).read_text().splitlines()) if r['phase']!='repeat'}
    fixtures={ep['seed']:ep for ep in json.loads(Path(original['fresh_fixture']).read_text())}
    rows=list(map(json.loads,(ROOT/'attempts.jsonl').read_text().splitlines()))
    def key(r):return (r['phase'],r['arm'],r['condition'],r['seed'],r['turn'],r['cell'])
    index={key(r):r for r in rows}
    expected=[(phase,arm,pair['condition'],pair['seed'],pair['turn'],cell) for phase in ['controls','mixed','repeat'] for arm in original['heads'] for pair in pairs for cell in (p['controls'] if phase=='controls' else p['mixed'] if phase=='mixed' else p['controls']+p['mixed'])]
    assert list(index)==expected and len(index)==len(rows)==736
    pair_index={(r['condition'],r['seed'],r['turn']):r for r in pairs}
    def check(r):
        pair=pair_index[r['condition'],r['seed'],r['turn']];source=sources[pair['source']][pair['index']]
        old_new=old[r['arm'],r['condition'],r['seed'],r['turn']]
        assert r['source']==pair['source'] and r['index']==pair['index'] and r['target']==source['target']
        assert r['used_seed']==r['seed']
        assert r['input_token_ids']==(source['text_ids'] if r['cell'][2]=='S' else old_new['input_token_ids'])
        capture=r['capture'];assert len(capture['raw'])==1 and capture['memory']==[]
        raw=capture['raw'][0];assert r['generated']==(raw.split('\n')[0].strip() or '...')
        assert r['correct']==equivalent(r['generated'],r['target'])
        ids=capture['token_ids'][:];assert 1<=len(ids)<=16
        if ids[-1]==tokenizer.eos_token_id:ids.pop()
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==raw
        if r['cell']=='NNN':assert all(r[k]==old_new[k] for k in ['generated','correct','capture','input_token_ids','target'])
        fixture=fixtures[r['seed']]['turns'][r['turn']]['observation']
        expected_observation=deepcopy(fixture)
        expected_observation['body_state']={
            field:(source['observation'] if r['cell'][0 if field in ('hunger','fatigue') else 1]=='S' else fixture)['body_state'][field]
            for field in ('energy','hunger','fatigue','curiosity')}
        assert r['observation']==expected_observation
        features=feature_tensor(expected_observation)
        assert capture['first_inputs']['sensory']==tensor_sha(features)
        assert r['component_hashes']=={'body':tensor_sha(features[:,:4]),'hunger_fatigue':tensor_sha(features[:,1:3]),'energy_curiosity':tensor_sha(features[:,[0,3]]),'other':tensor_sha(features[:,4:])}
        assert capture['first_inputs']['words']==old_new['capture']['first_inputs']['words']
        assert r['component_hashes']['other']==prior[r['arm'],r['condition'],r['seed'],r['turn'],'NNN']['component_hashes']['other']
        if r['phase']=='controls':
            reference=prior[r['arm'],r['condition'],r['seed'],r['turn'],p['prior_cells'][r['cell']]]
            assert all(r[k]==reference[k] for k in ['generated','correct','capture','input_token_ids','target','used_seed','observation'])
            assert all(r['component_hashes'][k]==reference['component_hashes'][k] for k in ['body','other'])
        if r['phase']=='repeat':
            repeated=index['controls' if r['cell'] in p['controls'] else 'mixed',*key(r)[1:]]
            assert all(r[k]==repeated[k] for k in r if k!='phase')
    for row in rows:check(row)
    for field in ['input_token_ids','used_seed','target','correct','capture','observation','energy_curiosity','component_hashes']:
        row=deepcopy(rows[0])
        if field=='input_token_ids':row[field].append(999)
        elif field=='used_seed':row[field]+=1
        elif field=='correct':row[field]=not row[field]
        elif field=='capture':row[field]['raw'][0]+=' tampered'
        elif field=='observation':row[field]['body_state']['hunger']+=0.01
        elif field=='energy_curiosity':row['observation']['body_state']['energy']+=0.01
        elif field=='component_hashes':row[field]['body']='tampered'
        else:row[field]+=' tampered'
        try:check(row)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    summary={}
    for arm in original['heads']:
        summary[arm]={'total':23,'correct':{},'paired_to_NN':{}}
        for cell in p['controls']+p['mixed']:
            chosen=[index['controls' if cell in p['controls'] else 'mixed',arm,pair['condition'],pair['seed'],pair['turn'],cell] for pair in pairs]
            base=[index['controls',arm,pair['condition'],pair['seed'],pair['turn'],'NNN'] for pair in pairs]
            summary[arm]['correct'][cell]=sum(r['correct'] for r in chosen)
            summary[arm]['paired_to_NN'][cell]={'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(base,chosen,strict=True)),
                'harms':sum(a['correct'] and not b['correct'] for a,b in zip(base,chosen,strict=True))}
    receipt=json.loads((ROOT/'execution.json').read_text())
    assert receipt['calls']==736 and receipt['exact_prior_controls']==184 and receipt['clean_repeats']==368
    assert receipt['protocol_sha256']==sha(PLAN) and receipt['seconds']<p['wall_seconds'] and len(receipt['receipts'])==6
    for arm in original['heads']:
        loads=[r for r in receipt['receipts'] if r['arm']==arm]
        assert [r['calls'] for r in loads]==[92,92,184] and all(r['unchanged'] for r in loads)
        assert len({r['parameter_sha256'] for r in loads})==1
    for name,digest in p['input_sha256'].items():assert sha(name)==digest,name
    assert sha(original['reserved_path'])==original['reserved_sha256']
    out=Path(__file__).parent
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps({'calls':736,'exact_prior_controls':184,'clean_repeats':368,'tamper_rejections':8,
        'raw_sha256':sha(ROOT/'attempts.jsonl'),'protocol_sha256':sha(PLAN),'source_and_reserved_hashes_match':True,
        'non_eos_calls':sum(r['capture']['token_ids'][-1]!=tokenizer.eos_token_id for r in rows)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

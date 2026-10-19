"""Matched cold action/outcome supervision versus warm repetition, CPU only."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_why_history_coverage as shared
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices
from mochi.experiments.terrarium_dialogue import PHRASES,make_episodes,evaluate,metrics
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/action-history-coverage-20261019.json')
ROOT=Path('runs/action-history-coverage-20261019')
RETAINED=['rehearsal','contrast','prior','why']
study=shared.study


def pair(row,tokenizer,max_tokens):
    """Only dialogue is removed; physical action evidence and answer stay fixed."""
    assert row['kind'] in ['tried','happened'] and row['previous_question']
    warm=deepcopy(row)
    span=study.question_span(row,tokenizer)
    if span is None or span[0]!=row['history_tokens'] or span[0]<=0:raise ValueError('Missing intact warm history')
    assert len(row['text_ids'])<=max_tokens
    cold=deepcopy(row);cold.update(previous_question='',history_tokens=0)
    cold['text_ids']=tokenizer.encode(f"Caretaker: {row['question']}\nMochi:",add_special_tokens=False)
    cold['text']=tokenizer.decode(cold['text_ids'],clean_up_tokenization_spaces=False)
    assert len(cold['text_ids'])<=max_tokens
    return cold,warm


def rows(name,arm=None):
    root=ROOT/arm if name=='added' else ROOT
    with patch.object(study.cal.history,'ROOT',root):return study.cal.history.load_rows(name)


def cache(name,arm=None):
    path=(ROOT/arm/'added-cache.pt') if name=='added' else ROOT/(f'embedding-{name}-cache.pt' if name in ['rehearsal','contrast'] else f'{name}-cache.pt')
    return torch.load(path,map_location='cpu',weights_only=True)


def prepare(p):
    assert set(p['development_phrases'])==set(PHRASES['development']), 'Fixture phrase-schema mismatch'
    ROOT.mkdir(exist_ok=False)
    for dest,source in p['links'].items():(ROOT/dest).symlink_to(Path(source).resolve())
    brain=study.gated.load_gated(p,Path(p['starting_candidate']))
    native=study.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    source=rows('rehearsal');groups=defaultdict(list)
    for i,r in enumerate(source):
        if r['kind'] not in ['tried','happened']:continue
        pair(r,brain.tokenizer,brain.context.max_tokens)
        b=r['observation'].body_state
        groups[(r['kind'],r['target'],b.hunger>=.35,b.fatigue>=.85)].append(i)
    assert len(groups)==24
    targets=sorted({g[:2] for g in groups});assert len(targets)==8
    added={arm:[] for arm in p['arms']};selection=[]
    for target in targets:
        strata=sorted(g for g in groups if g[:2]==target)
        assert 32%len(strata)==0
        for group in strata:
            indices=sorted(groups[group],key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{i}".encode()).digest())
            for draw in range(32//len(strata)):
                index=indices[draw%len(indices)];cold,warm=pair(source[index],brain.tokenizer,brain.context.max_tokens)
                selection.append({'source_index':index,'group':list(group),'draw':draw})
                added['control'].extend([deepcopy(warm),deepcopy(warm)])
                added['coverage'].extend([cold,warm])
    assert len(selection)==256 and all(len(v)==512 for v in added.values())
    preflight={}
    for arm,data in added.items():
        out=ROOT/arm;out.mkdir()
        write_json(out/'added-rows.json',[study.cal.history.serialize(r) for r in data])
        values=cache_rows(native,data);torch.save(values,out/'added-cache.pt')
        compressed,error=study.compress(native,values,brain.speech_readout.gated_token_ids)
        weights=torch.zeros(len(values['labels']),dtype=torch.float64)
        for pos in response_indices(brain,data,values['labels']):weights[pos]=1/(512*len(pos))
        compressed['weights']=weights;torch.save(compressed,out/'added-fit-inputs.pt')
        preflight[arm]={'cache_checks':study.cache_checks(brain,data,values),'raw_audit':study.cal.history.row_audit(data),
            'active_input_audit':study.cal.history.active_input_audit(brain,data),'normalizer_error':error,'weight_sum':float(weights.sum())}
        pred=shared.predictions(brain,values);torch.save(pred,out/'starting-predictions.pt')
        preflight[arm]['starting_correct']=sum(shared.status(brain,data,values,pred))
    for a,b in zip(added['control'],added['coverage'],strict=True):
        aa,bb=map(study.cal.history.serialize,[a,b])
        assert all(aa[k]==bb[k] for k in ['seed','observation','memories','target','kind','question'])
    protected=[];retention={}
    for name in RETAINED:
        data=rows(name);values=cache(name);pred=shared.predictions(brain,values)
        expected=torch.load(Path(p['starting_prediction_root'])/f'{name}-predictions.pt',map_location='cpu',weights_only=True)
        assert torch.equal(pred,expected)
        torch.save(pred,ROOT/f'reference-{name}-predictions.pt')
        flags=shared.status(brain,data,values,pred);assert sum(flags)==p['starting_fit'][name]
        mask=torch.zeros(len(pred),dtype=torch.bool)
        for good,pos in zip(flags,response_indices(brain,data,values['labels']),strict=True):
            if good:mask[pos]=True
        protected.append(mask);retention[name]={'correct':sum(flags),'protected_tokens':int(mask.sum())}
    mask=torch.cat(protected)
    original=torch.load(p['original_constraints'],map_location='cpu',weights_only=True)['protected']
    assert mask[:len(original)][original].all()
    torch.save({'protected':mask,'baseline_gold':torch.zeros(int(mask.sum()),dtype=torch.float64)},ROOT/'decision-constraints.pt')
    outside=[torch.load(p['reuse_outside_max'],map_location='cpu',weights_only=True)];peaks=[];lse=[]
    values=cache('why')
    with torch.no_grad():
        for i in range(0,len(values['labels']),128):
            s=native.speech_logits(*[values[k][i:i+128] for k in ['hidden','sensory','utterances']]).double()
            s[:,brain.speech_readout.gated_token_ids]=-torch.inf;peaks.append(s.max(1).values);lse.append(torch.logsumexp(s,1))
    assert torch.equal(torch.cat(lse),torch.load(ROOT/'why-fit-inputs.pt',map_location='cpu',weights_only=True)['outside'])
    torch.save(torch.cat(outside+[torch.cat(peaks)]),ROOT/'outside-max.pt')
    used=set(study.coverage.strings(PHRASES))
    for path in p['prior_phrase_plans']:used.update(study.coverage.strings(json.loads(Path(path).read_text())))
    fresh=list(study.coverage.strings(p['development_phrases']))
    assert len(fresh)==22==len(set(fresh)) and not set(fresh)&used
    phrases=deepcopy(PHRASES);phrases['development']=p['development_phrases']
    session=TerrariumSession(checkpoint_path=p['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(phrases):fixture=make_episodes(session,p['development_seeds'],'development')
    write_json(ROOT/'development.json',fixture);write_json(ROOT/'selection.json',selection)
    write_json(ROOT/'preflight.json',{'arms':preflight,'retention':retention,'protected_tokens':int(mask.sum()),
        'source_unique_rows':len({s['source_index'] for s in selection}),'strata_counts':{str(k):len(v) for k,v in groups.items()},
        'no_new_questions_or_physical_states_in_training':True,'fresh_phrase_count':22})
    write_json(ROOT/'manifest.json',{'sha256':{str(f.relative_to(ROOT)):sha256_file(f) for f in ROOT.rglob('*') if f.is_file()}})


def arrays(p,arm):
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    old={**old,'z':torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)}
    parts=[old]+[torch.load(ROOT/f'{n}-fit-inputs.pt',map_location='cpu',weights_only=True) for n in ['prior','why']]
    parts.append(torch.load(ROOT/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True))
    values={k:torch.cat([v[k] for v in parts]) for k in old}
    values['weights']=torch.cat([v['weights']*m for v,m in zip(parts,p['masses'],strict=True)])
    assert abs(float(values['weights'].sum())-1)<1e-12
    values['z']=values['z'].double()
    return values,sum(len(v['labels']) for v in parts[:3])


def gates(p,arm):
    out=ROOT/arm;base=study.gated.load_gated(p,Path(p['starting_candidate']));brain=study.gated.load_gated(p,out/'candidate.pt')
    frozen={k:v for k,v in base.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
    assert len(frozen)==131 and all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in frozen.items())
    assert len(study.gated.payload(p,out/'candidate.pt','learned'))==54
    fits,lost={},{}
    for name in RETAINED+['added']:
        data=rows(name,arm);values=cache(name,arm);pred=shared.predictions(brain,values);flags=shared.status(brain,data,values,pred)
        fits[name]={'correct':sum(flags),'total':len(flags)};torch.save(pred,out/f'{name}-predictions.pt')
        if name in RETAINED:
            ref=torch.load(ROOT/f'reference-{name}-predictions.pt',map_location='cpu',weights_only=True)
            good=shared.status(base,data,values,ref);lost[name]=[i for i,(a,b) in enumerate(zip(good,flags,strict=True)) if a and not b]
        elif arm=='coverage':
            fits['cold']={'correct':sum(flags[::2]),'total':256};fits['warm']={'correct':sum(flags[1::2]),'total':256}
    common=cache('added','coverage');common_rows=rows('added','coverage')
    common_pred=shared.predictions(brain,common);common_flags=shared.status(brain,common_rows,common,common_pred)
    fits['common_cold_probe']={'correct':sum(common_flags[::2]),'total':256}
    passed=not any(lost.values()) and all(fits[n]['correct']>=v for n,v in p['starting_fit'].items()) and fits['added']['correct']>=487
    if arm=='coverage':passed=passed and fits['cold']['correct']>=244 and fits['warm']['correct']>=244
    write_json(out/'training-fit-gate.json',{'fits':fits,'lost_starting_correct_rows':lost,'passed':passed})
    if not passed:write_json(out/'final-gate.json',{'passed':False,'reason':'training_fit'});return
    assert study.cal.language_loss(brain)==study.cal.language_loss(base)
    sample=rows('rehearsal')[:24];a=study.cal.original.validation.motor_outputs(brain,sample);b=study.cal.original.validation.motor_outputs(base,sample)
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    checks={n:study.cache_checks(brain,rows(n,arm),cache(n,arm)) for n in RETAINED+['added']}
    write_json(out/'invariant-gate.json',{'frozen_131_exact':True,'protected_payload':54,'raw_language_cases':28,'motor_cases':24,'cache_gradient_checks':checks})
    replay=evaluate(brain,json.loads(Path(p['original_fixture']).read_text()));write_json(out/'preflight-original-transcripts.json',replay)
    m=metrics(replay);write_json(out/'final-gate.json',{'passed':m['turn_rate']==m['episode_rate']==1,'original_metrics':m})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);parser.add_argument('--arm',choices=['control','coverage']);a=parser.parse_args()
    p=json.loads(PLAN.read_text())
    for f,h in p['experiment_input_sha256'].items():assert sha256_file(Path(f))==h,f
    assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    if a.operation=='prepare':prepare(p);return
    lock=json.loads(Path(p['fit_lock']).read_text())
    assert lock['protocol_sha256']==sha256_file(PLAN) and lock['manifest_sha256']==sha256_file(ROOT/'manifest.json')
    for f,h in json.loads((ROOT/'manifest.json').read_text())['sha256'].items():assert sha256_file(ROOT/f)==h,f
    if a.operation=='train':
        assert a.arm
        with patch.object(shared,'ROOT',ROOT),patch.object(shared,'PLAN',PLAN),patch.object(shared,'arrays',lambda pp,arm:arrays(pp,arm)):shared.train(p,a.arm)
    elif a.operation=='gates':assert a.arm;gates(p,a.arm)
    else:
        assert all(json.loads((ROOT/arm/'final-gate.json').read_text())['passed'] for arm in p['arms'])
        assert not any(ROOT.rglob('fresh-transcripts.json'))
        with patch.object(study.cal.original,'ROOT',ROOT),patch.object(study.cal.original.validation,'ROOT',ROOT):
            for arm in ['baseline']+p['arms']:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['starting_candidate']) if arm=='baseline' else out/'candidate.pt'
                study.cal.original.evaluate(study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()

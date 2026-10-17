"""Matched balanced Why wording expansion on the existing 9457-scalar head."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as core
from mochi.experiments.terrarium_exact_retention import exact_penalty
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_dialogue import PHRASES, make_episodes, evaluate, metrics
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN = Path('research/tasks/why-coverage-plan-20261017.json')
ROOT = Path('runs/why-coverage-20261017')
study = core.study


def pair(row, question, tokenizer, max_tokens):
    start, _ = study.question_span(row, tokenizer)
    warm = study.rephrase(row, question, tokenizer, max_tokens)
    if warm['history_tokens'] != start or warm['text_ids'][:start] != row['text_ids'][:start]:
        raise ValueError('Rephrasing would change preceding history')
    cold = deepcopy(warm)
    cold.update(previous_question='', history_tokens=0, target='Why what?')
    cold['text_ids'] = tokenizer.encode(f'Caretaker: {question}\nMochi:', add_special_tokens=False)
    cold['text'] = tokenizer.decode(cold['text_ids'], clean_up_tokenization_spaces=False)
    assert len(cold['text_ids']) <= max_tokens and warm['previous_question']
    assert warm['target'] != cold['target']
    return cold, warm


def rows(name, arm=None):
    if name in ['rehearsal','contrast','prior']:
        root, key = ROOT, name
    else:
        root, key = ROOT/arm, 'added'
    with patch.object(study.cal.history, 'ROOT', root):
        return study.cal.history.load_rows(key)


def cache(name, arm=None):
    path = ROOT/(f'embedding-{name}-cache.pt' if name in ['rehearsal','contrast'] else 'prior-cache.pt') if name!='why' else ROOT/arm/'added-cache.pt'
    return torch.load(path, map_location='cpu', weights_only=True)


def predictions(brain, values):
    with torch.no_grad():
        return torch.cat([brain.speech_logits(*[values[k][i:i+128] for k in ['hidden','sensory','utterances']]).argmax(-1)
                          for i in range(0,len(values['labels']),128)])


def status(brain, data, values, pred):
    return [torch.equal(pred[pos],values['labels'][pos]) for pos in response_indices(brain,data,values['labels'])]


def prepare(p):
    ROOT.mkdir(exist_ok=False)
    for name in ['rehearsal-rows.json','contrast-rows.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
        (ROOT/name).symlink_to((Path(p['old_root'])/name).resolve())
    for dest,source in [('prior-rows.json','added-rows.json'),('prior-cache.pt','added-cache.pt'),('prior-fit-inputs.pt','added-fit-inputs.pt')]:
        (ROOT/dest).symlink_to((Path(p['prior_root'])/source).resolve())
    used = set(study.coverage.strings(PHRASES))
    for path in p['prior_phrase_plans']: used.update(study.coverage.strings(json.loads(Path(path).read_text())))
    new = list(study.coverage.strings(p['why_questions']))
    fresh = list(study.coverage.strings(p['development_phrases']))
    assert len(new)==8==len(set(new)) and not set(new)&used
    assert len(fresh)==22==len(set(fresh)) and not set(fresh)&(used|set(new))
    brain = study.gated.load_gated(p,Path(p['starting_candidate']))
    native = study.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
    data = rows('contrast');lookup = {r['question']:r['kind'] for r in data}
    groups = defaultdict(list)
    for i,row in enumerate(data):
        kind = lookup.get(row['previous_question'])
        if row['kind']!='why' or kind not in ['hungry','sleepy','state','need'] or row['target']=='Why what?': continue
        span = study.question_span(row,brain.tokenizer)
        if span is None or study.question_span(row,brain.tokenizer,True) is None: continue
        if any(span[0]+len(brain.tokenizer.encode(f'Caretaker: {q}\nMochi:',add_special_tokens=False))>brain.context.max_tokens for q in p['why_questions']): continue
        body = row['observation'].body_state
        groups[(kind,body.hunger>=.35,body.fatigue>=.85)].append(i)
    assert len(groups)==16
    selected, additions = [], {arm:[] for arm in ['control','novel']}
    for group in sorted(groups):
        candidates = sorted(groups[group],key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{i}".encode()).digest())
        for draw in range(2):
            index = candidates[draw%len(candidates)]
            for question in p['why_questions']:
                selected.append({'source_index':index,'group':list(group),'new_question':question})
                additions['control'].extend(pair(data[index],data[index]['question'],brain.tokenizer,brain.context.max_tokens))
                additions['novel'].extend(pair(data[index],question,brain.tokenizer,brain.context.max_tokens))
    assert len(selected)==256 and all(len(v)==512 for v in additions.values())
    preflight = {}
    for arm, added in additions.items():
        out = ROOT/arm;out.mkdir()
        write_json(out/'added-rows.json',[study.cal.history.serialize(r) for r in added])
        values = cache_rows(native,added);torch.save(values,out/'added-cache.pt')
        compressed,error = study.compress(native,values,brain.speech_readout.gated_token_ids)
        weights = torch.zeros(len(values['labels']),dtype=torch.float64)
        for pos in response_indices(brain,added,values['labels']): weights[pos]=1/(512*len(pos))
        compressed['weights']=weights;torch.save(compressed,out/'added-fit-inputs.pt')
        checks = study.cache_checks(brain,added,values)
        raw = study.cal.history.row_audit(rows('rehearsal')+data+rows('prior')+added)
        active = study.cal.history.active_input_audit(brain,added)
        preflight[arm] = {'live_cache_checks':checks,'raw_input_audit':raw,'active_input_audit':active,
                          'full_denominator_max_error':error,'reply_balanced_weight_sum':float(weights.sum())}
    for a,b in zip(additions['control'],additions['novel'],strict=True):
        for key in ['seed','observation','memories','target','kind','previous_question','history_tokens']:
            assert study.cal.history.serialize(a)[key]==study.cal.history.serialize(b)[key]
    protected, expected = [], {}
    for name in ['rehearsal','contrast','prior']:
        values = cache(name);data_rows = rows(name)
        if name=='prior': pred = predictions(brain,values)
        else: pred = torch.load(Path(p['starting_prediction_root'])/f'{name}-predictions.pt',map_location='cpu',weights_only=True)
        torch.save(pred,ROOT/f'reference-{name}-predictions.pt')
        flags = status(brain,data_rows,values,pred)
        assert sum(flags)==p['starting_fit'][name]
        mask = torch.zeros(len(pred),dtype=torch.bool)
        for good,pos in zip(flags,response_indices(brain,data_rows,values['labels']),strict=True):
            if good: mask[pos]=True
        protected.append(mask);expected[name]={'correct_rows':sum(flags),'protected_tokens':int(mask.sum())}
    mask = torch.cat(protected)
    torch.save({'protected':mask,'baseline_gold':torch.zeros(int(mask.sum()),dtype=torch.float64)},ROOT/'decision-constraints.pt')
    outside = [torch.load(p['old_outside_max'],map_location='cpu',weights_only=True)]
    values = cache('prior');peaks=[];normalizers=[]
    with torch.no_grad():
        for i in range(0,len(values['labels']),128):
            scores = native.speech_logits(*[values[k][i:i+128] for k in ['hidden','sensory','utterances']]).double()
            scores[:,brain.speech_readout.gated_token_ids]=-torch.inf
            peaks.append(scores.max(1).values);normalizers.append(torch.logsumexp(scores,1))
    assert torch.equal(torch.cat(normalizers),torch.load(ROOT/'prior-fit-inputs.pt',map_location='cpu',weights_only=True)['outside'])
    outside.append(torch.cat(peaks));torch.save(torch.cat(outside),ROOT/'outside-max.pt')
    phrases=deepcopy(PHRASES);phrases['development']=p['development_phrases']
    session=TerrariumSession(checkpoint_path=p['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(phrases): fixture=make_episodes(session,p['development_seeds'],'development')
    write_json(ROOT/'development.json',fixture)
    write_json(ROOT/'selection.json',selected)
    write_json(ROOT/'preflight.json',{'arms':preflight,'source_unique_rows':len({v['source_index'] for v in selected}),
               'groups':{str(k):len(v) for k,v in groups.items()},'retention':expected,
               'protected_tokens':int(mask.sum()),'always_clarify_fit':{'cold':256,'warm':0,'all':256},
               'plan_sha256':sha256_file(PLAN),'same_physical_fields_history_and_targets_between_arms':True})
    files=[f for f in ROOT.rglob('*') if f.is_file()]
    write_json(ROOT/'manifest.json',{'sha256':{str(f.relative_to(ROOT)):sha256_file(f) for f in files}})


def arrays(p,arm):
    old=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)
    prior=torch.load(ROOT/'prior-fit-inputs.pt',map_location='cpu',weights_only=True)
    extra=torch.load(ROOT/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
    old={**old,'z':torch.load(p['old_gated_features'],map_location='cpu',weights_only=True)}
    values={k:torch.cat([old[k],prior[k],extra[k]]) for k in old}
    values['weights']=torch.cat([old['weights']*.81,prior['weights']*.09,extra['weights']*.1])
    assert abs(float(values['weights'].sum())-1)<1e-12
    values['z']=values['z'].double()
    return values,len(old['labels'])+len(prior['labels'])


def train(p,arm):
    outside=torch.load(ROOT/'outside-max.pt',map_location='cpu',weights_only=True)
    constraints=torch.load(ROOT/'decision-constraints.pt',map_location='cpu',weights_only=True)
    coefficient=p['mean_penalty_weight']/int(constraints['protected'].sum())
    def penalty(bank,correction,labels,mask,gold,margin):
        return exact_penalty(bank,correction,labels,mask,outside,margin)
    native=torch.optim.LBFGS;module=importlib.import_module('torch.optim.lbfgs');search=module._strong_wolfe
    def optimizer(*args,**kwargs):return native(*args,**{**kwargs,'tolerance_change':1e-14})
    def line_search(*args,**kwargs):return search(*args,**{**kwargs,'tolerance_change':1e-14})
    with patch.object(core,'ROOT',ROOT),patch.object(core,'PLAN',PLAN),patch.object(core,'arrays',lambda _:arrays(p,arm)),patch.object(core,'decision_penalty',penalty),patch.object(torch.optim,'LBFGS',optimizer),patch.object(module,'_strong_wolfe',line_search):
        core.train({**p,'baseline_candidate':p['starting_candidate'],'penalties':{arm:coefficient}},arm)


def gates(p,arm):
    out=ROOT/arm;brain=study.gated.load_gated(p,out/'candidate.pt');base=study.gated.load_gated(p,Path(p['starting_candidate']))
    frozen={k:v for k,v in base.named_parameters() if not k.startswith('speech_readout.body_gated_calibrator.')}
    assert len(frozen)==131 and all(torch.equal(v,dict(brain.named_parameters())[k]) for k,v in frozen.items())
    assert len(study.gated.payload(p,out/'candidate.pt','learned'))==54
    fits,lost={},{}
    for name in ['rehearsal','contrast','prior','why']:
        data=rows(name,arm);values=cache(name,arm);pred=predictions(brain,values);flags=status(brain,data,values,pred)
        fits[name]={'correct':sum(flags),'total':len(flags)}
        torch.save(pred,out/f'{name}-predictions.pt')
        if name!='why':
            ref=torch.load(ROOT/f'reference-{name}-predictions.pt',map_location='cpu',weights_only=True)
            old=status(base,data,values,ref);lost[name]=[i for i,(a,b) in enumerate(zip(old,flags,strict=True)) if a and not b]
        else:
            for condition in ['cold','warm']:
                chosen=[i for i,r in enumerate(data) if (r['previous_question']=='')==(condition=='cold')]
                assert len(chosen)==256
                fits[condition]={'correct':sum(flags[i] for i in chosen),'total':256}
    passed=not any(lost.values()) and all(fits[n]['correct']>=v for n,v in p['starting_fit'].items()) and fits['why']['correct']>=487 and fits['cold']['correct']>=244 and fits['warm']['correct']>=244
    write_json(out/'training-fit-gate.json',{'fits':fits,'lost_starting_correct_rows':lost,'passed':passed})
    if not passed:write_json(out/'final-gate.json',{'passed':False,'reason':'training_fit'});return
    assert study.cal.language_loss(brain)==study.cal.language_loss(base)
    sample=rows('rehearsal')[:24]
    a=study.cal.original.validation.motor_outputs(brain,sample);b=study.cal.original.validation.motor_outputs(base,sample)
    assert all(torch.equal(x,y) for aa,bb in zip(a,b,strict=True) for x,y in zip(aa,bb,strict=True))
    checks={name:study.cache_checks(brain,rows(name,arm),cache(name,arm)) for name in ['rehearsal','contrast','prior','why']}
    write_json(out/'invariant-gate.json',{'frozen_131_exact':True,'protected_payload':54,'raw_language_cases':28,'motor_cases':24,'cache_gradient_checks':checks})
    replay=evaluate(brain,json.loads(Path(p['original_fixture']).read_text()));write_json(out/'preflight-original-transcripts.json',replay)
    m=metrics(replay);write_json(out/'final-gate.json',{'passed':m['turn_rate']==m['episode_rate']==1,'original_metrics':m})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);parser.add_argument('--arm',choices=['control','novel']);a=parser.parse_args()
    p=json.loads(PLAN.read_text())
    for name,digest in p['experiment_input_sha256'].items():assert sha256_file(Path(name))==digest,name
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    if (ROOT/'manifest.json').exists():
        for name,digest in json.loads((ROOT/'manifest.json').read_text())['sha256'].items():assert sha256_file(ROOT/name)==digest,name
    if a.operation!='prepare':
        lock=json.loads(Path('research/tasks/why-coverage-fit-lock-20261017.json').read_text())
        assert lock['protocol_sha256']==sha256_file(PLAN) and lock['manifest_sha256']==sha256_file(ROOT/'manifest.json')
    if a.operation=='prepare':prepare(p)
    elif a.operation=='train':assert a.arm;train(p,a.arm)
    elif a.operation=='gates':assert a.arm;gates(p,a.arm)
    else:
        assert all(json.loads((ROOT/arm/'final-gate.json').read_text())['passed'] for arm in ['control','novel'])
        with patch.object(study.cal.original,'ROOT',ROOT),patch.object(study.cal.original.validation,'ROOT',ROOT):
            for arm in ['baseline','control','novel']:
                out=ROOT/arm;out.mkdir(exist_ok=True)
                path=Path(p['starting_candidate']) if arm=='baseline' else out/'candidate.pt'
                study.cal.original.evaluate(study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()

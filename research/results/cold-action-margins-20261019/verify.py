"""Reconstruct cached readout scores and audit common-prefix margin attribution."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.perception.observation import Observation
from mochi.memory.engram import Engram
from mochi.actions import ActionVerb
from dataclasses import replace

HERE = Path(__file__).parent
ROOT = Path('runs/cold-action-margins-20261019')
PLAN = Path('research/tasks/cold-action-margins-20261019.json')
p = json.loads(PLAN.read_text())
for f,h in p['input_sha256'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
assert hashlib.sha256(Path(p['reserved_path']).read_bytes()).hexdigest()==p['reserved_sha256']
torch.set_num_threads(2)
data = torch.load(ROOT/'measurements.pt',map_location='cpu',weights_only=True)
brain = load_gated(json.loads(Path(p['training_plan']).read_text()),Path(p['heads']['baseline']))
fixtures = json.loads(Path(p['fixture']).read_text())
cases = {5*i+j:t for i,ep in enumerate(fixtures) for j,t in enumerate(ep['turns']) if t['kind'] in ['tried','happened']}
assert Counter(t['kind'] for t in cases.values())=={'tried':16,'happened':16}
records = [json.loads(line) for line in (ROOT/'attempts.jsonl').read_text().splitlines()]
assert len(records)==72
assert len({(r['phase'],r['arm'],r['flat_turn']) for r in records})==72
expected_keys = {('controls',a,i) for a in p['heads'] for i in cases}|{('repeat',a,i) for a in p['heads'] for i in list(cases)[:4]}
assert {(r['phase'],r['arm'],r['flat_turn']) for r in records}==expected_keys
for arm in p['heads']:
    archive = {r['flat_turn']:r for r in json.loads(Path(p['archives'][arm]).read_text()) if r['cell']=='OO'}
    for row in [r for r in records if r['arm']==arm]:
        old = archive[row['flat_turn']]
        assert all(row[k]==old[k] for k in ['generated','correct','target','kind','input_token_ids','digest'])
        assert row['raw']==old['capture']['raw'][0]
        assert row['correct']==equivalent(row['generated'],row['target'])
        assert row['generated']==(row['raw'].split('\n')[0].strip() or '...')
        ids = row['token_ids'][:]
        if ids[-1]==brain.tokenizer.eos_token_id:ids.pop()
        assert brain.tokenizer.decode(ids,skip_special_tokens=True).strip()==row['raw']
        if row['phase']=='repeat':
            original = next(r for r in records if r['arm']==arm and r['phase']=='controls' and r['flat_turn']==row['flat_turn'])
            assert all(row[k]==original[k] for k in row if k not in ['seconds','phase'])
    assert sum(r['correct'] for r in records if r['arm']==arm and r['phase']=='controls')==({'baseline':25,'novel':19}[arm])
    payload = torch.load(p['heads'][arm],map_location='cpu',weights_only=True)['speech_readout']
    for name in ['weight','bias']:
        assert torch.equal(data['heads'][arm][name],payload['body_gated_calibrator.'+name])
    del payload
facts = json.loads((ROOT/'evidence.json').read_text())
recipe = {None:('Not yet.','I do not know yet.'),('eat','rejected_not_edible'):('I tried to eat it.','I could not eat it.'),
          ('push','success'):('I pushed it.','It moved.'),('eat','success'):('I ate it.','I feel less hungry.')}
alias_indices,distinct_memory_indices,delta_unavailable = [],[],[]
for i,t in cases.items():
    w = t['observation']['working_state'];key=(w['last_action'],w['last_outcome_status']) if w['last_action'] else None
    expected = recipe[key][0 if t['kind']=='tried' else 1]
    assert t['target']==facts[str(i)]['expected_target']==expected
    ws=Observation.from_dict(t['observation']).working_state
    assert facts[str(i)]['working_vector']==ws.to_vector()
    memories=[Engram.from_dict(m) for m in t['memories']]
    assert facts[str(i)]['memory_vectors']==[m.content.to_vector().tolist() for m in memories]
    if w['last_action'] is None:assert not memories
    if w['last_action']=='push':
        assert replace(ws,last_action=ActionVerb.EAT).to_vector()==ws.to_vector()
        alias_indices.append(i)
        assert len(memories)==1 and memories[0].content.action_verb=='push'
        assert memories[0].content.outcome_delta['displacement']>0
        assert not torch.equal(replace(memories[0].content,action_verb='eat').to_vector(),memories[0].content.to_vector())
        distinct_memory_indices.append(i)
    if w['last_action']=='eat' and w['last_outcome_status']=='success' and not memories:delta_unavailable.append(i)
    for arm in p['heads']:
        row=next(r for r in records if r['arm']==arm and r['flat_turn']==i and r['phase']=='controls')
        assert len(row['memory_capture'])==bool(memories)
        if memories:assert row['memory_capture'][0]['vectors']==facts[str(i)]['memory_vectors']
assert delta_unavailable==[113,114,173,174]
ids = brain.speech_readout.gated_token_ids
why = [int(t) for t in ids if brain.tokenizer.decode([int(t)]).strip().lower()=='why']
assert len(why)==1
why=why[0]
positions = {int(t):i for i,t in enumerate(ids)}
heads = data['heads']


def validate_probe(v):
    h,f,u=[v[k] for k in ['h','f','u']]
    body = brain.speech_body_conditioner[2](brain.speech_body_features(f[:,:4]))
    condition = brain.speech_readout_conditioner(f)+body+brain.speech_utterance_conditioner(u)
    z=brain.speech_readout[1](brain.speech_readout[0](h)+condition)
    native=brain.model.get_output_embeddings()(h+brain.speech_readout[2](z))
    sign=2*((f[:,1:3]*brain.speech_readout.gate_weight+brain.speech_readout.gate_bias)>=0).to(z.dtype)-1
    x=torch.cat([z,z*sign[:,0,None],z*sign[:,1,None]],-1)
    assert torch.equal(z,v['z']) and torch.equal(x,v['x']) and torch.equal(native,v['native'])
    bonus=torch.zeros_like(native)
    starts=brain.speech_start_head.token_ids
    if v['step']==0 and bool((starts>=0).all()):bonus[:,starts] += brain.speech_start_head(f[:,:4])
    assert torch.equal(bonus,v['bonus'])
    for arm,head in heads.items():
        corr=F.linear(x,head['weight'],head['bias'])
        assert torch.equal(corr,v['corrections'][arm])
        assert torch.equal(native.index_add(-1,ids,corr)+bonus,v['actual'][arm])
        assert int(v['actual'][arm].argmax())==data['traces'][arm,v['flat_turn']][v['step']]['token_id']
    return True


def pair(v,positive,negative):
    """Pairwise positive-minus-negative change, with double-precision block audit."""
    def row(arm,t):
        if t in positions:
            k=positions[t];return heads[arm]['weight'][k].double(),float(heads[arm]['bias'][k])
        return torch.zeros(192,dtype=torch.float64),0.0
    terms={}
    for arm in heads:
        wp,bp=row(arm,positive);wn,bn=row(arm,negative)
        terms[arm]=(wp-wn,bp-bn)
    dw=terms['novel'][0]-terms['baseline'][0];db=terms['novel'][1]-terms['baseline'][1]
    x=v['x'][0].double()
    parts={'bias':db,**{name:float(torch.dot(dw[j:j+64],x[j:j+64])) for name,j in [('z',0),('hunger_gated_z',64),('fatigue_gated_z',128)]}}
    margins={arm:float(value[0,positive]-value[0,negative]) for arm,value in v['actual'].items()}
    delta=margins['novel']-margins['baseline'];residual=delta-sum(parts.values())
    assert abs(residual)<p['arithmetic_tolerance']
    return {'positive_id':positive,'positive_text':brain.tokenizer.decode([positive]),'negative_id':negative,
            'negative_text':brain.tokenizer.decode([negative]),'native_margin':float((v['native']+v['bonus'])[0,positive]-(v['native']+v['bonus'])[0,negative]),
            'margins':margins,'change':delta,'change_parts':parts,'float32_residual':residual}


def winner(value):
    top=torch.topk(value[0],2);return {'id':int(top.indices[0]),'text':brain.tokenizer.decode([int(top.indices[0])]),
                                      'gap':float(top.values[0]-top.values[1]),'stable':float(top.values[0]-top.values[1])>p['arithmetic_tolerance']}


summary=[]
with torch.no_grad():
    expected=set()
    for i in cases:
        a,b=[data['traces'][arm,i] for arm in ['baseline','novel']]
        divergence=next((j for j in range(min(len(a),len(b))) if a[j]['token_id']!=b[j]['token_id']),None)
        if divergence is None:assert [f['token_id'] for f in a]==[f['token_id'] for f in b]
        for j in range(divergence+1 if divergence is not None else len(a)):
            for k in ['h','f','u']:assert torch.equal(a[j][k],b[j][k])
        expected |= {(i,j) for j in {0,divergence}-{None}}
    assert {(v['flat_turn'],v['step']) for v in data['probes']}==expected and len(data['probes'])==len(expected)
    for v in data['probes']:
        validate_probe(v)
        a,b=[winner(v['actual'][arm]) for arm in ['baseline','novel']]
        native=v['native']+v['bonus']
        bias_only=v['native'].index_add(-1,ids,F.linear(v['x'],heads['baseline']['weight'],heads['novel']['bias']))+v['bonus']
        weight_only=v['native'].index_add(-1,ids,F.linear(v['x'],heads['novel']['weight'],heads['baseline']['bias']))+v['bonus']
        item={'flat_turn':v['flat_turn'],'step':v['step'],'baseline':a,'novel':b,'native':winner(native),
              'bias_only':winner(bias_only),'weight_only':winner(weight_only),
              'winner_pair':pair(v,b['id'],a['id']) if a['id']!=b['id'] else None}
        if v['step']==0:
            nonwhy=v['actual']['baseline'].clone();nonwhy[:,why]=-float('inf');rival=int(nonwhy.argmax())
            item['why_vs_fixed_baseline_nonwhy']=pair(v,why,rival)
            item['why_margin_vs_best_other']={}
            for name,value in {'native':native,**v['actual']}.items():
                other=value.clone();other[:,why]=-float('inf')
                item['why_margin_vs_best_other'][name]=float(value[0,why]-other.max())
        summary.append(item)
    corrupt=copy.deepcopy(data['probes'][0]);corrupt['actual']['novel'][0,why] += 1
    try:validate_probe(corrupt)
    except AssertionError:pass
    else:raise AssertionError('Corrupt score accepted')
execution=json.loads((ROOT/'execution.json').read_text())
assert execution['calls']==72 and execution['probe_rows']==len(summary) and execution['seconds']<=p['wall_seconds']
assert execution['protocol_sha256']==hashlib.sha256(PLAN.read_bytes()).hexdigest()
assert all(r['unchanged'] for r in execution['parameter_receipts'])
assert len(execution['parameter_receipts'])==4
for arm in heads:assert len({r['parameter_sha256'] for r in execution['parameter_receipts'] if r['arm']==arm})==1
first=[r for r in summary if r['step']==0]
regression_ids=[69,99,128,129,159,188]
regressions=[r for r in summary if r['flat_turn'] in regression_ids and r['winner_pair'] is not None]
assert len(regressions)==6
output={'all72_calls_accounted_for':True,'all64_original_controls_exact':True,'all8_clean_repeats_exact':True,
        'cached_readout_reconstruction_exact':True,'all_common_prefix_inputs_exact':True,'corrupted_score_rejected':True,
        'all32_target_recipes_match_working_state':True,'eating_delta_unavailable_indices':delta_unavailable,
        'push_eat_working_vector_alias_indices':alias_indices,'memory_vectors_disambiguate_push_indices':distinct_memory_indices,
        'first_token_why_winner_counts':{arm:sum(r[arm]['id']==why for r in first) for arm in ['native','baseline','novel','bias_only','weight_only']},
        'six_regressions':regressions,'all_probes':summary,
        'scope':'Consumed32 cold OO cases; cached common-prefix single-token scores/counterfactuals. No decoded counterfactual replies, newheldout, global feature localization, runtime fix or promotion.'}
(HERE/'recount.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({k:v for k,v in output.items() if k not in ['all_probes','six_regressions']},indent=2))

"""Capture original cold traces and decompose paired common-prefix decisions."""
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated, features
from mochi.experiments.terrarium_logit_calibration import latent
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn, strip_first_line
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN = Path('research/tasks/cold-action-margins-20261019.json')
ROOT = Path('runs/cold-action-margins-20261019')


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def evidence(turn):
    """Recount supervision from experienced facts, never hidden affordance fields."""
    w = turn['observation']['working_state']
    memories = turn['memories']
    action,status = w['last_action'],w['last_outcome_status']
    if action is None:
        assert status is None and memories==[]
        tried,happened = 'Not yet.','I do not know yet.'
    else:
        assert len(memories) in [0,1]
        if memories:
            m = memories[0]['content']
            assert m['action_verb']==action and m['outcome_delta']['status']==status
            cue_id = turn['observation']['caretaker']['pointed_entity_id']
            cue = next((e for e in turn['observation']['perceived_entities'] if e['id']==cue_id),None)
            assert m['target_id']==cue_id
            if cue is not None:
                assert (w['last_target_shape'],w['last_target_color'])==(cue['shape'],cue['color'])
            else:
                assert (action,status)==('eat','success')  # Consumed targets leave perception.
            from mochi.core.entities import ShapeType,ColorType
            observed = [float(x.value==w['last_target_shape']) for x in ShapeType]+[float(x.value==w['last_target_color']) for x in ColorType]
            assert m['perceptual_features'][:8]==observed
        else:
            assert (action,status)==('eat','success')
        if (action,status)==('push','success'):
            assert memories and m['outcome_delta']['displacement']>0
            tried,happened = 'I pushed it.','It moved.'
        elif (action,status)==('eat','rejected_not_edible'):
            assert memories
            tried,happened = 'I tried to eat it.','I could not eat it.'
        else:
            assert (action,status)==('eat','success')
            if memories: assert m['outcome_delta']['delta_hunger']<0
            tried,happened = 'I ate it.','I feel less hungry.'
    expected = tried if turn['kind']=='tried' else happened
    assert turn['target']==expected
    return {'last_action':action,'last_outcome_status':status,'memory_count':len(memories),
            'expected_target':expected,'eating_delta_unavailable':action=='eat' and status=='success' and not memories,'working_vector':Observation.from_dict(turn['observation']).working_state.to_vector(),
            'memory_vectors':[Engram.from_dict(m).content.to_vector().tolist() for m in memories]}


def start_bonus(brain,f,step,size):
    value = torch.zeros((1,size),dtype=f.dtype)
    assert not bool(brain.speech_start_head.vocabulary_only)
    ids = brain.speech_start_head.token_ids
    if step==0 and bool((ids>=0).all()):
        value[:,ids] += brain.speech_start_head(f[:,:4])
    return value


def main():
    p = json.loads(PLAN.read_text())
    for name,h in p['input_sha256'].items(): assert sha256_file(Path(name))==h,name
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    training = json.loads(Path(p['training_plan']).read_text())
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = {5*i+j:(ep,t) for i,ep in enumerate(fixture) for j,t in enumerate(ep['turns']) if t['kind'] in ['tried','happened']}
    assert len(cases)==32
    facts = {i:evidence(t) for i,(ep,t) in cases.items()}
    (ROOT/'evidence.json').write_text(json.dumps(facts,indent=2)+'\n')
    archives = {a:{r['flat_turn']:r for r in json.loads(Path(path).read_text()) if r['cell']=='OO'} for a,path in p['archives'].items()}
    records,traces,receipts = [],{},[]

    def replay(brain,arm,i,phase):
        assert time.perf_counter()-started<p['wall_seconds']
        ep,turn = cases[i]
        frames,raw,memory_capture = [],[],[]
        native_logits,native_generate = brain.speech_logits,brain.generate_grounded_speech
        native_project = brain.memory_projector.project_engrams
        def logits(h,f,u=None):
            value = native_logits(h,f,u)
            decision = value+start_bonus(brain,f,len(frames),value.shape[-1])
            frames.append({'h':h.detach().clone(),'f':f.detach().clone(),'u':u.detach().clone(),
                           'token_id':int(decision.argmax(-1).item())})
            return value
        def generate(*args,**kwargs):
            assert kwargs['current_question']==turn['question'] and kwargs['previous_question']==''
            value = native_generate(*args,**kwargs);raw.append(value);return value
        def project(batch,*args,**kwargs):
            assert len(batch)==1
            vectors = [e.content.to_vector().tolist() for e in batch[0]]
            assert vectors==facts[i]['memory_vectors']
            embeds,mask = native_project(batch,*args,**kwargs)
            assert int(mask.sum())==len(vectors)
            memory_capture.append({'vectors':vectors,'embeds_sha256':tensor_sha(embeds),'mask_sha256':tensor_sha(mask)})
            return embeds,mask
        cold = {'seed':ep['seed'],'family':ep['family'],'turns':[turn]}
        with patch.object(brain,'speech_logits',logits),patch.object(brain,'generate_grounded_speech',generate),patch.object(brain.memory_projector,'project_engrams',project),torch.no_grad():
            result = replay_turn(brain,cold,0,[],observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)
        row = {'arm':arm,'phase':phase,'flat_turn':i,'target':turn['target'],'kind':turn['kind'],
               'raw':raw[0],'correct':equivalent(result.generated,turn['target']),**result._asdict(),
               'token_ids':[f['token_id'] for f in frames],'frame_sha256':[{k:tensor_sha(f[k]) for k in ['h','f','u']} for f in frames],
               'memory_capture':memory_capture}
        with (ROOT/'attempts.jsonl').open('a') as log:log.write(json.dumps(row)+'\n')
        assert len(raw)==1 and row['generated']==strip_first_line(raw[0])
        previous = archives[arm][i]
        assert all(row[k]==previous[k] for k in ['generated','correct','input_token_ids','digest','target','kind'])
        assert raw[0]==previous['capture']['raw'][0]
        for new,old in [('h','first_hidden'),('f','sensory'),('u','words')]:
            assert tensor_sha(frames[0][new])==previous['capture'][old][0]
        tokens = row['token_ids'][:]
        if tokens[-1]==brain.tokenizer.eos_token_id:tokens.pop()
        assert brain.tokenizer.decode(tokens,skip_special_tokens=True).strip()==raw[0]
        ids = brain.tokenizer.encode(f"Caretaker: {turn['question']}\nMochi:",add_special_tokens=False)[-brain.context.max_tokens:]
        assert row['input_token_ids']==ids
        assert len(memory_capture)==bool(turn['memories'])
        for frame in frames:
            assert frame['f'][0,-21:].tolist()==facts[i]['working_vector']
            assert torch.count_nonzero(frame['u'][:,brain.d_model:])==0
        return row,frames

    brains = {}
    for arm,path in p['heads'].items():
        brain = load_gated(training,Path(path));brains[arm]=brain
        assert not any(t.requires_grad for t in brain.parameters())
        before = frozen_digest(brain)
        for i in cases:
            row,frames = replay(brain,arm,i,'controls');records.append(row);traces[arm,i]=frames
        assert before==frozen_digest(brain)
        receipts.append({'arm':arm,'phase':'controls','parameter_sha256':before,'unchanged':True})
        print(arm,'controls32',sum(r['correct'] for r in records if r['arm']==arm),flush=True)
    for arm,path in p['heads'].items():
        brain = load_gated(training,Path(path));before=frozen_digest(brain)
        for i in list(cases)[:p['repeat_cases']]:
            row,frames = replay(brain,arm,i,'repeat')
            old = next(r for r in records if r['arm']==arm and r['flat_turn']==i)
            assert all(row[k]==old[k] for k in row if k not in ['phase','seconds'])
            records.append(row)
        assert before==frozen_digest(brain)
        receipts.append({'arm':arm,'phase':'repeat','parameter_sha256':before,'unchanged':True})
        del brain
    baseline,novel = brains['baseline'],brains['novel']
    a,b = baseline.state_dict(),novel.state_dict()
    assert a.keys()==b.keys()
    for k in a:
        if 'body_gated_calibrator.' not in k:assert torch.equal(a[k],b[k]),k
    ids = baseline.speech_readout.gated_token_ids
    assert torch.equal(ids,novel.speech_readout.gated_token_ids)
    heads = {arm:{k:v.detach().clone() for k,v in brain.speech_readout.body_gated_calibrator.state_dict().items()} for arm,brain in brains.items()}
    why_ids = [int(i) for i in ids if baseline.tokenizer.decode([int(i)]).strip().lower()=='why']
    assert len(why_ids)==1
    probes,cache = [],[]
    with torch.no_grad():
        for i in cases:
            aa,bb = traces['baseline',i],traces['novel',i]
            differences = [j for j in range(min(len(aa),len(bb))) if aa[j]['token_id']!=bb[j]['token_id']]
            divergence = differences[0] if differences else None
            if divergence is None: assert [v['token_id'] for v in aa]==[v['token_id'] for v in bb]
            common_steps = (divergence+1) if divergence is not None else len(aa)
            for j in range(common_steps):
                assert all(torch.equal(aa[j][k],bb[j][k]) for k in ['h','f','u'])
            for step in sorted({0,divergence} - {None}):
                frame = aa[step];h,f,u = [frame[k] for k in ['h','f','u']]
                native = type(baseline).speech_logits(baseline,h,f,u)
                assert torch.equal(native,type(novel).speech_logits(novel,h,f,u))
                bonus = start_bonus(baseline,f,step,native.shape[-1])
                assert torch.equal(bonus,start_bonus(novel,f,step,native.shape[-1]))
                z = latent(baseline,h,f,u)
                x = features(z,f[:,:4],'learned',baseline.speech_readout.gate_weight,baseline.speech_readout.gate_bias)
                corrections = {arm:F.linear(x,values['weight'],values['bias']) for arm,values in heads.items()}
                actual = {}
                for arm,brain in brains.items():
                    value = brain.speech_logits(h,f,u)
                    assert torch.equal(value,native.index_add(-1,ids,corrections[arm]))
                    actual[arm] = value+bonus
                    assert int(actual[arm].argmax(-1))==traces[arm,i][step]['token_id']
                saved = {'flat_turn':i,'step':step,'h':h,'f':f,'u':u,'z':z,'x':x,'native':native,'bonus':bonus,
                         'corrections':corrections,'actual':actual,'ids':ids.clone()}
                cache.append(saved)
                scores = {arm:value[0] for arm,value in actual.items()}
                base_token,novel_token = [int(scores[arm].argmax()) for arm in ['baseline','novel']]
                def token_info(t):return {'id':t,'text':baseline.tokenizer.decode([t])}
                probes.append({'flat_turn':i,'step':step,'first_divergence':divergence,'common_prefix_token_ids':[v['token_id'] for v in aa[:step]],
                               'baseline_winner':token_info(base_token),'novel_winner':token_info(novel_token),'why_token':token_info(why_ids[0]),
                               'native_winner':token_info(int((native+bonus).argmax(-1))),
                               'tensor_sha256':{k:tensor_sha(v) for k,v in saved.items() if isinstance(v,torch.Tensor)}})
    assert len(records)==72
    torch.save({'heads':heads,'traces':traces,'probes':cache},ROOT/'measurements.pt')
    (ROOT/'probes.json').write_text(json.dumps(probes,indent=2)+'\n')
    assert all(sha256_file(Path(name))==h for name,h in p['input_sha256'].items())
    assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
    assert all(frozen_digest(brains[r['arm']])==r['parameter_sha256'] for r in receipts)
    (ROOT/'execution.json').write_text(json.dumps({'calls':72,'probe_rows':len(probes),'seconds':time.perf_counter()-started,
        'protocol_sha256':sha256_file(PLAN),'parameter_receipts':receipts,'all_noncalibrator_state_exact':True,
        'all64_prior_controls_exact':True,'clean8_repeats_exact':True,'all_common_prefix_inputs_exact':True,
        'native_logits_and_start_bonus_equal':True,'full_logits_decomposition_exact':True,
        'all32_targets_reconstructed':True,'actual_memory_projection_checked':True,'input_and_reserved_hashes_unchanged':True},indent=2)+'\n')
    print('complete',len(probes),'probes',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()

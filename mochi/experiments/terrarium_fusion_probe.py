"""First-token previous-query decodability on frozen, exactly replayed contexts."""
import json
from pathlib import Path
import shutil
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_body_gated_logits as gated
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_sentence_probe import ridge,digest
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/fusion-probe-20261016-v2.json')
ROOT=Path('runs/fusion-probe-20261016-v2')
CLASSES=['empty','hungry','priority','sleepy']


def previous_label(kind):
    if kind in ['state','need']:return 'priority'
    assert kind in ['empty','hungry','sleepy'],kind
    return kind


def representations(brain,h,f,u):
    word=brain.speech_utterance_conditioner(u)
    world=brain.speech_readout_conditioner(f)+brain.speech_body_conditioner[2](brain.speech_body_features(f[...,:4]))
    pre=brain.speech_readout[0](h)+(world+word)
    z=brain.speech_readout[1](pre)
    assert torch.equal(z,gated.cal.latent(brain,h,f,u))
    module=brain.speech_readout
    return {'previous_words':u[...,512:],
            'previous_projection':F.linear(u[...,512:],brain.speech_utterance_conditioner.weight[:,512:]),
            'word_projection':word,'world_only':world,'joint_pre_tanh':pre,'joint_tanh':z,
            'body_gated':gated.features(z,f[...,:4],'learned',module.gate_weight,module.gate_bias)}


def score(pred,truth):
    classes=sorted(set(truth.tolist()))
    by={CLASSES[k]:{'correct':int((pred[truth==k]==k).sum()),'total':int((truth==k).sum())} for k in classes}
    return {'correct':int((pred==truth).sum()),'total':len(truth),'by_class':by,
            'macro_accuracy':sum(v['correct']/v['total'] for v in by.values())/len(by)}


def main():
    p=json.loads(PLAN.read_text())
    for name,h in p['input_sha256'].items():assert sha256_file(Path(name))==h,name
    assert sha256_file(Path(__file__))==p['source_sha256']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    ROOT.mkdir(exist_ok=False);shutil.copyfile(PLAN,ROOT/'protocol.json');shutil.copyfile(__file__,ROOT/'executed-source.py')
    parent=json.loads(gated.PLAN.read_text());brain=gated.load_gated(parent,Path(p['candidate']))
    assert not any(v.requires_grad for v in brain.parameters())
    before=digest(brain)
    source=Path(p['training_root']);raw={n:json.loads((source/f'{n}-rows.json').read_text()) for n in ['rehearsal','contrast']}
    lookup={}
    for row in raw['rehearsal']+raw['contrast']:
        assert row['question'] not in lookup or lookup[row['question']]==row['kind']
        lookup[row['question']]=row['kind']
    training={};training_rows=[]
    with torch.no_grad():
        for name,rows in raw.items():
            cache=torch.load(source/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
            positions=response_indices(brain,rows,cache['labels']);selected=[i for i,r in enumerate(rows) if r['kind']=='why']
            ids=torch.tensor([int(positions[i][0]) for i in selected])
            values=representations(brain,*[cache[k][ids] for k in ['hidden','sensory','utterances']])
            for key,v in values.items():training.setdefault(key,[]).append(v)
            for i in selected:
                row=rows[i];kind='empty' if not row['previous_question'] else lookup[row['previous_question']]
                training_rows.append({'dataset':name,'index':i,'question':row['question'],'previous_question':row['previous_question'],'label':previous_label(kind),'first_token_position':int(positions[i][0])})
    training={k:torch.cat(v) for k,v in training.items()};assert len(training_rows)==p['expected_training_why_rows']
    truth_train=torch.tensor([CLASSES.index(r['label']) for r in training_rows])
    episodes=json.loads(Path(p['fixture']).read_text());archive=json.loads(Path(p['archive']).read_text())
    flat=[(ep['seed'],i,t,ep['turns'][i-1] if i else None) for ep in episodes for i,t in enumerate(ep['turns'])]
    captured=[];test={};native_generate=brain.generate_grounded_speech;native_logits=brain.speech_logits
    def generate(*args,**kwargs):
        index=len(captured);seed,i,turn,previous=flat[index];first={}
        assert kwargs['current_question']==turn['question']
        assert kwargs['previous_question']==('' if previous is None else previous['question'])
        def capture(h,f,u=None):
            if not first:
                first['input_token_ids']=list(brain.context.token_ids)
                if turn['kind']=='why':
                    for key,v in representations(brain,h,f,u).items():test.setdefault(key,[]).append(v.detach().clone())
            return native_logits(h,f,u)
        with patch.object(brain,'speech_logits',capture):text=native_generate(*args,**kwargs)
        row={'seed':seed,'turn_index':i,'kind':turn['kind'],'question':turn['question'],
             'previous_question':'' if previous is None else previous['question'],
             'generated':text.split('\n')[0].strip() or '...',**first}
        if turn['kind']=='why':row['label']=previous_label(previous['kind'])
        captured.append(row);return text
    with torch.no_grad(),patch.object(brain,'generate_grounded_speech',generate):replay=evaluate(brain,episodes)
    actual=[t['generated'] for ep in replay for t in ep['turns']];expected=[t['generated'] for ep in archive for t in ep['turns']]
    assert actual==expected and len(captured)==240
    why_rows=[r for r in captured if r['kind']=='why'];assert len(why_rows)==32
    normalize=lambda q:' '.join(q.lower().strip().rstrip('.!?').split())
    train_questions={normalize(r['previous_question']) for r in training_rows if r['previous_question']}
    assert all(normalize(r['previous_question']) not in train_questions for r in why_rows)
    test={k:torch.cat(v) for k,v in test.items()};truth_test=torch.tensor([CLASSES.index(r['label']) for r in why_rows])
    torch.save({'train':training,'test':test,'train_labels':truth_train,'test_labels':truth_test},ROOT/'features.pt')
    write_json(ROOT/'training-rows.json',training_rows);write_json(ROOT/'contexts.json',captured)
    results={};predictions={};weights={}
    for name,x in training.items():
        a=F.normalize(x.double(),dim=-1);b=F.normalize(test[name].double(),dim=-1)
        outputs={};predictions[name]={};weights[name]={}
        for control in ['true']+[f'shuffled_{seed}' for seed in p['null_seeds']]:
            labels=truth_train if control=='true' else truth_train[torch.randperm(len(truth_train),generator=torch.Generator().manual_seed(int(control.split('_')[1])))]
            pred,w=ridge(a,labels,b,len(CLASSES),p['ridge_alpha']);outputs[control]=score(pred,truth_test)
            predictions[name][control]=[CLASSES[i] for i in pred.tolist()];weights[name][control]=w
        results[name]={'dimensions':x.shape[1],'scores':outputs}
    torch.save(weights,ROOT/'probe-weights.pt');write_json(ROOT/'predictions.json',predictions)
    word=results['word_projection']['scores']['true']['correct'];joint=results['joint_tanh']['scores']['true']['correct']
    null=max(results[k]['scores'][f'shuffled_{s}']['correct'] for k in ['word_projection','joint_tanh'] for s in p['null_seeds'])
    gates={'word_at_least_28':word>=28,'word_to_joint_drop_at_least_4':word-joint>=4,
           'shuffled_at_most_20':null<=20,'world_control_at_most_20':results['world_only']['scores']['true']['correct']<=20}
    assert digest(brain)==before
    write_json(ROOT/'results.json',{'scores':results,'gates':gates,'causal_patch_followup_gate':all(gates.values()),
        'all_model_tensors_exact':True,'serialized_baseline_replies_exact':240,'training_rows':len(training_rows),'test_why_rows':32,
        'plan_sha256':sha256_file(PLAN),'feature_sha256':sha256_file(ROOT/'features.pt'),'scope':p['scope']})
    print({k:{c:v['correct'] for c,v in d['scores'].items()} for k,d in results.items()},'gates',gates,flush=True)

if __name__=='__main__':main()

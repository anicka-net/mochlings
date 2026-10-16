"""Independent feature, conditional-prefix replay and ridge-equation audit."""
import json
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_fusion_probe as ex
from mochi.experiments.terrarium_transfer_diagnostics import generate
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.perception.observation import Observation
from mochi.memory.engram import Engram

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());root=ex.ROOT
for path,digest in p['input_sha256'].items():assert sha256_file(Path(path))==digest,path
values=torch.load(root/'features.pt',map_location='cpu',weights_only=True)
weights=torch.load(root/'probe-weights.pt',map_location='cpu',weights_only=True)
predictions=json.loads((root/'predictions.json').read_text());results=json.loads((root/'results.json').read_text())
brain=ex.gated.load_gated(json.loads(ex.gated.PLAN.read_text()),Path(p['candidate']))
before=ex.digest(brain)
def rebuild(h,f,u):
    words=brain.speech_utterance_conditioner(u)
    world=brain.speech_readout_conditioner(f)+brain.speech_body_conditioner[2](brain.speech_body_features(f[...,:4]))
    pre=brain.speech_readout[0](h)+(world+words)
    z=ex.gated.cal.latent(brain,h,f,u)
    assert torch.equal(z,torch.tanh(pre))
    signs=2*((f[:,1:3]*brain.speech_readout.gate_weight+brain.speech_readout.gate_bias)>=0).to(z.dtype)-1
    return {'previous_words':u[:,512:],'previous_projection':u[:,512:]@brain.speech_utterance_conditioner.weight[:,512:].T,
            'word_projection':words,'world_only':world,'joint_pre_tanh':pre,'joint_tanh':z,
            'body_gated':torch.cat([z,z*signs[:,0,None],z*signs[:,1,None]],1)}
recomputed={};row_indices=[]
with torch.no_grad():
    for name in ['rehearsal','contrast']:
        rows=json.loads((Path(p['training_root'])/f'{name}-rows.json').read_text())
        cache=torch.load(Path(p['training_root'])/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
        indices=response_indices(brain,rows,cache['labels']);which=[i for i,r in enumerate(rows) if r['kind']=='why']
        pos=torch.tensor([int(indices[i][0]) for i in which])
        for key,v in rebuild(*[cache[k][pos] for k in ['hidden','sensory','utterances']]).items():recomputed.setdefault(key,[]).append(v)
        row_indices.extend((name,i) for i in which)
assert len(row_indices)==1467
for key,chunks in recomputed.items():assert torch.equal(torch.cat(chunks),values['train'][key]),key
episodes={ep['seed']:ep for ep in json.loads(Path(p['fixture']).read_text())}
contexts=json.loads((root/'contexts.json').read_text());why=[r for r in contexts if r['kind']=='why'];assert len(contexts)==240 and len(why)==32
native=brain.speech_logits;brain.memory_bank=None
with torch.no_grad():
    for j,row in enumerate(why):
        turn=episodes[row['seed']]['turns'][row['turn_index']]
        sample={**row,'text_ids':row['input_token_ids'],'observation':Observation.from_dict(turn['observation']),
                'memories':[Engram.from_dict(m) for m in turn['memories']]}
        first={}
        def capture(h,f,u=None):
            if not first:
                first.update(rebuild(h,f,u))
                assert brain.context.token_ids==row['input_token_ids']
            return native(h,f,u)
        with patch.object(brain,'speech_logits',capture):text=generate(brain,sample)
        assert text==row['generated']
        for key,v in first.items():assert torch.equal(v,values['test'][key][j:j+1]),(j,key)
max_residual=0.;verified=0
for name,controls in weights.items():
    train=F.normalize(values['train'][name].double(),dim=-1);test=F.normalize(values['test'][name].double(),dim=-1)
    a=torch.cat([train,torch.ones(len(train),1,dtype=torch.float64)],1);b=torch.cat([test,torch.ones(len(test),1,dtype=torch.float64)],1)
    for control,w in controls.items():
        labels=values['train_labels']
        if control!='true':labels=labels[torch.randperm(len(labels),generator=torch.Generator().manual_seed(int(control.split('_')[1])))]
        counts=torch.bincount(labels,minlength=4);scale=counts[labels].double().rsqrt()
        x=a*scale[:,None];y=F.one_hot(labels,4).double()*scale[:,None]
        reg=torch.eye(a.shape[1],dtype=torch.float64)*p['ridge_alpha'];reg[-1,-1]=0
        error=float(((x.T@x+reg)@w-x.T@y).abs().max());assert error<1e-8;max_residual=max(max_residual,error)
        pred=(b@w).argmax(1);actual=[ex.CLASSES[i] for i in pred.tolist()]
        assert actual==predictions[name][control]
        correct=int((pred==values['test_labels']).sum());assert correct==results['scores'][name]['scores'][control]['correct'];verified+=1
assert verified==28 and ex.digest(brain)==before
gates={'word_at_least_28':results['scores']['word_projection']['scores']['true']['correct']>=28,
       'word_to_joint_drop_at_least_4':results['scores']['word_projection']['scores']['true']['correct']-results['scores']['joint_tanh']['scores']['true']['correct']>=4,
       'shuffled_at_most_20':max(results['scores'][k]['scores'][f'shuffled_{s}']['correct'] for k in ['word_projection','joint_tanh'] for s in p['null_seeds'])<=20,
       'world_control_at_most_20':results['scores']['world_only']['scores']['true']['correct']<=20}
assert gates==results['gates'] and all(gates.values())==results['causal_patch_followup_gate']
out={'all_training_feature_vectors_exact':1467,'all_test_feature_vectors_exact':32,'conditional_why_replies_and_input_prefixes_exact':32,'representations':7,'ridge_equations_and_all_predictions_verified':28,'normal_equation_max_residual':max_residual,'all_model_tensors_unchanged':True,'test_class_counts':dict(Counter(ex.CLASSES[i] for i in values['test_labels'].tolist())),'gates_recomputed':gates}
Path(__file__).with_name('verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

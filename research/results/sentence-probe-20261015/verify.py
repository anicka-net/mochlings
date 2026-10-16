"""Recount phrase probes, verify normal equations, replay three encoder vectors."""
import json
import statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from mochi.checkpoints import sha256_file
root=Path('runs/sentence-probe-20261015');out=Path(__file__).parent
p=json.loads(Path('research/tasks/sentence-probe-20261015.json').read_text());r=json.loads((root/'results.json').read_text())
for f,h in p['input_sha256'].items():assert sha256_file(Path(f))==h,f
examples=json.loads((root/'examples.json').read_text());predictions=json.loads((root/'predictions.json').read_text());data=torch.load(root/'features.pt',map_location='cpu',weights_only=True)
kinds=sorted({e['kind'] for e in examples['train']});n=len(examples['train']);assert n==306 and len(examples['test'])==198
normalize=lambda q:' '.join(q.lower().strip().rstrip('.!?').split())
assert not {normalize(e['question']) for e in examples['train']}&{normalize(e['question']) for e in examples['test']}
y=torch.tensor([kinds.index(e['kind']) for e in examples['train']]);target=torch.tensor([kinds.index(e['kind']) for e in examples['test']])
assert torch.equal(y,data['training_labels']) and torch.equal(target,data['test_labels'])
shuffled=y[torch.randperm(n,generator=torch.Generator().manual_seed(p['seed']))];residuals={}
for name,field in [('native_mean_wte','native'),('minilm','minilm')]:
    features=data[field].double();x=torch.cat([features[:n],torch.ones(n,1,dtype=torch.float64)],dim=1);test=torch.cat([features[n:],torch.ones(len(target),1,dtype=torch.float64)],dim=1)
    for control,labels in [('true',y),('shuffled',shuffled)]:
        key=name+'_'+control;w=torch.load(root/f'{key}-probe.pt',map_location='cpu',weights_only=True);pred=(test@w).argmax(-1)
        assert predictions[key]==[kinds[i] for i in pred.tolist()]
        assert int((pred==target).sum())==r['scores'][key]['correct']
        by={k:{'correct':int((pred[target==i]==i).sum()),'total':int((target==i).sum())} for i,k in enumerate(kinds)}
        assert by==r['scores'][key]['by_kind']
        assert statistics.mean(v['correct']/v['total'] for v in by.values())==r['scores'][key]['macro_accuracy']
        weights=torch.bincount(labels,minlength=len(kinds))[labels].double().reciprocal()
        reg=torch.eye(x.shape[1],dtype=torch.float64)*p['ridge_alpha'];reg[-1,-1]=0
        residual=((x.T@(weights[:,None]*x)+reg)@w-x.T@(weights[:,None]*F.one_hot(labels,len(kinds)).double())).abs().max()
        assert residual<1e-9;residuals[key]=float(residual)
assert r['gates']=={'macro_at_least_90pct':r['scores']['minilm_true']['macro_accuracy']>=.9,'gain_at_least_8pp':r['scores']['minilm_true']['macro_accuracy']>=r['scores']['native_mean_wte_true']['macro_accuracy']+.08,'shuffled_gap_at_least_15pp':r['scores']['minilm_true']['macro_accuracy']>=r['scores']['minilm_shuffled']['macro_accuracy']+.15,'pair_latency_at_most_50ms':r['pair_median_seconds']<=.05,'encoder_tensors_at_most_128MiB':r['encoder_tensor_bytes']<=128*1024**2}
assert r['further_controller_feasibility_gate']==all(r['gates'].values())
torch.set_num_threads(2);tokenizer=AutoTokenizer.from_pretrained(p['assets'],local_files_only=True,trust_remote_code=False);model=AutoModel.from_pretrained(p['assets'],local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').cpu().eval().requires_grad_(False)
all_examples=examples['train']+examples['test'];selected=[0,n,len(all_examples)-1]
with torch.no_grad():
    tokens=tokenizer([all_examples[i]['question'] for i in selected],padding=True,truncation=True,max_length=256,return_tensors='pt');h=model(**tokens).last_hidden_state;mask=tokens['attention_mask'].unsqueeze(-1).float();vectors=F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1e-9),dim=-1)
    torch.testing.assert_close(vectors,data['minilm'][selected],atol=1e-6,rtol=1e-5)
(out/'verification.json').write_text(json.dumps({'all_792_predictions_recomputed':True,'all_four_ridge_normal_equations_verified':residuals,'three_frozen_encoder_vectors_replayed':selected,'all_gates_recomputed':True,'no_controller_or_runtime_integration':True},indent=2)+'\n')
print('All probe predictions, normal equations, gates and three encoder vectors verified.')

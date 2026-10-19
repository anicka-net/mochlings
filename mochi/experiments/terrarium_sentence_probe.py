"""Offline phrase-intent representation probe, not a runtime classifier."""
import hashlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/sentence-probe-20261015.json')
ROOT=Path('runs/sentence-probe-20261015')


def encode(model,tokenizer,questions):
    pieces=[]
    with torch.no_grad():
        for start in range(0,len(questions),32):
            tokens=tokenizer(questions[start:start+32],padding=True,truncation=True,max_length=256,return_tensors='pt')
            hidden=model(**tokens).last_hidden_state;mask=tokens['attention_mask'].unsqueeze(-1).float()
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1e-9)
            pieces.append(F.normalize(pooled,dim=-1))
    return torch.cat(pieces)


def ridge(train,labels,test,classes,alpha):
    train=torch.cat([train.double(),torch.ones(len(train),1,dtype=torch.float64)],dim=1)
    test=torch.cat([test.double(),torch.ones(len(test),1,dtype=torch.float64)],dim=1)
    y=F.one_hot(labels,classes).double();counts=torch.bincount(labels,minlength=classes)
    weights=counts[labels].double().rsqrt();x=train*weights[:,None];y=y*weights[:,None]
    regularizer=torch.eye(x.shape[1],dtype=torch.float64)*alpha;regularizer[-1,-1]=0
    w=torch.linalg.solve(x.T@x+regularizer,x.T@y)
    return (test@w).argmax(-1),w


def digest(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p=json.loads(PLAN.read_text())
    for path,h in p['input_sha256'].items():assert sha256_file(Path(path))==h,path
    ROOT.mkdir(exist_ok=False);torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(history,'ROOT',Path(p['source_root'])):data={n:history.load_rows(n) for n in ['rehearsal','contrast']}
    labels={}
    def normalize(q):return ' '.join(q.lower().strip().rstrip('.!?').split())
    for rows in data.values():
        for r in rows:
            q,k=r['question'],r['kind'];assert q not in labels or labels[q]==k;labels[q]=k
    questions=sorted(labels);kinds=sorted(set(labels.values()));assert len(questions)==306 and len(kinds)==11
    train_norm={normalize(q) for q in questions};held={}
    for path in p['consumed_phrase_plans']:
        plan=json.loads(Path(path).read_text())
        for k,phrases in plan['development_phrases'].items():
            k='clarify' if k=='ambiguous' else k
            for q in phrases:
                key=normalize(q)
                if key in train_norm:continue
                assert key not in held or held[key]['kind']==k,(q,k)
                held.setdefault(key,{'question':q,'kind':k,'sources':[]})['sources'].append(path)
    examples=[held[q] for q in sorted(held)];test_questions=[r['question'] for r in examples]
    write_json(ROOT/'examples.json',{'train':[{'question':q,'kind':labels[q]} for q in questions],'test':examples,'label_origin':'Mechanical existing training/consumed-plan intent annotations, not human-reviewed judgments.'})
    assets=Path(p['assets']);tokenizer=AutoTokenizer.from_pretrained(assets,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(assets,local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').cpu().eval().requires_grad_(False)
    brain=retention.LOADER(p).eval().requires_grad_(False);before={'minilm':digest(model),'ancestor_brain':digest(brain)}
    all_q=questions+test_questions
    semantic=encode(model,tokenizer,all_q)
    assert semantic.shape==(len(all_q),384)
    torch.testing.assert_close(semantic.norm(dim=-1),torch.ones(len(all_q)),atol=1e-6,rtol=1e-6)
    with torch.no_grad():baseline=F.normalize(brain.speech_utterance_features([{'question':q} for q in all_q])[:,:512],dim=-1)
    train_labels=torch.tensor([kinds.index(labels[q]) for q in questions]);test_labels=torch.tensor([kinds.index(r['kind']) for r in examples])
    shuffled=train_labels[torch.randperm(len(train_labels),generator=torch.Generator().manual_seed(p['seed']))]
    results={};predictions={}
    for name,features in [('native_mean_wte',baseline),('minilm',semantic)]:
        for control,target in [('true',train_labels),('shuffled',shuffled)]:
            pred,w=ridge(features[:len(questions)],target,features[len(questions):],len(kinds),p['ridge_alpha'])
            by_kind={k:{'correct':int((pred[test_labels==i]==i).sum()),'total':int((test_labels==i).sum())} for i,k in enumerate(kinds)}
            score={'correct':int((pred==test_labels).sum()),'total':len(test_labels),'accuracy':float((pred==test_labels).double().mean()),'macro_accuracy':statistics.mean(v['correct']/v['total'] for v in by_kind.values()),'by_kind':by_kind}
            key=name+'_'+control;results[key]=score;predictions[key]=[kinds[i] for i in pred.tolist()];torch.save(w,ROOT/f'{key}-probe.pt')
    torch.save({'native':baseline,'minilm':semantic,'training_labels':train_labels,'test_labels':test_labels},ROOT/'features.pt')
    write_json(ROOT/'predictions.json',predictions)
    pairs=sorted(test_questions,key=lambda q:len(tokenizer.encode(q,add_special_tokens=True)))[-2:];times=[]
    for repeat in range(27):
        start=time.perf_counter();encode(model,tokenizer,pairs);elapsed=time.perf_counter()-start
        if repeat>=7:times.append(elapsed)
    median=statistics.median(times);tensor_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values())
    assert digest(model)==before['minilm'] and digest(brain)==before['ancestor_brain']
    a=results['minilm_true'];b=results['native_mean_wte_true'];negative=results['minilm_shuffled']
    gates={'macro_at_least_90pct':a['macro_accuracy']>=.9,'gain_at_least_8pp':a['macro_accuracy']>=b['macro_accuracy']+.08,'shuffled_gap_at_least_15pp':a['macro_accuracy']>=negative['macro_accuracy']+.15,'pair_latency_at_most_50ms':median<=.05,'encoder_tensors_at_most_128MiB':tensor_bytes<=128*1024**2}
    write_json(ROOT/'results.json',{'scores':results,'gates':gates,'further_controller_feasibility_gate':all(gates.values()),'pair_queries':pairs,'pair_seconds':times,'pair_median_seconds':median,'encoder_tensor_bytes':tensor_bytes,'parameters':sum(v.numel() for v in model.parameters()),'all_model_states_exact':True,'train_queries':len(questions),'test_queries':len(examples),'protocol_sha256':sha256_file(PLAN),'scope':p['scope']})
    print(results,'gates',gates,flush=True)

if __name__=='__main__':main()

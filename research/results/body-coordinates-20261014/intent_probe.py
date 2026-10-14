"""Offline question-type readout diagnostic; no runtime routing or locus claim."""
import json
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments.question_encoding_preflight import contextual_features

PLAN=Path('research/tasks/intent-readout-recheck-20261014.json')
OUT=Path(__file__).parent/'intent-probe.json'


def ridge(train,labels,test,classes,alpha):
    x=F.normalize(train.double(),dim=1);z=F.normalize(test.double(),dim=1)
    mu=x.mean(0);x=x-mu;z=z-mu
    y=F.one_hot(labels,classes).double();prior=y.mean(0);y=y-prior
    coef=torch.linalg.solve(x@x.T+alpha*torch.eye(len(x),dtype=x.dtype),y)
    return (z@x.T@coef+prior).argmax(1), (x@x.T@coef+prior).argmax(1)


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(2);torch.manual_seed(20261014)
    control=torch.arange(11)
    predicted,fitted=ridge(torch.eye(11),control,torch.eye(11),11,1.0)
    assert torch.equal(predicted,control) and torch.equal(fitted,control)
    grouped=defaultdict(set)
    for path in plan['training_rows']:
        for row in json.loads(Path(path).read_text()):grouped[row['question']].add(row['kind'])
    assert all(len(k)==1 for k in grouped.values())
    train=[{'question':q,'previous_question':'','kind':next(iter(k))} for q,k in sorted(grouped.items())]
    test=[{'question':q,'previous_question':'','kind':'clarify' if k=='ambiguous' else k} for k,qs in plan['consumed_test_questions'].items() for q in qs]
    assert not {r['question'] for r in train}&{r['question'] for r in test}
    kinds=sorted({r['kind'] for r in train});labels=torch.tensor([kinds.index(r['kind']) for r in train]);truth=torch.tensor([kinds.index(r['kind']) for r in test])
    brain=retention.LOADER({'parent':plan['parent'],'rates':plan['rates']});brain.requires_grad_(False);brain.eval()
    before={k:v.clone() for k,v in brain.state_dict().items()}
    result={}
    for name,method in [('embedding_mean',brain.speech_utterance_features),('contextual_mean',lambda rows:contextual_features(brain,rows))]:
        with torch.no_grad():features=method(train+test)[:,:brain.d_model].cpu()
        assert torch.isfinite(features).all() and features.shape==(len(train)+len(test),brain.d_model)
        a,b=features[:len(train)],features[len(train):]
        pred,fit=ridge(a,labels,b,len(kinds),plan['alpha'])
        null=[]
        for seed in plan['shuffle_seeds']:
            shuffled=labels[torch.randperm(len(labels),generator=torch.Generator().manual_seed(seed))]
            p,_=ridge(a,shuffled,b,len(kinds),plan['alpha']);null.append(int((p==truth).sum()))
        result[name]={'train_correct':int((fit==labels).sum()),'train_total':len(train),'test_correct':int((pred==truth).sum()),'test_total':len(test),
            'label_shuffle_correct':null,'predictions':[{'question':r['question'],'kind':r['kind'],'predicted':kinds[int(p)]} for r,p in zip(test,pred,strict=True)]}
    assert all(torch.equal(before[k],v) for k,v in brain.state_dict().items())
    OUT.write_text(json.dumps({'protocol_sha256':sha256_file(PLAN),'results':result,'all_model_states_exact':True,
      'scope':plan['claim_boundary']},indent=2)+'\n')
    print({k:{n:v for n,v in s.items() if n!='predictions'} for k,s in result.items()})


if __name__=='__main__':main()

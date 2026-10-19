"""Training-only semantic prototypes, discarded from the ordinary runtime model."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/semantic-auxiliary-20261014.json')
ROOT=Path('runs/semantic-auxiliary-20261014')
CONFIGURE=readout.CONFIGURE


def semantic_loss(weight,features,prototypes,labels,temperature):
    words=F.linear(features,weight)
    logits=F.normalize(words,dim=-1)@F.normalize(prototypes,dim=-1).T/temperature
    return F.cross_entropy(logits,labels)


def prepare(plan):
    retention.prepare(plan);groups={}
    for name in ['rehearsal','contrast']:
        for row in original.rows(name):
            q,k=row['question'],row['kind'];assert q not in groups or groups[q]==k;groups[q]=k
    questions=sorted(groups);kinds=sorted(set(groups.values()));assert len(kinds)==11
    labels=torch.tensor([kinds.index(groups[q]) for q in questions]);brain=retention.LOADER(plan)
    with torch.no_grad():
        features=brain.speech_utterance_features([{'question':q} for q in questions])
        z=brain.speech_utterance_conditioner(features)
        prototypes=F.normalize(torch.stack([z[labels==i].mean(0) for i in range(len(kinds))]),dim=-1)
    schedule=original.covering_schedule({k:[i for i,q in enumerate(questions) if groups[q]==k] for k in kinds},plan['steps'],plan['auxiliary_batch'],plan['auxiliary_seed'])
    torch.save({'features':features,'labels':labels,'prototypes':prototypes},ROOT/'auxiliary-inputs.pt')
    write_json(ROOT/'auxiliary-schedule.json',schedule);write_json(ROOT/'auxiliary-questions.json',[{'question':q,'kind':groups[q]} for q in questions])
    proto=nn.Parameter(prototypes.clone());ids=torch.tensor(schedule[0]);weight=brain.speech_utterance_conditioner.weight
    live=brain.speech_utterance_features([{'question':questions[i]} for i in ids.tolist()]);assert torch.equal(live,features[ids])
    a=semantic_loss(weight,live,proto,labels[ids],plan['temperature']);b=semantic_loss(weight,features[ids],proto,labels[ids],plan['temperature'])
    ga=torch.autograd.grad(a,[weight,proto]);gb=torch.autograd.grad(b,[weight,proto]);assert all(torch.equal(x,y) for x,y in zip(ga,gb,strict=True))
    assert ga[0][:,:512].count_nonzero()>0 and ga[0][:,512:].count_nonzero()==0 and ga[1].count_nonzero()>0
    write_json(ROOT/'auxiliary-preflight.json',{'training_queries':len(questions),'types':len(kinds),'training_only_parameters':proto.numel(),
        'current_word_and_prototype_gradients_exact':True,'previous_word_auxiliary_gradient_zero':True,'initial_auxiliary_loss':float(a.detach()),'runtime_model_parameters_unchanged':True})
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name in ['auxiliary-inputs.pt','auxiliary-schedule.json','auxiliary-questions.json','auxiliary-preflight.json']:manifest['sha256'][name]=sha256_file(ROOT/name)
    write_json(ROOT/'manifest.json',manifest)
    child=ROOT/'semantic';child.mkdir()
    for path in ROOT.iterdir():
        if path.is_file():(child/path.name).symlink_to(path.resolve())


def train(plan):
    inputs=torch.load(ROOT/'auxiliary-inputs.pt',map_location='cpu',weights_only=True)
    prototype=nn.Parameter(inputs['prototypes'].clone());schedule=json.loads((ROOT/'auxiliary-schedule.json').read_text());count=0
    old_cache,old_live,step=history.cache_loss,history.loss,torch.optim.AdamW.step
    def auxiliary(brain):
        ids=torch.tensor(schedule[min(count,plan['steps']-1)])
        return plan['auxiliary_coefficient']*semantic_loss(brain.speech_utterance_conditioner.weight,inputs['features'][ids],prototype,inputs['labels'][ids],plan['temperature'])
    def cached(brain,*args,**kwargs):return old_cache(brain,*args,**kwargs)+auxiliary(brain)
    def live(brain,*args,**kwargs):return old_live(brain,*args,**kwargs)+auxiliary(brain)
    def configure(brain,arm,rates):return CONFIGURE(brain,arm,rates)+[{'params':[prototype],'lr':plan['prototype_rate']}]
    def advance(optimizer,*args,**kwargs):
        nonlocal count
        value=step(optimizer,*args,**kwargs);count+=1;return value
    with patch.object(history,'cache_loss',cached),patch.object(history,'loss',live),patch.object(readout,'CONFIGURE',configure),patch.object(torch.optim.AdamW,'step',advance):
        readout.train(plan,'semantic')
    assert count==plan['steps'];torch.save({'prototypes':prototype.detach()},ROOT/'semantic/auxiliary-final.pt')
    checkpoint=ROOT/'semantic/embedding/candidate.pt';brain=retention.LOADER({**plan,'parent':str(checkpoint)})
    assert all('prototype' not in k for k in brain.state_dict())
    with torch.no_grad():final=float(semantic_loss(brain.speech_utterance_conditioner.weight,inputs['features'],prototype,inputs['labels'],plan['temperature']))
    write_json(ROOT/'semantic/auxiliary-final.json',{'steps':count,'final_all_training_query_loss':final,'training_only_parameters':prototype.numel(),
        'prototype_sha256':sha256_file(ROOT/'semantic/auxiliary-final.pt'),'runtime_prototypes_absent':True,'ordinary_loader_verified':True})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);args=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['semantic_auxiliary_source_sha256']
    torch.set_num_threads(p['threads']);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(p)
        elif args.operation=='train':train(p)
        else:
            original.check(p);out=ROOT/args.operation;out.mkdir(exist_ok=False);parent=p['parent'] if args.operation=='initial' else p['native_candidate']
            original.evaluate(retention.LOADER({**p,'parent':parent}),p,out,'embedding')

if __name__=='__main__':main()

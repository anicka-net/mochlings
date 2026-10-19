"""Matched word-only versus existing speech-readout adaptation with distillation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_soft_retention as soft
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/readout-retention-plan-20261014.json')
ROOT=Path('runs/readout-retention-20261014')
CONFIGURE=original.validation.configure


def residual(brain,modules,hidden,features,utterances):
    condition=modules.speech_readout_conditioner(features)+modules.speech_body_conditioner[2](brain.speech_body_features(features[...,:4]))
    condition=condition+modules.speech_utterance_conditioner(utterances)
    if hidden.ndim==3:condition=condition.unsqueeze(1)
    return modules.speech_readout[2](modules.speech_readout[1](modules.speech_readout[0](hidden)+condition))


def residual_mse(current,target,mask=None):
    if mask is not None:current=current[mask];target=target[mask]
    return (current-target).square().mean()


def prepare(plan):
    retention.prepare(plan)
    for variant in ['word','readout']:
        child=ROOT/variant;child.mkdir()
        for path in ROOT.iterdir():
            if path.is_file():(child/path.name).symlink_to(path.resolve())


def train(plan,variant):
    root=ROOT/variant;brain=None;teacher=None;count=0
    p=torch.load(ROOT/'protection.pt',map_location='cpu',weights_only=True)
    initial=p['initial'];canonical=p['protected_features'].to(initial.dtype)
    cached=history.cache_loss;live=history.loss;step=torch.optim.AdamW.step
    configure=retention.word_configure if variant=='word' else CONFIGURE
    def loader(*args,**kwargs):
        nonlocal brain,teacher
        brain=retention.LOADER(plan,reset=False)
        configure(brain,'readout',plan['rates'])  # Set flags before frozen snapshots.
        teacher=SimpleNamespace(**{name:deepcopy(getattr(brain,name)).requires_grad_(False).eval() for name in sorted(original.validation.TRAINED)})
        checks={}
        for name in ['rehearsal','contrast']:
            cache=torch.load(root/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True)
            rows=original.rows(name);indices=original.response_indices(brain,rows,cache['labels'])
            with torch.no_grad():
                h=cache['hidden'][:3];f=cache['sensory'][:3];u=cache['utterances'][:3]
                delta=residual(brain,brain,h,f,u)
                assert torch.equal(brain.speech_logits(h,f,u),brain.model.get_output_embeddings()(h+delta))
                assert torch.equal(delta,residual(brain,teacher,h,f,u))
            checks[name]=history.verify_cache(brain,rows,cache,indices)
        write_json(root/'objective-preflight.json',{'native_residual_and_teacher_exact':True,'augmented_live_cache':checks})
        return brain
    def augmented(fn,model,args,kwargs,lengths=None):
        captured=[];old_logits=model.speech_logits
        def logits(hidden,features,utterances=None):
            assert utterances is not None
            current=residual(model,model,hidden,features,utterances)
            with torch.no_grad():target=residual(model,teacher,hidden,features,utterances)
            mask=None if lengths is None else torch.arange(hidden.shape[1])[None,:]<torch.tensor(lengths)[:,None]
            captured.append(residual_mse(current,target,mask))
            # Retain the native decoder call. A separate residual calculation
            # keeps this training loss from modifying the inference operation.
            return old_logits(hidden,features,utterances)
        with patch.object(model,'speech_logits',logits):value=fn(model,*args,**kwargs)
        assert len(captured)==1
        return value+plan['residual_penalty']*captured[0]+plan['retention_penalty']*soft.penalty(model.speech_utterance_conditioner.weight,initial,canonical)
    def cache_loss(model,*args,**kwargs):return augmented(cached,model,args,kwargs)
    def live_loss(model,samples):
        lengths=[len(model.tokenizer.encode(row['target'],add_special_tokens=False))+1 for row in samples]
        return augmented(live,model,(samples,),{},lengths)
    def saving(optimizer,*args,**kwargs):
        nonlocal count
        result=step(optimizer,*args,**kwargs);count+=1
        if count==plan['steps']:torch.save(optimizer.state_dict(),root/'embedding/optimizer-final.pt')
        return result
    with patch.object(original,'ROOT',root),patch.object(original,'load_brain',loader),patch.object(original.validation,'configure',configure),patch.object(history,'cache_loss',cache_loss),patch.object(history,'loss',live_loss),patch.object(torch.optim.AdamW,'step',saving):
        original.train(plan,'embedding')
    reference=retention.LOADER(plan,reset=False)
    frozen=[name for name,param in brain.named_parameters() if not param.requires_grad]
    assert all(torch.equal(dict(brain.named_parameters())[name],dict(reference.named_parameters())[name]) for name in frozen)
    write_json(root/'constraint-check.json',{'variant':variant,'trained_parameters':sum(v.numel() for v in brain.parameters() if v.requires_grad),
        'trainable_parameter_tensors':[n for n,v in brain.named_parameters() if v.requires_grad],
        'all_frozen_parameters_exact':True,'frozen_parameter_tensors':len(frozen),'new_optimizer_steps':count,
        'initialization_sha256':sha256_file(Path(plan['parent'])),'optimizer_final_sha256':sha256_file(root/'embedding/optimizer-final.pt'),
        'scope':'Two-stage initialization, fresh AdamW in this stage; not continuation of the prior AdamW state. Same inference architecture.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','train','control']);parser.add_argument('--variant',choices=['word','readout']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['readout_retention_source_sha256']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='train':assert args.variant is not None;train(plan,args.variant)
        else:
            original.check(plan);out=ROOT/'control';out.mkdir(exist_ok=False)
            original.evaluate(retention.LOADER(plan,reset=False),plan,out,'embedding')


if __name__=='__main__':main()

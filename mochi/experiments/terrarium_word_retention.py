"""Word-only adaptation with optional training-question preservation constraint."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_dialogue import PHRASES,make_episodes
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/word-retention-plan-20261013.json')
ROOT=Path('runs/word-retention-20261013')
LOADER=original.load_brain


def word_configure(brain,arm,rates):
    brain.requires_grad_(False);brain.eval();brain.speech_attention_adapters.enabled.fill_(False)
    brain.speech_utterance_conditioner.requires_grad_(True)
    return [{'params':list(brain.speech_utterance_conditioner.parameters()),'lr':rates['speech_utterance_conditioner']}]


def project_change(weight,initial,basis):
    with torch.no_grad():
        delta=weight.double()-initial.double()
        weight.copy_((initial.double()+delta-(delta@basis)@basis.T).to(weight.dtype))


def preserved_loader(plan,reset=False):return LOADER(plan,reset=False)


def check(plan):
    assert sha256_file(Path(__file__))==plan['word_retention_source_sha256']
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p


def prepare(plan):
    ROOT.mkdir(exist_ok=False);old=Path(plan['previous_root'])
    files=['rehearsal-rows.json','contrast-rows.json','cache-receipts.json','schedule.json','contrast-schedule.json']+[f'{a}-{n}-cache.pt' for a in ['embedding','contextual'] for n in ['rehearsal','contrast']]
    for name in files:(ROOT/name).symlink_to((old/name).resolve())
    def strings(x):
        if isinstance(x,str):yield ' '.join(x.lower().strip().rstrip('.!?').split())
        elif isinstance(x,dict):
            for v in x.values():yield from strings(v)
        elif isinstance(x,list):
            for v in x:yield from strings(v)
    used=set(strings(PHRASES))
    for p in plan['prior_phrase_plans']:used.update(strings(json.loads(Path(p).read_text())))
    assert not set(strings(plan['development_phrases']))&used
    phrases=deepcopy(PHRASES);phrases['development']=plan['development_phrases']
    session=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(phrases):episodes=make_episodes(session,plan['development_seeds'],'development')
    write_json(ROOT/'development.json',episodes);files.append('development.json')
    brain=preserved_loader(plan)
    canonical=[q for qs in PHRASES['train'].values() for q in qs]
    with torch.no_grad():
        samples=[{'question':q,'previous_question':''} for q in canonical]+[{'question':'','previous_question':q} for q in canonical]
        features=brain.speech_utterance_features(samples).double()
        _,singular,right=torch.linalg.svd(features,full_matrices=False)
        rank=int((singular>singular[0]*plan['svd_relative_cutoff']).sum())
        basis=right[:rank].T.contiguous()
        assert torch.allclose(basis.T@basis,torch.eye(rank,dtype=torch.float64),atol=1e-10)
        train=original.rows('contrast');new=brain.speech_utterance_features(train).double()
        residual=new-(new@basis)@basis.T
        assert residual.norm(dim=1).max()>1.,'No novel question-feature learning signal'
    torch.save({'basis':basis,'protected_features':features,'initial':brain.speech_utterance_conditioner.weight.detach().clone()},ROOT/'protection.pt')
    write_json(ROOT/'protection-receipt.json',{'canonical_training_questions':len(canonical),'rank':rank,'width':features.shape[1],
        'novel_residual_max':float(residual.norm(dim=1).max()),'novel_residual_mean':float(residual.norm(dim=1).mean()),'sha256':sha256_file(ROOT/'protection.pt'),
        'scope':'Onlylegitimate PHRASES train questions, separatelycurrent/previous; no original/dev/reserved questions usedforbasis.'})
    files += ['protection.pt','protection-receipt.json']
    manifest=json.loads((old/'manifest.json').read_text());manifest.update(plan_sha256=sha256_file(PLAN),sha256={f:sha256_file(ROOT/f) for f in files})
    write_json(ROOT/'manifest.json',manifest)
    for variant in ['plain','anchored']:
        child=ROOT/variant;child.mkdir()
        for name in files:(child/name).symlink_to((ROOT/name).resolve())
        (child/'manifest.json').write_bytes((ROOT/'manifest.json').read_bytes())


def train(plan,variant):
    root=ROOT/variant;step=torch.optim.AdamW.step;brain=None;count=0
    protection=torch.load(ROOT/'protection.pt',map_location='cpu',weights_only=True)
    def capture(*args,**kwargs):
        nonlocal brain
        brain=preserved_loader(*args,**kwargs);return brain
    def constrained(optimizer,*args,**kwargs):
        nonlocal count
        result=step(optimizer,*args,**kwargs);count+=1
        if variant=='anchored':project_change(brain.speech_utterance_conditioner.weight,protection['initial'],protection['basis'])
        if count==plan['steps']:torch.save(optimizer.state_dict(),root/'embedding/optimizer-final.pt')
        return result
    with patch.object(original,'ROOT',root),patch.object(original,'load_brain',capture),patch.object(original.validation,'configure',word_configure),patch.object(torch.optim.AdamW,'step',constrained):
        original.train(plan,'embedding')
    with torch.no_grad():
        delta=brain.speech_utterance_conditioner.weight.double()-protection['initial'].double()
        error=float((delta@protection['protected_features'].T).abs().max())
        if variant=='anchored':assert error<plan['protected_condition_ceiling']
    reference=LOADER(plan,reset=False)
    unchanged=[k for k in brain.state_dict() if k!='speech_utterance_conditioner.weight']
    assert all(torch.equal(brain.state_dict()[k],reference.state_dict()[k]) for k in unchanged)
    write_json(root/'constraint-check.json',{'all_nonword_state_tensors_exact':True,'nonword_tensor_count':len(unchanged),'effective_free_parameters':65536 if variant=='plain' else 64*(1024-protection['basis'].shape[1]),'variant':variant,'protected_condition_max_change':error,'trained_parameters':65536,
        'optimizer_final_sha256':sha256_file(root/'embedding/optimizer-final.pt')})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','baseline','train']);parser.add_argument('--variant',choices=['plain','anchored']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());check(plan);torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='baseline':
            original.check(plan);out=ROOT/'parent';out.mkdir(exist_ok=False);original.evaluate(LOADER(plan),plan,out,'embedding')
        else:
            assert args.variant is not None;train(plan,args.variant)


if __name__=='__main__':main()

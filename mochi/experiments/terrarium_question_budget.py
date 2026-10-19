"""Frozen 2048-prefix replay and matched 4096-step question-readout budget test."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_dialogue import PHRASES, make_episodes
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN=Path('research/tasks/question-budget-plan-20261013.json')
ROOT=Path('runs/question-budget-20261013')


def same_state(brain, reference):
    left,right=brain.state_dict(),reference.state_dict()
    assert left.keys()==right.keys(), 'Midpoint state keys differ'
    digest=hashlib.sha256()
    for name,value in left.items():
        assert torch.equal(value,right[name]), 'Midpoint mismatch: '+name
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return {'tensor_count':len(left),'state_sha256':digest.hexdigest(),'all_model_tensors_exact':True}


def check(plan):
    assert sha256_file(Path(__file__))==plan['extension_source_sha256']
    for path,expected in plan['input_sha256'].items(): assert sha256_file(Path(path))==expected,path


def prepare(plan):
    check(plan);ROOT.mkdir(exist_ok=False)
    previous=Path(plan['previous_root'])
    old=json.loads(Path(plan['previous_plan']).read_text())
    with patch.object(original,'ROOT',previous),patch.object(original,'PLAN',Path(plan['previous_plan'])):
        original.check(old)
    # Reuse immutable, hash-bound data and frozen caches; do not rebuild them.
    files=['rehearsal-rows.json','contrast-rows.json','cache-receipts.json']
    files += [f'{arm}-{pool}-cache.pt' for arm in plan['arms'] for pool in ['rehearsal','contrast']]
    for name in files:(ROOT/name).symlink_to((previous/name).resolve())
    with patch.object(original,'ROOT',ROOT):
        for name,file in [('rehearsal','schedule.json'),('contrast','contrast-schedule.json')]:
            prefix=json.loads((previous/file).read_text());assert len(prefix)==plan['midpoint']
            data=original.rows(name)
            extension=original.covering_schedule(original.history.groups(data),plan['steps']-plan['midpoint'],
                plan['batch_'+name],plan['extension_seed']+(name=='contrast'))
            write_json(ROOT/file,prefix+extension)
    def strings(item):
        if isinstance(item,str): yield ' '.join(item.lower().strip().rstrip('.!?').split())
        elif isinstance(item,dict):
            for value in item.values():yield from strings(value)
        elif isinstance(item,list):
            for value in item:yield from strings(value)
    used=set(strings(PHRASES))
    for path in plan['prior_phrase_plans']:used.update(strings(json.loads(Path(path).read_text())))
    fresh=list(strings(plan['development_phrases']))
    assert len(fresh)==len(set(fresh)) and not used.intersection(fresh)
    phrases=deepcopy(PHRASES);phrases['development']=plan['development_phrases']
    session=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(phrases):episodes=make_episodes(session,plan['development_seeds'],'development')
    write_json(ROOT/'development.json',episodes)
    files += ['schedule.json','contrast-schedule.json','development.json']
    manifest=json.loads((previous/'manifest.json').read_text())
    manifest.update(plan_sha256=sha256_file(PLAN),sha256={f:sha256_file(ROOT/f) for f in files},
        exact_schedule_prefix=True,previous_manifest_sha256=sha256_file(previous/'manifest.json'))
    write_json(ROOT/'manifest.json',manifest)
    (ROOT/'executed-source.py').write_bytes(Path(__file__).read_bytes())
    print('Prepared exact2048-prefix plus2048-extension;48freshworlds',flush=True)


def evaluate_endpoint(plan,arm,endpoint):
    out=ROOT/f'{arm}-{endpoint}';out.mkdir(exist_ok=False)
    checkpoint=Path(plan['reference_candidates'][arm]) if endpoint==plan['midpoint'] else ROOT/arm/'candidate.pt'
    brain=TerrariumSession(checkpoint_path=checkpoint,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    original.validation.configure(brain,'readout',plan['rates'])
    original.evaluate(brain,plan,out,arm)


def train(plan,arm):
    reference=TerrariumSession(checkpoint_path=Path(plan['reference_candidates'][arm]),
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    original.validation.configure(reference,'readout',plan['rates'])
    actual=None;counter=0;receipt={}
    load=original.load_brain;step=torch.optim.AdamW.step
    def capture(*args,**kwargs):
        nonlocal actual
        actual=load(*args,**kwargs)
        return actual
    def guarded(optimizer,*args,**kwargs):
        nonlocal counter,receipt
        result=step(optimizer,*args,**kwargs);counter+=1
        if counter==plan['midpoint']:
            receipt=same_state(actual,reference)
            torch.save(optimizer.state_dict(),ROOT/arm/'optimizer-midpoint.pt')
            write_json(ROOT/arm/'midpoint-check.json',receipt)
            print(arm,'midpoint exact',receipt,flush=True)
        if counter==plan['steps']:
            torch.save(optimizer.state_dict(),ROOT/arm/'optimizer-final.pt')
        return result
    # Reference construction consumes RNG; restore original model-init seed.
    torch.manual_seed(plan['seed'])
    with patch.object(original,'load_brain',capture),patch.object(torch.optim.AdamW,'step',guarded):
        original.train(plan,arm)
    current=json.loads((ROOT/arm/'training.json').read_text())
    previous=json.loads((Path(plan['previous_root'])/arm/'training.json').read_text())
    assert current['losses'][:plan['midpoint']]==previous['losses'], 'Replay loss trace mismatch'
    assert counter==plan['steps'] and receipt['all_model_tensors_exact']
    write_json(ROOT/arm/'replay-receipt.json',{**receipt,'prefix_loss_trace_exact':True,
        'prefix_steps':plan['midpoint'],'reference_candidate_sha256':sha256_file(Path(plan['reference_candidates'][arm])),
        'optimizer_midpoint_sha256':sha256_file(ROOT/arm/'optimizer-midpoint.pt'),
        'optimizer_final_sha256':sha256_file(ROOT/arm/'optimizer-final.pt')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['prepare','baseline','evaluate2048','train'])
    parser.add_argument('--arm',choices=['embedding','contextual']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());check(plan)
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='baseline':
            original.check(plan);out=ROOT/'parent';out.mkdir(exist_ok=False)
            original.evaluate(original.load_brain(plan),plan,out,'embedding')
        elif args.operation=='evaluate2048':
            original.check(plan);evaluate_endpoint(plan,args.arm,plan['midpoint'])
        else:
            assert args.arm is not None;train(plan,args.arm)


if __name__=='__main__':main()

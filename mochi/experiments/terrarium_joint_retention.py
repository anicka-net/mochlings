"""Experimental joint physiology features in unused body slots, with frozen head."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_joint_body import IndependentBodyHead
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/joint-retention-plan-20261014.json')
ROOT=Path('runs/joint-retention-20261014')
NATIVE_LOADER=retention.LOADER


def install(brain,head):
    assert bool(brain.speech_readout.use_care_body_categories)
    module=brain.speech_body_conditioner
    module.register_buffer('independent_weight',head.weight.detach().clone())
    module.register_buffer('independent_bias',head.bias.detach().clone())
    old=brain.speech_body_features
    def features(body):
        previous=old(body)
        bits=(body[...,1:3]*module.independent_weight+module.independent_bias)>=0
        code=F.one_hot(bits[...,0].long()+2*bits[...,1].long(),4).to(body.dtype)
        return torch.cat([previous[...,:7],code,previous[...,11:]],-1)
    with torch.no_grad():module[2].weight[:,7:11].zero_()
    brain.speech_body_features=features


def joint_parent(plan,reset=False):
    payload=torch.load(plan['joint_head'],map_location='cpu',weights_only=True)
    assert payload['family']=='independent'
    head=IndependentBodyHead();head.load_state_dict(payload['state_dict']);head.requires_grad_(False)
    brain=NATIVE_LOADER(plan,reset=False);install(brain,head)
    save=brain.save_bridge_checkpoint
    def experimental_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'joint_body_head_sha256':sha256_file(Path(plan['joint_head'])),
            'experimental_loader_required':True,'experimental_loader':'mochi.experiments.terrarium_joint_retention.load_joint'})
    brain.save_bridge_checkpoint=experimental_save
    return brain


def check_joint_buffers(plan,brain):
    expected=torch.load(plan['joint_head'],map_location='cpu',weights_only=True)['state_dict']
    for field in ['weight','bias']:
        assert torch.equal(getattr(brain.speech_body_conditioner,'independent_'+field),expected[field])


def load_joint(plan,path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['metadata']['joint_body_head_sha256']==sha256_file(Path(plan['joint_head']))
    assert payload['metadata']['experimental_loader_required'] is True
    brain=joint_parent(plan);brain.load_bridge_checkpoint(path);check_joint_buffers(plan,brain)
    return brain


def prepare(plan):
    retention.prepare(plan)
    child=ROOT/'joint';child.mkdir()
    for path in ROOT.iterdir():
        if path.is_file():(child/path.name).symlink_to(path.resolve())
    brain=joint_parent(plan);brain.eval();brain.requires_grad_(False)
    native=NATIVE_LOADER(plan,reset=False);native.eval();native.requires_grad_(False)
    cache=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    positions=torch.cat([torch.arange(512),torch.arange(len(cache['labels'])-512,len(cache['labels']))]);maxdiff=0.
    with torch.no_grad():
        for offset in range(0,len(positions),128):
            ids=positions[offset:offset+128];h,f,u=[cache[k][ids] for k in ['hidden','sensory','utterances']]
            a=native.speech_logits(h,f,u);b=brain.speech_logits(h,f,u)
            assert torch.equal(a,b);maxdiff=max(maxdiff,float((a-b).abs().max()))
    checkpoint=ROOT/'joint-initial.pt';brain.save_bridge_checkpoint(checkpoint)
    preserved=original.validation.check_payload(plan['parent'],checkpoint,'readout')
    restored=load_joint(plan,checkpoint);restored.eval();restored.requires_grad_(False)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    try:NATIVE_LOADER({**plan,'parent':str(checkpoint)},reset=False)
    except ValueError as error:rejected=str(error)
    else:raise AssertionError('Joint features require the explicit experimental loader')
    episodes=json.loads(Path(plan['original_fixture']).read_text())[:3]
    archived=json.loads(Path(plan['initial_original_archive']).read_text())[:3]
    replay=evaluate(restored,episodes)
    assert [t['generated'] for ep in replay for t in ep['turns']]==[t['generated'] for ep in archived for t in ep['turns']]
    write_json(ROOT/'feature-preflight.json',{'initial_training_token_logits_exact':len(positions),'max_logit_difference':maxdiff,
        'preserved_payload_tensors':len(preserved),'all_initial_states_roundtrip_exact':True,'original_initial_replays_exact':15,
        'ordinary_loader_rejection':rejected,'joint_head_buffers_exact':True,'initial_checkpoint_sha256':sha256_file(checkpoint),
        'scope':'Function-preserving initialization/serialization only; post-training dialogue gates remain necessary.'})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['joint_retention_source_sha256']
    assert json.loads(Path(plan['joint_feasibility']).read_text())['feasibility_passed']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation in ['prepare','train']:
            with patch.object(retention,'LOADER',joint_parent):
                if args.operation=='prepare':prepare(plan)
                else:
                    readout.train(plan,'joint')
                    brain=load_joint(plan,ROOT/'joint/embedding/candidate.pt');check_joint_buffers(plan,brain)
        else:
            original.check(plan);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            parent=plan['parent'] if args.operation=='initial' else plan['native_candidate']
            original.evaluate(NATIVE_LOADER({**plan,'parent':parent},reset=False),plan,out,'embedding')


if __name__=='__main__':main()

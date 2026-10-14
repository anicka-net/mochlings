"""Experimental wider speech readout, with explicit non-default checkpoint loader."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_readout_width import expand
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/wide-retention-plan-20261014.json')
ROOT=Path('runs/wide-retention-20261014')
NATIVE_LOADER=retention.LOADER


def wide_parent(plan,reset=False):
    brain=NATIVE_LOADER(plan,reset=False)
    expand(brain,plan['speech_width'],plan['expansion_seed'])
    save=brain.save_bridge_checkpoint
    def experimental_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'speech_readout_width':plan['speech_width'],
            'experimental_loader_required':True,'experimental_loader':'mochi.experiments.terrarium_wide_retention.load_wide'})
    brain.save_bridge_checkpoint=experimental_save
    return brain


def load_wide(plan,path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['metadata']['speech_readout_width']==plan['speech_width']
    assert payload['metadata']['experimental_loader_required'] is True
    brain=wide_parent(plan);brain.load_bridge_checkpoint(path)
    return brain


def prepare(plan):
    retention.prepare(plan)
    child=ROOT/'wide';child.mkdir()
    for path in ROOT.iterdir():
        if path.is_file():(child/path.name).symlink_to(path.resolve())
    brain=wide_parent(plan);brain.eval();brain.requires_grad_(False)
    checkpoint=ROOT/'expanded-initial.pt';brain.save_bridge_checkpoint(checkpoint)
    restored=load_wide(plan,checkpoint);restored.eval();restored.requires_grad_(False)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    try:NATIVE_LOADER({**plan,'parent':str(checkpoint)},reset=False)
    except ValueError as error:rejected=str(error)
    else:raise AssertionError('Wider checkpoint must require its explicit experimental loader')
    episodes=json.loads(Path(plan['original_fixture']).read_text())[:3]
    archived=json.loads(Path(plan['initial_original_archive']).read_text())[:3]
    replay=evaluate(restored,episodes)
    assert [t['generated'] for ep in replay for t in ep['turns']]==[t['generated'] for ep in archived for t in ep['turns']]
    write_json(ROOT/'serialization-preflight.json',{'all_expanded_states_roundtrip_exact':True,
        'ordinary_loader_rejected_wide_payload':rejected,'original_initial_replays_exact':15,
        'initial_checkpoint_sha256':sha256_file(checkpoint),'scope':'Initialization/experimental serialization only; does not guarantee post-training retention.'})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['wide_retention_source_sha256']
    preflight=json.loads(Path(plan['width_preflight']).read_text());assert preflight['feasibility_passed']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation in ['prepare','train']:
            with patch.object(retention,'LOADER',wide_parent):
                if args.operation=='prepare':prepare(plan)
                else:readout.train(plan,'wide')
        else:
            original.check(plan);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            parent=plan['parent'] if args.operation=='initial' else plan['native_candidate']
            original.evaluate(NATIVE_LOADER({**plan,'parent':parent},reset=False),plan,out,'embedding')


if __name__=='__main__':main()

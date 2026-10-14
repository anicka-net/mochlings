"""Matched CE recovery from independently fitted continuous word conditioning."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original

PLAN=Path('research/tasks/projection-recovery-20261014.json')
ROOT=Path('runs/projection-recovery-20261014')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','initial','native']);args=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['projection_recovery_source_sha256']
    assert json.loads(Path(p['projection_result']).read_text())['preflight_passed']
    torch.set_num_threads(p['threads']);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':
            retention.prepare(p);child=ROOT/'recovery';child.mkdir()
            for f in ROOT.iterdir():
                if f.is_file():(child/f.name).symlink_to(f.resolve())
        elif args.operation=='train':readout.train(p,'recovery')
        else:
            original.check(p);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            parent=p['parent'] if args.operation=='initial' else p['native_candidate']
            original.evaluate(retention.LOADER({**p,'parent':parent}),p,out,'embedding')

if __name__=='__main__':main()

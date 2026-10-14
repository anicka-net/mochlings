"""Fresh whole-episode evaluation of a frozen ordinary conditioning projection."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original

PLAN=Path('research/tasks/projection-validation-20261014.json')
ROOT=Path('runs/projection-validation-20261014')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','projected','initial','native']);args=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p)
    assert sha256_file(Path(__file__))==p['projection_validation_source_sha256']
    assert json.loads(Path(p['projection_result']).read_text())['preflight_passed']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':retention.prepare(p)
        else:
            original.check(p);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            parent=p['parent'] if args.operation=='initial' else p[args.operation+'_candidate']
            original.evaluate(retention.LOADER({**p,'parent':parent}),p,out,'embedding')

if __name__=='__main__':main()

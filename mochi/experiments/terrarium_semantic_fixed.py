"""Matched frozen-prototype control; identical runtime and shared fresh fixture."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_semantic_auxiliary as experiment
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/semantic-fixed-20261014.json')
ROOT=Path('runs/semantic-fixed-20261014')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train']);a=parser.parse_args()
    p=json.loads(PLAN.read_text());experiment.retention.check(p);assert sha256_file(Path(__file__))==p['semantic_fixed_source_sha256']
    assert p['prototype_rate']==0
    if a.operation=='prepare':
        source=Path(p['matched_source_root']);ROOT.mkdir(exist_ok=False)
        for f in source.iterdir():
            if f.is_file() and f.name!='manifest.json':(ROOT/f.name).symlink_to(f.resolve())
        manifest=json.loads((source/'manifest.json').read_text());manifest['plan_sha256']=sha256_file(PLAN);write_json(ROOT/'manifest.json',manifest)
        child=ROOT/'semantic';child.mkdir()
        for f in ROOT.iterdir():
            if f.is_file():(child/f.name).symlink_to(f.resolve())
    else:
        with patch.object(experiment,'ROOT',ROOT),patch.object(experiment,'PLAN',PLAN):experiment.main()

if __name__=='__main__':main()

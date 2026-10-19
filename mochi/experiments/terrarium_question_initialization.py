"""Matched preserved-versus-zeroed word-conditioner initialization, CPU only."""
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

PLAN=Path('research/tasks/question-initialization-plan-20261013.json')
ROOT=Path('runs/question-initialization-20261013')


def load_preserved(plan,reset=False):
    # ponytail: reuse the original loader; this experiment changes one initializer.
    return original_loader(plan,reset=False)


original_loader=original.load_brain


def check(plan):
    assert sha256_file(Path(__file__))==plan['initialization_source_sha256']
    for path,expected in plan['input_sha256'].items():assert sha256_file(Path(path))==expected,path


def prepare(plan):
    ROOT.mkdir(exist_ok=False);old=Path(plan['previous_root'])
    files=['rehearsal-rows.json','contrast-rows.json','cache-receipts.json','schedule.json','contrast-schedule.json']
    files += [f'{arm}-{pool}-cache.pt' for arm in ['embedding','contextual'] for pool in ['rehearsal','contrast']]
    for name in files:(ROOT/name).symlink_to((old/name).resolve())
    def strings(x):
        if isinstance(x,str):yield ' '.join(x.lower().strip().rstrip('.!?').split())
        elif isinstance(x,dict):
            for v in x.values():yield from strings(v)
        elif isinstance(x,list):
            for v in x:yield from strings(v)
    used=set(strings(PHRASES))
    for p in plan['prior_phrase_plans']:used.update(strings(json.loads(Path(p).read_text())))
    fresh=list(strings(plan['development_phrases']));assert len(fresh)==len(set(fresh)) and not used.intersection(fresh)
    phrases=deepcopy(PHRASES);phrases['development']=plan['development_phrases']
    session=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(phrases):episodes=make_episodes(session,plan['development_seeds'],'development')
    write_json(ROOT/'development.json',episodes);files.append('development.json')
    preserved=original_loader(plan,reset=False);neutral=original_loader(plan,reset=True)
    left,right=preserved.state_dict(),neutral.state_dict()
    changed=[k for k in left if not torch.equal(left[k],right[k])]
    assert changed==['speech_utterance_conditioner.weight'],changed
    checks={}
    receipts=json.loads((ROOT/'cache-receipts.json').read_text())
    for pool in ['rehearsal','contrast']:
        data=original.rows(pool);path=ROOT/f'embedding-{pool}-cache.pt'
        assert sha256_file(path)==receipts[f'embedding-{pool}']['sha256']
        cache=torch.load(path,map_location='cpu',weights_only=True)
        indices=original.response_indices(preserved,data,cache['labels'])
        checks[pool]=original.history.verify_cache(preserved,data,cache,indices)
    write_json(ROOT/'initialization-check.json',{'only_changed_tensor':changed,
        'preserved_word_norm':float(preserved.speech_utterance_conditioner.weight.detach().norm()),
        'neutral_word_norm':float(neutral.speech_utterance_conditioner.weight.detach().norm()),
        'all_other_state_tensors_exact':True,'cache_gradient_checks':checks})
    manifest=json.loads((old/'manifest.json').read_text())
    manifest.update(plan_sha256=sha256_file(PLAN),sha256={f:sha256_file(ROOT/f) for f in files})
    write_json(ROOT/'manifest.json',manifest)
    (ROOT/'executed-source.py').write_bytes(Path(__file__).read_bytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','baseline','neutral','train'])
    args=parser.parse_args();plan=json.loads(PLAN.read_text());check(plan)
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation in ['baseline','neutral']:
            original.check(plan);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            path=plan['parent'] if args.operation=='baseline' else plan['neutral_candidate']
            brain=TerrariumSession(checkpoint_path=path,habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.validation.configure(brain,'readout',plan['rates']);original.evaluate(brain,plan,out,'embedding')
        else:
            with patch.object(original,'load_brain',load_preserved):original.train(plan,'embedding')


if __name__=='__main__':main()

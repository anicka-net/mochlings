"""Training-only soft canonical-conditioning retention, with unchanged inference."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/soft-retention-plan-20261014.json')
ROOT = Path('runs/soft-retention-20261014')


def penalty(weight, initial, features):
    return ((weight-initial) @ features.T).square().mean()


def train(plan):
    protection = torch.load(ROOT/'protection.pt',map_location='cpu',weights_only=True)
    initial = protection['initial']; features = protection['protected_features'].to(initial.dtype)
    cached = history.cache_loss; live = history.loss
    def regularization(brain):
        return plan['retention_penalty'] * penalty(brain.speech_utterance_conditioner.weight,initial,features)
    def cache_loss(brain,*args,**kwargs): return cached(brain,*args,**kwargs)+regularization(brain)
    def live_loss(brain,*args,**kwargs): return live(brain,*args,**kwargs)+regularization(brain)
    with patch.object(history,'cache_loss',cache_loss),patch.object(history,'loss',live_loss):
        retention.train(plan,'plain')
    checkpoint = ROOT/'plain/embedding/candidate.pt'
    brain = retention.TerrariumSession(checkpoint_path=checkpoint,habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    with torch.no_grad(): value = float(regularization(brain))
    write_json(ROOT/'soft-retention-receipt.json',{'coefficient':plan['retention_penalty'],
        'definition':'coefficient * mean(((W - W_parent) @ canonical_training_features.T)^2)',
        'final_penalty':value,'candidate_sha256':sha256_file(checkpoint),
        'scope':'Training-only; inference, data, other parameters and empirical acceptance gates unchanged.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['prepare','train','control','baseline']); args = parser.parse_args()
    plan = json.loads(PLAN.read_text()); retention.check(plan)
    assert sha256_file(Path(__file__)) == plan['soft_retention_source_sha256']
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare': retention.prepare(plan)
        elif args.operation=='train': train(plan)
        else:
            original.check(plan); out = ROOT/args.operation; out.mkdir(exist_ok=False)
            brain = retention.LOADER(plan) if args.operation=='baseline' else retention.TerrariumSession(checkpoint_path=plan['control_candidate'],habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain,plan,out,'embedding')


if __name__=='__main__': main()

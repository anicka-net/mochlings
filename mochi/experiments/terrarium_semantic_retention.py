"""Training-only alignment of paraphrase conditioning to familiar question types."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_soft_retention as soft
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_dialogue import PHRASES
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/semantic-retention-plan-20261014.json')
ROOT=Path('runs/semantic-retention-20261014')


def alignment_penalty(weight,features,targets):
    return (weight@features.T-targets).square().mean()


def prepare(plan):
    retention.prepare(plan)
    brain=retention.LOADER(plan)
    groups=defaultdict(set)
    for name in ['rehearsal','contrast']:
        for row in original.rows(name):groups[row['question']].add(row['kind'])
    assert all(len(kinds)==1 for kinds in groups.values())
    canonical={('clarify' if kind=='ambiguous' else kind):qs for kind,qs in PHRASES['train'].items()}
    known={q for qs in canonical.values() for q in qs}
    questions=[(q,next(iter(kinds))) for q,kinds in sorted(groups.items()) if q not in known]
    assert all(kind in canonical for q,kind in questions)
    features=[];targets=[]
    with torch.no_grad():
        for field in ['question','previous_question']:
            refs={kind:brain.speech_utterance_features([{field:q} for q in qs]).mean(0) for kind,qs in canonical.items()}
            for q,kind in questions:
                features.append(brain.speech_utterance_features([{field:q}])[0])
                targets.append(brain.speech_utterance_conditioner(refs[kind]))
        features=torch.stack(features);targets=torch.stack(targets).T.contiguous()
        before=float(alignment_penalty(brain.speech_utterance_conditioner.weight,features,targets))
    torch.save({'features':features,'targets':targets},ROOT/'semantic-targets.pt')
    write_json(ROOT/'semantic-targets-receipt.json',{'unique_training_questions':len(groups),'noncanonical_questions':len(questions),
        'canonical_questions':len(known),'feature_shape':list(features.shape),'target_shape':list(targets.shape),
        'initial_alignment_mse':before,'target_sha256':sha256_file(ROOT/'semantic-targets.pt'),
        'scope':'Only legitimate training question strings/type annotations, no body/world/answer truth or consumed development rows. Both current and previous words independently. Parent canonical within-type means are frozen targets; no runtime type labels.'})
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name in ['semantic-targets.pt','semantic-targets-receipt.json']:manifest['sha256'][name]=sha256_file(ROOT/name)
    write_json(ROOT/'manifest.json',manifest)
    for variant in ['plain','anchored']:
        for name in ['semantic-targets.pt','semantic-targets-receipt.json']:(ROOT/variant/name).symlink_to((ROOT/name).resolve())
        (ROOT/variant/'manifest.json').write_bytes((ROOT/'manifest.json').read_bytes())


def train(plan):
    p=torch.load(ROOT/'protection.pt',map_location='cpu',weights_only=True)
    a=torch.load(ROOT/'semantic-targets.pt',map_location='cpu',weights_only=True)
    initial=p['initial'];features=p['protected_features'].to(initial.dtype)
    cached=history.cache_loss;live=history.loss
    def regularization(brain):
        w=brain.speech_utterance_conditioner.weight
        return plan['retention_penalty']*soft.penalty(w,initial,features)+plan['semantic_penalty']*alignment_penalty(w,a['features'],a['targets'])
    def cache_loss(brain,*args,**kwargs):return cached(brain,*args,**kwargs)+regularization(brain)
    def live_loss(brain,*args,**kwargs):return live(brain,*args,**kwargs)+regularization(brain)
    with patch.object(history,'cache_loss',cache_loss),patch.object(history,'loss',live_loss):retention.train(plan,'plain')
    brain=retention.TerrariumSession(checkpoint_path=ROOT/'plain/embedding/candidate.pt',habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    with torch.no_grad():
        w=brain.speech_utterance_conditioner.weight
        write_json(ROOT/'objective-receipt.json',{'retention_coefficient':plan['retention_penalty'],'semantic_coefficient':plan['semantic_penalty'],
            'canonical_mse':float(soft.penalty(w,initial,features)),'alignment_mse':float(alignment_penalty(w,a['features'],a['targets']))})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','train','control','baseline']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['semantic_retention_source_sha256']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='train':train(plan)
        else:
            original.check(plan);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            brain=retention.LOADER(plan) if args.operation=='baseline' else retention.TerrariumSession(checkpoint_path=plan['control_candidate'],habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain,plan,out,'embedding')


if __name__=='__main__':main()

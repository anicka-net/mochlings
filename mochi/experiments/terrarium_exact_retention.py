"""Protect true full-vocabulary decision margins without gold-logit anchoring."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_decision_retention as core
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/exact-retention-plan-20261016.json')
ROOT=Path('runs/exact-retention-20261016')


def exact_penalty(bank,correction,labels,protected,outside_max,margin):
    scores=bank[protected]+correction[protected];targets=labels[protected]
    gold=scores.gather(1,targets[:,None]).squeeze(1)
    bank_rival=scores.scatter(1,targets[:,None],-torch.inf).max(1).values
    rival=torch.maximum(bank_rival,outside_max[protected])
    return torch.relu(margin-(gold-rival)).square().sum()


def prepare(p):
    ROOT.mkdir(exist_ok=False);source=Path(p['reuse_root'])
    for f in source.iterdir():
        if f.is_file() and f.name not in ['manifest.json','warmstart-preflight.json','comparison-gate.json']:(ROOT/f.name).symlink_to(f.resolve())
    for arm in ['retained','unconstrained']:
        out=ROOT/arm;out.mkdir()
        for name in ['added-rows.json','added-cache.pt','added-fit-inputs.pt']:(out/name).symlink_to((source/arm/name).resolve())
    # Coefficient-zero reference: same saved warmstart, base objective, data,
    # optimizer and budget. It is reused explicitly, not a fresh compute match.
    for name in ['candidate.pt','head-fit.pt','optimizer-final.pt','optimization-receipt.json']:(ROOT/'unconstrained'/name).symlink_to((source/'unconstrained'/name).resolve())
    brain=core.study.gated.load_gated(p,Path(p['baseline_candidate']))
    ids=brain.speech_readout.gated_token_ids;maxima=[];normalizers=[]
    with torch.no_grad():
        for subset in ['rehearsal','contrast']:
            cache=torch.load(ROOT/f'embedding-{subset}-cache.pt',map_location='cpu',weights_only=True)
            for start in range(0,len(cache['labels']),128):
                scores=brain.speech_logits(cache['hidden'][start:start+128],cache['sensory'][start:start+128],cache['utterances'][start:start+128]).double()
                scores[:,ids]=-torch.inf
                maxima.append(scores.max(1).values);normalizers.append(torch.logsumexp(scores,1))
    outside=torch.cat(maxima);reference=torch.load(p['old_fit_inputs'],map_location='cpu',weights_only=True)['outside']
    assert torch.equal(torch.cat(normalizers),reference)
    torch.save(outside,ROOT/'outside-max.pt')
    assert sha256_file(ROOT/'decision-constraints.pt')==sha256_file(source/'decision-constraints.pt')
    assert sha256_file(ROOT/'development.json')==sha256_file(source/'development.json')
    write_json(ROOT/'manifest.json',{'plan_sha256':sha256_file(PLAN),'outside_max_sha256':sha256_file(ROOT/'outside-max.pt'),'tokens':len(outside),'all_outside_logsumexp_exact_old_cache':True,'reused_warmstart_sha256':sha256_file(Path(p['warmstart_candidate'])),'reused_coefficient_zero_candidate_sha256':sha256_file(ROOT/'unconstrained/candidate.pt'),'reused_fresh_fixture_sha256':sha256_file(ROOT/'development.json')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','gates','score']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    core.study.cal.retention.check(p)
    for f,digest in {**p['decision_input_sha256'],**p['slack_input_sha256'],**p['exact_input_sha256']}.items():assert sha256_file(Path(f))==digest,f
    assert not any(Path(p['reuse_root']).rglob('*fresh*transcript*.json'))
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(core,'ROOT',ROOT),patch.object(core,'PLAN',PLAN),patch.object(core.study.cal.original,'ROOT',ROOT),patch.object(core.study.cal.original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':
            assert sha256_file(ROOT/'outside-max.pt')==json.loads((ROOT/'manifest.json').read_text())['outside_max_sha256']
            outside=torch.load(ROOT/'outside-max.pt',map_location='cpu',weights_only=True)
            def penalty(bank,correction,labels,protected,baseline_gold,margin):return exact_penalty(bank,correction,labels,protected,outside,margin)
            with patch.object(core,'decision_penalty',penalty):core.train({**p,'baseline_candidate':p['warmstart_candidate']},'retained')
        elif a.operation=='gates':
            for arm in ['unconstrained','retained']:core.gates(p,arm)
        else:
            assert json.loads((ROOT/'retained/final-gate.json').read_text())['passed']
            arms=['baseline','retained']
            if json.loads((ROOT/'unconstrained/final-gate.json').read_text())['passed']:arms.append('unconstrained')
            for arm in arms:
                out=ROOT/arm;out.mkdir(exist_ok=True);path=Path(p['baseline_candidate']) if arm=='baseline' else out/'candidate.pt'
                core.study.cal.original.evaluate(core.study.gated.load_gated(p,path),p,out,'embedding')


if __name__=='__main__':main()

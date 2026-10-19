"""Experimental channel-wise conditioning of the direct hidden skip; no text routing."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_dialogue import evaluate
from mochi.experiments.terrarium_repair import write_json
from mochi.experiments.terrarium_width_recovery import check_expanded_payload

PLAN=Path('research/tasks/skip-gating-plan-20261014.json')
ROOT=Path('runs/skip-gating-20261014')
NATIVE_LOADER=retention.LOADER
CONFIGURE=readout.CONFIGURE
CHECK_PAYLOAD=original.validation.check_payload


def skip_adjustment(hidden,condition,gate):
    shift=torch.tanh(gate(F.layer_norm(condition,(condition.shape[-1],))))
    if hidden.ndim==3:shift=shift.unsqueeze(1)
    return hidden*shift


def residual(brain,modules,hidden,features,utterances):
    world=modules.speech_readout_conditioner(features)+modules.speech_body_conditioner[2](brain.speech_body_features(features[...,:4]))
    condition=world+modules.speech_utterance_conditioner(utterances)
    adjustment=skip_adjustment(hidden,condition,modules.speech_readout.skip_gate)
    if hidden.ndim==3:condition=condition.unsqueeze(1)
    delta=modules.speech_readout[2](modules.speech_readout[1](modules.speech_readout[0](hidden)+condition))
    # Effective residual includes the changed direct skip, so retention matches
    # the full pre-vocabulary function rather than an incomparable raw delta.
    return delta+adjustment


def install(brain):
    gate=nn.Linear(64,512,device='cpu')
    with torch.no_grad():gate.weight.zero_();gate.bias.zero_()
    brain.speech_readout.add_module('skip_gate',gate)
    def logits(hidden,features,utterances=None):
        assert utterances is not None
        return brain.model.get_output_embeddings()(hidden+residual(brain,brain,hidden,features,utterances))
    brain.speech_logits=logits


def gated_parent(plan,reset=False):
    # Native construction configures before the experimental parameter exists.
    with patch.object(original.validation,'configure',CONFIGURE):
        brain=NATIVE_LOADER(plan,reset=False)
    install(brain)
    save=brain.save_bridge_checkpoint
    def experimental_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'experimental_loader_required':True,
            'experimental_loader':'mochi.experiments.terrarium_skip_gating.load_gated','conditional_skip_gate':True})
    brain.save_bridge_checkpoint=experimental_save
    return brain


def load_gated(plan,path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['metadata']['conditional_skip_gate'] is True and payload['metadata']['experimental_loader_required'] is True
    brain=gated_parent(plan);brain.load_bridge_checkpoint(path);return brain


def configure(brain,arm,rates):
    groups=CONFIGURE(brain,arm,rates);gate=list(brain.speech_readout.skip_gate.parameters())
    for group in groups:group['params']=[p for p in group['params'] if all(p is not g for g in gate)]
    return groups+[{'params':gate,'lr':rates['skip_gate']}]


def check_payload(parent,candidate,arm):
    # Keep original protected-payload checks; only declared +33280 bridge count changes.
    with patch.object(original.validation,'check_payload',CHECK_PAYLOAD):
        return check_expanded_payload(parent,ROOT/'gated-initial.pt',candidate,33280)


def prepare(plan):
    retention.prepare(plan);child=ROOT/'gated';child.mkdir()
    for p in ROOT.iterdir():
        if p.is_file():(child/p.name).symlink_to(p.resolve())
    brain=gated_parent(plan);brain.eval();native=NATIVE_LOADER(plan,reset=False);native.eval()
    cache=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    ids=torch.cat([torch.arange(512),torch.arange(len(cache['labels'])-512,len(cache['labels']))])
    with torch.no_grad():
        for start in range(0,len(ids),128):
            h,f,u=[cache[k][ids[start:start+128]] for k in ['hidden','sensory','utterances']]
            assert torch.equal(native.speech_logits(h,f,u),brain.speech_logits(h,f,u))
    path=ROOT/'gated-initial.pt';brain.save_bridge_checkpoint(path)
    preserved=check_payload(plan['parent'],path,'readout');restored=load_gated(plan,path)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    try:NATIVE_LOADER({**plan,'parent':str(path)},reset=False)
    except ValueError as e:rejection=str(e)
    else:raise AssertionError('Ordinary loader must reject conditional skip gate')
    replay=evaluate(restored,json.loads(Path(plan['original_fixture']).read_text())[:3])
    archive=json.loads(Path(plan['initial_original_archive']).read_text())[:3]
    assert [t['generated'] for e in replay for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
    configure(brain,'readout',plan['rates']);assert sum(p.numel() for p in brain.parameters() if p.requires_grad)==174912
    write_json(ROOT/'feature-preflight.json' ,{'initial_token_logits_exact':1024,'initial_replies_exact':15,'all_states_roundtrip_exact':True,
        'protected_payload_tensors':len(preserved),'added_trainable_parameters':33280,'trainable_parameters':174912,'ordinary_loader_rejection':rejection})
    import time,statistics
    with torch.no_grad():
        h,f,u=[cache[k][:1] for k in ['hidden','sensory','utterances']]
        for _ in range(20):native.speech_logits(h,f,u);brain.speech_logits(h,f,u)
        timings={'native':[],'gated':[]}
        for _ in range(7):
            for name,model in [('native',native),('gated',brain)]:
                start=time.perf_counter()
                for _ in range(50):model.speech_logits(h,f,u)
                timings[name].append((time.perf_counter()-start)/50)
    medians={k:statistics.median(v) for k,v in timings.items()}
    write_json(ROOT/'cpu-preflight.json',{'seconds':timings,'medians':medians,'overhead_ratio':medians['gated']/medians['native'],'added_tensor_bytes':33280*4,'device':'cpu','threads':2,'scope':'Single-token full speech_logits from cached hidden/features only; not complete ancestor forward or reply generation.'})
    assert medians['gated']<=plan['maximum_single_token_seconds'] and medians['gated']/medians['native']<=plan['maximum_overhead_ratio']



def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan);assert sha256_file(Path(__file__))==plan['skip_gating_source_sha256']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation in ['prepare','train']:
            with patch.object(retention,'LOADER',gated_parent),patch.object(readout,'CONFIGURE',configure),patch.object(readout,'residual',residual),patch.object(original.validation,'check_payload',check_payload):
                if args.operation=='prepare':prepare(plan)
                else:readout.train(plan,'gated')
        else:
            original.check(plan);out=ROOT/args.operation;out.mkdir(exist_ok=False)
            parent=plan['parent'] if args.operation=='initial' else plan['native_candidate']
            original.evaluate(NATIVE_LOADER({**plan,'parent':parent},reset=False),plan,out,'embedding')

if __name__=='__main__':main()

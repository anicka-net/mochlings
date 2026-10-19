"""Function-preserving speech-only expansion and CPU feasibility; no training."""
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import torch
from torch import nn
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_readout_retention import residual
from mochi.experiments.terrarium_speech_adapter import TRAINED,configure
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/readout-width-preflight-20261014.json')
ROOT=Path('runs/readout-width-preflight-20261014')


def expand(brain,width,seed):
    old_width=brain.speech_readout[0].out_features
    if width<=old_width:raise ValueError('Expansion must increase speech width')
    def rows(layer):
        new=nn.Linear(layer.in_features,width,bias=layer.bias is not None,device=layer.weight.device,dtype=layer.weight.dtype)
        new.weight[:old_width].copy_(layer.weight)
        if layer.bias is not None:new.bias[:old_width].copy_(layer.bias)
        return new
    # Local initialization cannot perturb sampling or an experiment's RNG.
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(seed)
        brain.speech_readout[0]=rows(brain.speech_readout[0])
        old=brain.speech_readout[2]
        new=nn.Linear(width,old.out_features,bias=old.bias is not None,device=old.weight.device,dtype=old.weight.dtype)
        new.weight.zero_();new.weight[:,:old_width].copy_(old.weight)
        if old.bias is not None:new.bias.copy_(old.bias)
        brain.speech_readout[2]=new
        brain.speech_readout_conditioner=rows(brain.speech_readout_conditioner)
        brain.speech_body_conditioner[2]=rows(brain.speech_body_conditioner[2])
        brain.speech_utterance_conditioner=rows(brain.speech_utterance_conditioner)


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(2)
    brain=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval();brain.requires_grad_(False)
    untouched={k:v.clone() for k,v in brain.state_dict().items() if k.split('.')[0] not in TRAINED or k.startswith('speech_body_conditioner.0.')}
    modules=SimpleNamespace(**{name:deepcopy(getattr(brain,name)).requires_grad_(False) for name in TRAINED})
    native_count=sum(p.numel() for name in TRAINED for p in getattr(brain,name).parameters())
    cache=torch.load(plan['cache'],map_location='cpu',weights_only=True)
    indices=torch.cat([torch.arange(plan['edge_tokens']),torch.arange(len(cache['labels'])-plan['edge_tokens'],len(cache['labels']))])
    selected={k:v[indices] for k,v in cache.items()};del cache
    def logits(parts,data):return brain.model.get_output_embeddings()(data['hidden']+residual(brain,parts,data['hidden'],data['sensory'],data['utterances']))
    with torch.no_grad():
        sample={k:v[:3] for k,v in selected.items()}
        assert torch.equal(logits(modules,sample),brain.speech_logits(sample['hidden'],sample['sensory'],sample['utterances']))
    state=torch.random.get_rng_state();expand(brain,plan['width'],plan['seed']);assert torch.equal(torch.random.get_rng_state(),state)
    brain.eval();brain.requires_grad_(False)
    expanded_count=sum(p.numel() for name in TRAINED for p in getattr(brain,name).parameters())
    differences=[];argmax_exact=True
    with torch.no_grad():
        for start in range(0,len(indices),128):
            batch={k:v[start:start+128] for k,v in selected.items()}
            a=logits(modules,batch);b=logits(brain,batch)
            differences.append(float((a-b).abs().max()));argmax_exact &= torch.equal(a.argmax(-1),b.argmax(-1))
        sample={k:v[:plan['benchmark_tokens']] for k,v in selected.items()};timings={'native':[],'expanded':[]}
        for _ in range(plan['warmups']):logits(modules,sample);logits(brain,sample)
        for iteration in range(plan['repeats']):
            order=[('native',modules),('expanded',brain)]
            if iteration%2:order.reverse()
            for name,parts in order:
                start=time.perf_counter();logits(parts,sample);timings[name].append(time.perf_counter()-start)
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in untouched.items())
    medians={k:statistics.median(v) for k,v in timings.items()};ratio=medians['expanded']/medians['native']
    added_bytes=(expanded_count-native_count)*4
    passed=argmax_exact and max(differences)<=plan['maximum_logit_difference'] and ratio<=plan['maximum_decoder_median_ratio'] and added_bytes<=plan['maximum_added_parameter_bytes']
    ROOT.mkdir(exist_ok=False)
    write_json(ROOT/'results.json',{'native_speech_parameters_including_frozen_trunk':native_count,'expanded_speech_parameters_including_frozen_trunk':expanded_count,
        'added_fp32_parameter_bytes':added_bytes,'max_logit_abs_difference':max(differences),'argmax_exact':argmax_exact,
        'tokens_checked':len(indices),'all_other_states_exact':True,'rng_preserved':True,'decoder_timings_seconds':timings,'median_seconds':medians,
        'decoder_median_ratio':ratio,'feasibility_passed':passed,'protocol_sha256':sha256_file(PLAN),'scope':plan['claim_boundary']})
    print('passed',passed,'argmax',argmax_exact,'maxdiff',max(differences),'addedbytes',added_bytes,'ratio',ratio,flush=True)


if __name__=='__main__':main()

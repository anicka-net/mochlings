"""Zero-initialized continuous word-condition residual before world fusion."""
import argparse
import json
import statistics
import time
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
from mochi.experiments.terrarium_width_recovery import check_expanded_payload
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/nonlinear-words-plan-20261015.json')
ROOT=Path('runs/nonlinear-words-20261015')
NATIVE_LOADER=retention.LOADER
CHECK_PAYLOAD=original.validation.check_payload
CURRENT_BRAIN=None


class NonlinearWords(nn.Module):
    def __init__(self,linear):
        super().__init__();self.weight=linear.weight
        self.mlp=nn.Sequential(nn.Linear(1024,64,device='cpu'),nn.Tanh(),nn.Linear(64,64,bias=False,device='cpu'))
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self,words):return F.linear(words,self.weight)+self.mlp(words)


def nonlinear_parent(plan,reset=False):
    global CURRENT_BRAIN
    brain=NATIVE_LOADER(plan,reset=False)
    brain.speech_utterance_conditioner=NonlinearWords(brain.speech_utterance_conditioner)
    save=brain.save_bridge_checkpoint
    def experimental_save(path,extra_meta=None):
        save(path,extra_meta={**(extra_meta or {}),'experimental_loader_required':True,
            'experimental_loader':'mochi.experiments.terrarium_nonlinear_words.load_nonlinear','nonlinear_word_conditioning':True})
    brain.save_bridge_checkpoint=experimental_save;CURRENT_BRAIN=brain;return brain


def load_nonlinear(plan,path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['metadata']['nonlinear_word_conditioning'] and payload['metadata']['experimental_loader_required']
    brain=nonlinear_parent(plan);brain.load_bridge_checkpoint(path);return brain


def check_payload(parent,candidate,arm):
    with patch.object(original.validation,'check_payload',CHECK_PAYLOAD):
        return check_expanded_payload(parent,ROOT/'nonlinear-initial.pt',candidate,69696)


def prepare(plan):
    retention.prepare(plan);child=ROOT/'nonlinear';child.mkdir()
    for f in ROOT.iterdir():
        if f.is_file():(child/f.name).symlink_to(f.resolve())
    brain=nonlinear_parent(plan).eval();native=NATIVE_LOADER(plan,reset=False).eval()
    cache=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    ids=torch.cat([torch.arange(512),torch.arange(len(cache['labels'])-512,len(cache['labels']))])
    with torch.no_grad():
        for start in range(0,len(ids),128):
            h,f,u=[cache[k][ids[start:start+128]] for k in ['hidden','sensory','utterances']]
            assert torch.equal(brain.speech_logits(h,f,u),native.speech_logits(h,f,u))
    path=ROOT/'nonlinear-initial.pt';brain.save_bridge_checkpoint(path)
    preserved=check_payload(plan['parent'],path,'readout');restored=load_nonlinear(plan,path)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in brain.state_dict().items())
    try:NATIVE_LOADER({**plan,'parent':str(path)},reset=False)
    except ValueError as e:rejection=str(e)
    else:raise AssertionError('Native loader must reject new nonlinear word keys')
    replies=evaluate(restored,json.loads(Path(plan['original_fixture']).read_text())[:3])
    archive=json.loads(Path(plan['initial_original_archive']).read_text())[:3]
    assert [t['generated'] for e in replies for t in e['turns']]==[t['generated'] for e in archive for t in e['turns']]
    readout.CONFIGURE(brain,'readout',plan['rates'])
    assert sum(v.numel() for v in brain.parameters() if v.requires_grad)==211328
    write_json(ROOT/'feature-preflight.json',{'initial_token_logits_exact':1024,'initial_replies_exact':15,
        'all_state_roundtrip_exact':True,'protected_payload_tensors':len(preserved),'trainable_parameters':211328,
        'added_parameters':69696,'ordinary_loader_rejection':rejection})
    timings={'native':[],'nonlinear':[]}
    with torch.no_grad():
        h,f,u=[cache[k][:1] for k in ['hidden','sensory','utterances']]
        for _ in range(20):native.speech_logits(h,f,u);brain.speech_logits(h,f,u)
        for _ in range(7):
            for name,model in [('native',native),('nonlinear',brain)]:
                start=time.perf_counter()
                for _ in range(50):model.speech_logits(h,f,u)
                timings[name].append((time.perf_counter()-start)/50)
    medians={k:statistics.median(v) for k,v in timings.items()};ratio=medians['nonlinear']/medians['native']
    write_json(ROOT/'cpu-preflight.json',{'seconds':timings,'medians':medians,'overhead_ratio':ratio,'extra_tensor_bytes':69696*4,'threads':2,'device':'cpu','scope':'Full single-token speech_logits from cached hidden/features only, not ancestor forward/full generation.'})
    assert ratio<=1.2 and medians['nonlinear']<=.02


def train(plan):
    original_step=torch.optim.AdamW.step;count=0
    def preserve(optimizer,*args,**kwargs):
        nonlocal count
        value=original_step(optimizer,*args,**kwargs);count+=1
        if count==plan['steps']:
            CURRENT_BRAIN.save_bridge_checkpoint(ROOT/'nonlinear/embedding/precheck-candidate.pt',extra_meta={'completed_optimizer_steps':count,'before_posttraining_checks':True})
        return value
    with patch.object(torch.optim.AdamW,'step',preserve):readout.train(plan,'nonlinear')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);a=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['nonlinear_words_source_sha256']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if a.operation in ['prepare','train']:
            with patch.object(retention,'LOADER',nonlinear_parent),patch.object(original.validation,'check_payload',check_payload):
                if a.operation=='prepare':prepare(p)
                else:train(p)
        else:
            original.check(p);out=ROOT/a.operation;out.mkdir(exist_ok=False)
            parent=p['parent'] if a.operation=='initial' else p['native_candidate']
            original.evaluate(NATIVE_LOADER({**p,'parent':parent},reset=False),p,out,'embedding')

if __name__=='__main__':main()

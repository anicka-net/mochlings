"""Training-only affine coordinates for existing raw body-conditioning weights."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/body-coordinates-plan-20261014.json')
ROOT=Path('runs/body-coordinates-20261014')


def coordinates(weight,bias,mean,scale):
    return weight*scale,bias+weight@mean


def folded(weight,bias,mean,scale):
    native=weight/scale
    return native,bias-native@mean


def coordinate_gradients(weight_gradient,bias_gradient,mean,scale):
    return (weight_gradient-bias_gradient[:,None]*mean)/scale,bias_gradient


def body_statistics(plan):
    rows=json.loads(Path(plan['native_training_episodes']).read_text())
    values=sorted({tuple(t['observation']['body_state'][k] for k in ['energy','hunger','fatigue','curiosity']) for ep in rows for t in ep['turns']})
    x=torch.tensor(values,dtype=torch.float64)
    mean=torch.zeros(16);scale=torch.ones(16)
    mean[3:7]=x.mean(0).float();scale[3:7]=(x.std(0,correction=0)/plan['body_coordinate_gain']).float()
    assert bool((scale>0).all())
    return mean,scale


def prepare(plan):
    retention.prepare(plan)
    mean,scale=body_statistics(plan)
    write_json(ROOT/'coordinates.json',{'mean':mean.tolist(),'scale':scale.tolist(),'gain':plan['body_coordinate_gain'],
        'scope':'Unique native training body vectors only, label-free; all native inference shapes/values used between optimizer steps.'})
    for variant in ['native','centered']:
        child=ROOT/variant;child.mkdir()
        for path in ROOT.iterdir():
            if path.is_file():(child/path.name).symlink_to(path.resolve())


def train(plan,variant):
    mean,scale=body_statistics(plan);module=None;converted=False;count=0
    clip=torch.nn.utils.clip_grad_norm_;step=torch.optim.AdamW.step;configure=readout.CONFIGURE
    def capture(brain,*args,**kwargs):
        nonlocal module
        module=brain.speech_body_conditioner[2]
        return configure(brain,*args,**kwargs)
    def coordinate_clip(parameters,*args,**kwargs):
        nonlocal converted
        assert not converted
        if variant=='centered':
            weight,bias=coordinate_gradients(module.weight.grad,module.bias.grad,mean,scale)
            module.weight.grad.copy_(weight);module.bias.grad.copy_(bias);converted=True
        return clip(parameters,*args,**kwargs)
    def coordinate_step(optimizer,*args,**kwargs):
        nonlocal converted,count
        if variant=='centered':
            assert converted
            with torch.no_grad():
                a,c=coordinates(module.weight,module.bias,mean,scale)
                module.weight.copy_(a);module.bias.copy_(c)
            for group in optimizer.param_groups:
                if any(p is module.weight for p in group['params']):
                    group['body_affine_coordinates']={'mean':mean.tolist(),'scale':scale.tolist(),'weight_decay_space':'normalized'}
        try:return step(optimizer,*args,**kwargs)
        finally:
            if variant=='centered':
                with torch.no_grad():
                    w,b=folded(module.weight,module.bias,mean,scale)
                    module.weight.copy_(w);module.bias.copy_(b)
                converted=False
            count+=1
    with patch.object(readout,'CONFIGURE',capture),patch.object(torch.nn.utils,'clip_grad_norm_',coordinate_clip),patch.object(torch.optim.AdamW,'step',coordinate_step):
        readout.train(plan,variant)
    assert count==plan['steps'] and not converted
    write_json(ROOT/variant/'coordinate-check.json',{'native_weights_folded_after_every_step':True,'steps':count,
        'mean':mean.tolist(),'scale':scale.tolist(),'variant':variant,'scope':'Fresh AdamW; centered arm moments/decay are in normalized coordinates, checkpoint weights remain native. Other trainable groups unchanged.'})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','control']);parser.add_argument('--variant',choices=['native','centered']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['body_coordinates_source_sha256']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='train':assert args.variant is not None;train(plan,args.variant)
        else:
            original.check(plan);out=ROOT/'control';out.mkdir(exist_ok=False)
            original.evaluate(retention.LOADER(plan,reset=False),plan,out,'embedding')


if __name__=='__main__':main()

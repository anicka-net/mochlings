"""Score the initializer with the protocol's two inference threads.

The frozen training CLI selects four threads globally even for its initial
operation. This evaluation-only wrapper uses the already declared two threads;
it does not change either running trainer or any model inputs/weights.
"""
import json
from unittest.mock import patch
import torch
from mochi.experiments import terrarium_live_attention as exp

p=json.loads(exp.PLAN.read_text());exp.retention.check(p);torch.set_num_threads(p['threads']);torch.manual_seed(p['seed'])
with patch.object(exp.original,'ROOT',exp.ROOT),patch.object(exp.original,'PLAN',exp.PLAN):
    exp.original.check(p)
    out=exp.ROOT/'initial';out.mkdir(exist_ok=False)
    exp.original.evaluate(exp.load_checkpoint(p['parent']),p,out,'embedding')

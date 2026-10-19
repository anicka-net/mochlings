"""Retrospective application of the already fitted native-word diagnostic probe."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_body_gated_logits as ex
from mochi.experiments.terrarium_sentence_probe import digest

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text())
old=Path('runs/sentence-probe-20261015')
examples=json.loads((old/'examples.json').read_text())
kinds=sorted({r['kind'] for r in examples['train']})
assert len(kinds)==11
rows=[{'question':q,'kind':'clarify' if k=='ambiguous' else k} for k,qs in p['development_phrases'].items() for q in qs]
b=ex.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False);before=digest(b)
with torch.no_grad():x=F.normalize(b.speech_utterance_features(rows)[:,:512],dim=-1).double()
x=torch.cat([x,torch.ones(len(x),1,dtype=torch.float64)],1)
weights=old/'native_mean_wte_true-probe.pt'
w=torch.load(weights,map_location='cpu',weights_only=True)
scores=x@w;pred=scores.argmax(1)
for i,r in enumerate(rows):
    r['predicted']=kinds[int(pred[i])];r['correct']=r['predicted']==r['kind']
    r['top_scores']=dict(sorted(zip(kinds,scores[i].tolist(),strict=True),key=lambda kv:-kv[1])[:3])
assert digest(b)==before
out={'correct':sum(r['correct'] for r in rows),'total':len(rows),'rows':rows,
     'probe_sha256':sha256_file(weights),'plan_sha256':sha256_file(ex.PLAN),
     'scope':'Retrospective diagnostic on already consumed 85000 fixture wording. Reuse the frozen 306-training-query ridge probe without fitting or changing any controller. These uncalibrated linear scores measure annotated-type recoverability, not controller behavior, probabilities, language understanding or a new feasibility gate. No runtime classifier.'}
Path(__file__).with_name('consumed-query-probe.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:out[k] for k in ['correct','total']});print([r for r in rows if not r['correct'] or r['kind']=='why'])

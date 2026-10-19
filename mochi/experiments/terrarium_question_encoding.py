"""Matched frozen contextual versus embedding-mean question readout experiment."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_self_history as history
from mochi.experiments import terrarium_speech_adapter as validation
from mochi.experiments.dialogue_schedule import balanced_schedule
from mochi.experiments.question_encoding_preflight import contextual_features
from mochi.experiments.question_reuse_preflight import reuse_features
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_dialogue import PHRASES, flatten, make_episodes
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN = Path('research/tasks/question-encoding-training-20261013.json')
ROOT = Path('runs/question-encoding-training-20261013')


def covering_schedule(groups, steps, size, seed):
    """Existing balanced kind order; shuffled cycles guarantee row coverage."""
    schedule = balanced_schedule(groups, steps, size, seed)
    owner = {i:k for k, ids in groups.items() for i in ids}
    rng = random.Random(seed + 19)
    remaining = {k:[] for k in groups}
    for batch in schedule:
        for j, old in enumerate(batch):
            key = owner[old]
            if not remaining[key]:
                remaining[key] = rng.sample(groups[key], len(groups[key]))
            batch[j] = remaining[key].pop()
    assert set(i for b in schedule for i in b) == set(owner), 'Budget insufficient for full coverage'
    return schedule


@contextmanager
def mode(brain, arm, memo=False, reuse=False):
    if arm == 'embedding':
        yield
        return
    words = {}; entry = None
    original_reset = brain.reset
    def reset(*args, **kwargs):
        nonlocal entry
        entry = None
        return original_reset(*args, **kwargs)
    def features(samples):
        nonlocal entry
        with torch.no_grad():
            if reuse:
                outputs = []
                for row in samples:
                    value, entry, _ = reuse_features(brain, row, entry)
                    outputs.append(value[0])
                return torch.stack(outputs)
            if not memo:
                return contextual_features(brain, samples)
            vectors = []
            for row in samples:
                parts = []
                for key in ('question', 'previous_question'):
                    text = row.get(key) or ''
                    ids = tuple(brain.tokenizer.encode(text, add_special_tokens=False)[-brain.context.max_tokens:]) if text else ()
                    if ids not in words:
                        words[ids] = contextual_features(brain, [{'question': text}])[0, :brain.d_model]
                    parts.append(words[ids])
                vectors.append(torch.cat(parts))
            return torch.stack(vectors)
    with patch.object(brain, 'speech_utterance_features', features), patch.object(brain, 'reset', reset):
        yield


def load_brain(plan, reset=False):
    brain = TerrariumSession(checkpoint_path=Path(plan['parent']),
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    validation.configure(brain, 'readout', plan['rates'])
    if reset:
        with torch.no_grad(): brain.speech_utterance_conditioner.weight.zero_()
    return brain


def check(plan):
    for path, digest in plan['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    assert sha256_file(Path(__file__)) == plan['source_sha256']
    if (ROOT/'manifest.json').exists():
        manifest = json.loads((ROOT/'manifest.json').read_text())
        assert manifest['plan_sha256'] == sha256_file(PLAN)
        for path, digest in manifest['sha256'].items(): assert sha256_file(ROOT/path) == digest, path


def rows(name):
    with patch.object(history, 'ROOT', ROOT): return history.load_rows(name)


def prepare(plan):
    check(plan); ROOT.mkdir(exist_ok=False)
    brain = load_brain(plan)
    prior = deepcopy(PHRASES)
    def normalize(s): return ' '.join(s.lower().strip().rstrip('.!?').split())
    def strings(obj):
        if isinstance(obj, str): yield normalize(obj)
        elif isinstance(obj, dict):
            for v in obj.values(): yield from strings(v)
        elif isinstance(obj, list):
            for v in obj: yield from strings(v)
    used = set(strings(prior))
    for path in plan['prior_phrase_plans']:
        used.update(strings(json.loads(Path(path).read_text())))
    fresh = list(strings(plan['development_phrases']))
    assert len(fresh) == len(set(fresh)) and not used.intersection(fresh)
    prior['development'] = plan['development_phrases']
    session = TerrariumSession(checkpoint_path=plan['parent'], habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    with scoped_phrases(prior): development = make_episodes(session, plan['development_seeds'], 'development')
    rehearsal = flatten(brain, json.loads(Path(plan['training_data']).read_text()))
    from mochi.perception.observation import Observation
    from mochi.memory.engram import Engram
    contrast = [{**r, 'observation':Observation.from_dict(r['observation']),
                 'memories':[Engram.from_dict(m) for m in r['memories']]}
                for r in json.loads(Path(plan['contrast_rows']).read_text())]
    write_json(ROOT/'development.json', development)
    for name, data in [('rehearsal', rehearsal), ('contrast', contrast)]:
        write_json(ROOT/f'{name}-rows.json', [history.serialize(r) for r in data])
        schedule = covering_schedule(history.groups(data), plan['steps'], plan['batch_'+name], plan['seed']+(name=='contrast'))
        write_json(ROOT/('schedule.json' if name=='rehearsal' else 'contrast-schedule.json'), schedule)
    audit = history.row_audit(rehearsal+contrast)
    active = {}
    for arm in plan['arms']:
        with mode(brain, arm, memo=True): active[arm] = history.active_input_audit(brain, rehearsal+contrast)
    files = ['development.json','rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json']
    write_json(ROOT/'manifest.json', {'plan_sha256':sha256_file(PLAN),
        'sha256':{f:sha256_file(ROOT/f) for f in files}, 'rehearsal_rows':len(rehearsal),
        'contrast_rows':len(contrast), 'raw_input_audit':audit, 'active_input_audits':active, 'full_training_coverage':True})
    print('Prepared', len(rehearsal),len(contrast),audit,flush=True)


def make_caches(plan):
    check(plan); brain = load_brain(plan, reset=True)
    frozen = validation.frozen_digest(brain); receipt = {}
    for name in ['rehearsal','contrast']:
        data = rows(name)
        # Both representations share frozen hidden/sensory/labels; build once.
        start = time.perf_counter(); base = cache_rows(brain, data)
        indices = response_indices(brain,data,base['labels'])
        for arm in plan['arms']:
            cache = dict(base)
            if arm == 'contextual':
                with mode(brain,arm,memo=True), torch.no_grad(): features = brain.speech_utterance_features(data)
                cache['utterances'] = torch.repeat_interleave(features,
                    torch.tensor([len(i) for i in indices]),dim=0)
            path = ROOT/f'{arm}-{name}-cache.pt'; assert not path.exists()
            with mode(brain,arm): verified = history.verify_cache(brain,data,cache,indices)
            torch.save(cache,path)
            receipt[f'{arm}-{name}'] = {**verified, 'sha256':sha256_file(path),
                'tokens':len(cache['labels']), 'elapsed_since_shared_cache_start':time.perf_counter()-start}
            print('Cached',arm,name,receipt[f'{arm}-{name}'],flush=True)
    assert validation.frozen_digest(brain)==frozen
    for name in ['rehearsal','contrast']:
        assert receipt[f'embedding-{name}']['live_loss'] == receipt[f'contextual-{name}']['live_loss'], 'Initial outputs differ'
    write_json(ROOT/'cache-receipts.json',receipt)


def evaluate(brain, plan, out, arm):
    with mode(brain,arm,reuse=True), patch.object(validation,'ROOT',ROOT): validation.validate(brain,plan,out)


def train(plan, arm):
    check(plan); out = ROOT/arm; out.mkdir(exist_ok=False)
    brain=load_brain(plan,reset=True)
    frozen=validation.frozen_digest(brain); language=language_loss(brain)
    data={n:rows(n) for n in ['rehearsal','contrast']}; caches={}; indices={}
    receipts=json.loads((ROOT/'cache-receipts.json').read_text())
    for name in data:
        path=ROOT/f'{arm}-{name}-cache.pt'; assert sha256_file(path)==receipts[f'{arm}-{name}']['sha256']
        caches[name]=torch.load(path,map_location='cpu',weights_only=True)
        indices[name]=response_indices(brain,data[name],caches[name]['labels'])
    optimizer=torch.optim.AdamW(validation.configure(brain,'readout',plan['rates']))
    old=json.loads((ROOT/'schedule.json').read_text());new=json.loads((ROOT/'contrast-schedule.json').read_text())
    motor=validation.motor_outputs(brain,data['rehearsal'][:24]); losses=[];start=time.perf_counter()
    for step,(left,right) in enumerate(zip(old,new,strict=True),1):
        assert time.perf_counter()-start < plan['wall_seconds_per_arm']
        positions={'rehearsal':torch.cat([indices['rehearsal'][i] for i in left]),
                   'contrast':torch.cat([indices['contrast'][i] for i in right])}
        joined={k:torch.cat([caches[n][k][positions[n]] for n in data]) for k in caches['contrast']}
        optimizer.zero_grad(set_to_none=True)
        value=history.cache_loss(brain,joined,torch.arange(len(joined['labels'])))
        assert torch.isfinite(value);value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad],1.)
        optimizer.step();losses.append(value.item())
        if step%256==0:print(arm,step,value.item(),time.perf_counter()-start,flush=True)
    elapsed=time.perf_counter()-start
    assert validation.frozen_digest(brain)==frozen and language_loss(brain)==language
    assert all(torch.equal(a,b) for x,y in zip(motor,validation.motor_outputs(brain,data['rehearsal'][:24])) for a,b in zip(x,y))
    with mode(brain,arm): checks={n:history.verify_cache(brain,data[n],caches[n],indices[n]) for n in data}
    brain.save_bridge_checkpoint(out/'candidate.pt',extra_meta={'experiment_plan_sha256':sha256_file(PLAN),
        'question_feature_mode':arm,'experimental_loader_required':arm=='contextual'})
    preserved=validation.check_payload(plan['parent'],out/'candidate.pt','readout')
    write_json(out/'training.json',{'steps':len(losses),'losses':losses,'seconds':elapsed,'frozen_parameters_exact':True,
        'raw_language_losses':language,'motor_cases':24,'preserved_tensors':len(preserved),'cache_gradient_checks':checks,
        'candidate_sha256':sha256_file(out/'candidate.pt')})
    evaluate(brain,plan,out,arm)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','cache','baseline','train'])
    parser.add_argument('--arm',choices=['embedding','contextual']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    if args.operation=='prepare':prepare(plan)
    elif args.operation=='cache':make_caches(plan)
    elif args.operation=='baseline':
        check(plan);out=ROOT/'parent';out.mkdir(exist_ok=False);evaluate(load_brain(plan),plan,out,'embedding')
    else:
        assert args.arm is not None; train(plan,args.arm)


if __name__=='__main__':main()

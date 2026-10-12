"""Matched CPU pilot of existing speech-only QKV adapters; no hidden cache."""
from collections import defaultdict
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.dialogue_schedule import balanced_schedule
from mochi.experiments.terrarium_dialogue import PHRASES, evaluate, flatten, make_episodes, metrics, equivalent
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
from mochi.experiments.terrarium_dialogue_audit import replay_turn
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.experiments.terrarium_speech_query import hidden_targets, loss
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN = Path('research/tasks/speech-adapter-plan-20261012.json')
ROOT = Path('runs/speech-adapter-20261012')
TRAINED = {'speech_readout', 'speech_readout_conditioner', 'speech_body_conditioner', 'speech_utterance_conditioner'}


def configure(brain, arm, rates):
    brain.requires_grad_(False)
    brain.eval()  # Keep ancestor dropout disabled in both training arms.
    brain.speech_attention_adapters.enabled.fill_(arm == 'attention')
    groups = []
    for name in sorted(TRAINED | ({'speech_attention_adapters'} if arm == 'attention' else set())):
        module = getattr(brain, name)
        module.requires_grad_(True)
        if name == 'speech_body_conditioner':
            module[0].requires_grad_(False)
        groups.append({'params': [p for p in module.parameters() if p.requires_grad], 'lr': rates[name]})
    return groups


def frozen_digest(brain):
    digest = hashlib.sha256()
    for name, tensor in brain.named_parameters():
        if not tensor.requires_grad:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def motor_outputs(brain, samples):
    with torch.no_grad():
        return [tuple(t.detach().clone() for t in brain.forward_prefix_and_text(
            brain.encoder.encode([s['observation']]),
            text_ids=torch.tensor([s['text_ids']]),
            text_mask=torch.ones(1, len(s['text_ids']), dtype=torch.long))[:2]) for s in samples]


def check_payload(parent, candidate, arm):
    left = torch.load(parent, map_location='cpu', weights_only=True)
    right = torch.load(candidate, map_location='cpu', weights_only=True)
    assert left.keys() == right.keys()
    names = []
    def check(a, b, name):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), name
            names.append(name)
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), name
            for k in a:
                check(a[k], b[k], f'{name}.{k}')
        else:
            assert a == b, name
    allowed = TRAINED | ({'speech_attention_adapters'} if arm == 'attention' else set())
    for name in left:
        if name not in allowed | {'metadata'}:
            check(left[name], right[name], name)
    for k in ['enabled', 'use_text_query', 'use_care_body_features', 'use_care_body_categories']:
        check(left['speech_readout'][k], right['speech_readout'][k], f'speech_readout.{k}')
    for k in ['0.weight', '0.bias']:
        check(left['speech_body_conditioner'][k], right['speech_body_conditioner'][k], f'speech_body_conditioner.{k}')
    assert bool(right['speech_attention_adapters']['enabled']) == (arm == 'attention')
    return names


def verify_inputs(plan):
    for path, expected in [(plan['parent'], plan['parent_sha256']), (plan['training_data'], plan['training_sha256']),
                           (plan['reserved_path'], plan['reserved_sha256'])]:
        assert sha256_file(Path(path)) == expected, path


def prepare(plan):
    for name in ['development.json', 'schedule.json', 'manifest.json', 'executed-source.py']:
        if (ROOT/name).exists():
            raise FileExistsError(f'Preserve existing experiment evidence: {ROOT/name}')
    verify_inputs(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    old = deepcopy(PHRASES)
    for path in [Path('research/tasks/dialogue-intent-contrast-plan-20261011.json'),
                 Path('/var/tmp/mochlings-dialogue-20261010/broader-data-20261011/plan.json')]:
        payload = json.loads(path.read_text())
        old.update({str(path): payload.get('phrases', {})})
    def strings(item):
        if isinstance(item, str):
            yield ' '.join(item.lower().strip().rstrip('.!?').split())
        elif isinstance(item, dict):
            for v in item.values():
                yield from strings(v)
        elif isinstance(item, list):
            for v in item:
                yield from strings(v)
    assert not set(strings(plan['development_phrases'])) & set(strings(old)), 'Previously used development wording'
    session = TerrariumSession(checkpoint_path=plan['parent'], habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    phrases = deepcopy(PHRASES)
    phrases['development'] = plan['development_phrases']
    with scoped_phrases(phrases):
        episodes = make_episodes(session, plan['development_seeds'], 'development')
    assert not set(plan['development_seeds']) & {ep['seed'] for ep in json.loads(Path(plan['training_data']).read_text())}
    write_json(ROOT / 'development.json', episodes)
    rows = flatten(session.brain, json.loads(Path(plan['training_data']).read_text()))
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['kind']].append(i)
    schedule = balanced_schedule(dict(groups), plan['steps'], plan['batch_size'], plan['seed'])
    write_json(ROOT / 'schedule.json', schedule)
    record_manifest(groups, len(rows))
    print('Prepared', len(episodes), 'episodes;', len(rows), 'training rows', flush=True)


def record_manifest(groups, row_count):
    (ROOT/'executed-source.py').write_bytes(Path(__file__).read_bytes())
    write_json(ROOT/'manifest.json', {
        'plan_sha256':sha256_file(PLAN),
        'development_sha256':sha256_file(ROOT/'development.json'),
        'schedule_sha256':sha256_file(ROOT/'schedule.json'),
        'source_sha256':sha256_file(ROOT/'executed-source.py'),
        'sampler_sha256':sha256_file(Path('mochi/experiments/dialogue_schedule.py')),
        'training_rows':row_count, 'groups':{k:len(v) for k,v in groups.items()},
    })


def preflight(plan):
    brain = TerrariumSession(checkpoint_path=plan['parent'], habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    rows = flatten(brain, json.loads(Path(plan['training_data']).read_text()))
    schedule = json.loads((ROOT/'schedule.json').read_text())
    sample = [rows[i] for i in schedule[0]]
    receipt = {}
    fixed_forward = {}
    configure(brain, 'readout', plan['rates'])
    with torch.no_grad():
        off, labels = hidden_targets(brain, sample)
    for arm in plan['arms']:
        configure(brain, arm, plan['rates'])
        before = frozen_digest(brain)
        latency = []
        with torch.no_grad():
            for _ in range(8):
                begin = time.perf_counter()
                hidden_targets(brain, sample)
                latency.append(time.perf_counter()-begin)
        fixed_forward[arm] = latency[1:]  # discard first warmup
        motor = motor_outputs(brain, sample)
        timings = []
        for _ in range(3):
            brain.zero_grad(set_to_none=True)
            start = time.perf_counter()
            value = loss(brain, sample)
            value.backward()
            timings.append(time.perf_counter()-start)
        if arm == 'attention':
            with torch.no_grad():
                on, same_labels = hidden_targets(brain, sample)
            assert torch.equal(off, on) and torch.equal(labels, same_labels), 'Zero adapters must be exact'
            assert all(a[1].weight.grad is not None and a[1].weight.grad.abs().sum() > 0 for a in brain.speech_attention_adapters)
        assert frozen_digest(brain) == before
        assert all(torch.equal(a,b) for x,y in zip(motor, motor_outputs(brain,sample)) for a,b in zip(x,y))
        receipt[arm] = {'trainable_parameters':sum(p.numel() for p in brain.parameters() if p.requires_grad),
            'live_loss':value.item(), 'forward_backward_seconds':timings, 'median_seconds':statistics.median(timings)}
    receipt['fixed_input_speech_forward_seconds'] = fixed_forward
    receipt['adapter_forward_median_ratio'] = statistics.median(fixed_forward['attention']) / statistics.median(fixed_forward['readout'])
    assert receipt['adapter_forward_median_ratio'] <= 1.25, 'Predeclared CPU overhead gate'
    receipt.update(zero_adapter_hidden_exact=True, gradients_reach_both_adapter_outputs=True, frozen_parameters_exact=True,
                   motor_outputs_exact=True, detached_cache_used=False)
    write_json(ROOT/'preflight.json',receipt)
    print(receipt, flush=True)


def run(plan, arm):
    verify_inputs(plan)
    manifest = json.loads((ROOT/'manifest.json').read_text())
    assert manifest['plan_sha256'] == sha256_file(PLAN)
    assert manifest['source_sha256'] == sha256_file(Path(__file__))
    assert manifest['sampler_sha256'] == sha256_file(Path('mochi/experiments/dialogue_schedule.py'))
    for name in ['development','schedule']:
        assert manifest[f'{name}_sha256'] == sha256_file(ROOT/f'{name}.json')
    out = ROOT/arm
    out.mkdir(exist_ok=False)
    brain = TerrariumSession(checkpoint_path=plan['parent'], habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    groups = configure(brain, arm, plan['rates'])
    frozen = frozen_digest(brain)
    language = language_loss(brain)
    rows = flatten(brain,json.loads(Path(plan['training_data']).read_text()))
    motor = motor_outputs(brain, [rows[i] for i in range(0,len(rows),max(1,len(rows)//24))][:24])
    optimizer = torch.optim.AdamW(groups)
    start = time.perf_counter()
    training = []
    for step, indices in enumerate(json.loads((ROOT/'schedule.json').read_text()),1):
        assert time.perf_counter()-start < plan['wall_seconds_per_arm'], 'Training CPU budget exhausted; do not select partial candidate'
        optimizer.zero_grad(set_to_none=True)
        value = loss(brain,[rows[i] for i in indices])
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad],1.0)
        optimizer.step()
        training.append(value.item())
        if step%32==0:
            print(arm,step,value.item(), 'seconds',time.perf_counter()-start,flush=True)
    elapsed = time.perf_counter()-start
    assert frozen_digest(brain) == frozen
    assert language_loss(brain) == language
    after_motor = motor_outputs(brain,[rows[i] for i in range(0,len(rows),max(1,len(rows)//24))][:24])
    assert all(torch.equal(a,b) for x,y in zip(motor,after_motor) for a,b in zip(x,y))
    brain.save_bridge_checkpoint(out/'candidate.pt',extra_meta={'experiment_plan_sha256':sha256_file(PLAN),'arm':arm})
    preserved = check_payload(plan['parent'],out/'candidate.pt',arm)
    write_json(out/'training.json',{'steps':len(training),'losses':training,'seconds':elapsed,'frozen_digest':frozen,
        'raw_language_losses':language,'preserved_tensor_names':preserved,'motor_cases':len(motor),
        'candidate_sha256':sha256_file(out/'candidate.pt'),'ancestor_and_motor_exact':True})
    validate(brain,plan,out)


def validate(brain,plan,out):
    training_eps=json.loads(Path(plan['training_data']).read_text())
    sample_rows=flatten(brain,training_eps)
    sample=[sample_rows[i] for i in json.loads((ROOT/'schedule.json').read_text())[0]]
    timings=[]
    with torch.no_grad():
        for _ in range(8):
            start=time.perf_counter(); hidden_targets(brain,sample)
            timings.append(time.perf_counter()-start)
    generated=evaluate(brain,training_eps[:3])
    write_json(out/'benchmark-transcripts.json',generated)
    write_json(out/'benchmark.json',{'fixed_input_forward_seconds':timings[1:],
        'fixed_input_forward_median':statistics.median(timings[1:]),
        'training_fixture_generated_turn_seconds':[t['seconds'] for e in generated for t in e['turns']],
        'threads':plan['threads'],'device':'cpu','scope':'Local CPU baseline; no other experiment arms active. Generated lengths differ after training; fixed-input forward is matched.'})
    episodes = json.loads((ROOT/'development.json').read_text())
    result = {}
    fresh = None
    cold = []
    for ep in episodes:
        for turn in ep['turns']:
            t = deepcopy(turn)
            if t['kind']=='why':
                t['target']='Why what?'
            cold.append({'seed':ep['seed'],'family':ep['family'],'turns':[t]})
    for name,fixture in [('fresh',episodes),('original',json.loads(Path('runs/terrarium-dialogue-data-v5-20261010/development.json').read_text())),('cold',cold)]:
        generated = evaluate(brain,fixture)
        write_json(out/f'{name}-transcripts.json',generated)
        result[name]=metrics(generated)
        if name=='fresh':
            fresh=generated
        print(out.name,name,result[name],flush=True)
    warm=[]
    with torch.no_grad():
        for ep,generated in zip(episodes,fresh,strict=True):
            fixture=deepcopy(ep)
            turn=deepcopy(fixture['turns'][-1]); turn.update(question='Hi!',target='Hi!',kind='greeting')
            fixture['turns'].append(turn)
            replay=replay_turn(brain,fixture,5,[t['generated'] for t in generated['turns']],observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)._asdict()
            warm.append({'seed':ep['seed'],**replay,'correct':equivalent(replay['generated'],'Hi!')})
    write_json(out/'warm-transcripts.json',warm)
    result.update(warm_hi_correct=sum(r['correct'] for r in warm),reserved_evaluated=False)
    write_json(out/'results.json',result)
    print(out.name,'complete',result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','preflight','baseline','run'])
    parser.add_argument('--arm',choices=['readout','attention'])
    args=parser.parse_args()
    plan=json.loads(PLAN.read_text())
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    if args.mode=='prepare': prepare(plan)
    elif args.mode=='preflight': preflight(plan)
    elif args.mode=='baseline':
        verify_inputs(plan)
        out=ROOT/'parent'; out.mkdir(exist_ok=False)
        brain=TerrariumSession(checkpoint_path=plan['parent'], habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
        validate(brain,plan,out)
    else:
        if args.arm is None: parser.error('run requires --arm')
        run(plan,args.arm)


if __name__=='__main__':
    main()

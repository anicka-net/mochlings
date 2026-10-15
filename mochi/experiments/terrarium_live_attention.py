"""Matched live readout/attention adaptation from readout4k, with frozen teacher."""
import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments import terrarium_speech_adapter as adapter
from mochi.experiments import terrarium_soft_retention as soft
from mochi.experiments.terrarium_live_attention_buckets import backward
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json, language_loss
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN = Path('research/tasks/live-attention-plan-20261015-v2.json')
ROOT = Path('runs/live-attention-20261015-v2')


def load_checkpoint(path):
    # Normal runtime loader preserves the saved adapter-enabled flag. The older
    # research retention.LOADER explicitly disables it when configuring readout.
    return TerrariumSession(checkpoint_path=path, habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain


def prepare(plan):
    receipt = json.loads(Path(plan['preflight_receipt']).read_text())
    assert receipt['median_step_seconds']['attention'] <= 2
    deployment = json.loads(Path(plan['deployment_preflight_receipt']).read_text())
    assert deployment['forward_overhead_ratio'] <= 1.25
    retention.prepare(plan)
    for name in ['rehearsal', 'contrast']:
        with patch.object(history, 'ROOT', ROOT):
            rows = history.load_rows(name)
        schedule = original.covering_schedule(history.groups(rows), plan['steps'], 16,
                                             plan['schedule_seed'] + (name == 'contrast'))
        path = ROOT / ('schedule.json' if name == 'rehearsal' else 'contrast-schedule.json')
        assert path.is_symlink()
        path.unlink()
        write_json(path, schedule)
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for name in ['schedule.json', 'contrast-schedule.json']:
        manifest['sha256'][name] = sha256_file(ROOT / name)
    manifest['active_variants'] = plan['variants']
    write_json(ROOT / 'manifest.json', manifest)
    for arm in plan['variants']:
        child = ROOT / arm
        child.mkdir()
        for f in ROOT.iterdir():
            if f.is_file():
                (child / f.name).symlink_to(f.resolve())


def train(plan, arm):
    out = ROOT / arm / 'embedding'
    out.mkdir(exist_ok=False)
    brain = retention.LOADER(plan, reset=False)
    teacher = SimpleNamespace(**{name: deepcopy(getattr(brain, name)).requires_grad_(False).eval() for name in sorted(adapter.TRAINED)})
    optimizer = torch.optim.AdamW(adapter.configure(brain, arm, plan['rates']))
    frozen = {k: v.clone() for k, v in brain.named_parameters() if not v.requires_grad}
    raw = language_loss(brain)
    data, caches, indices, schedules = {}, {}, {}, {}
    for name in ['rehearsal', 'contrast']:
        with patch.object(history, 'ROOT', ROOT):
            data[name] = history.load_rows(name)
        caches[name] = torch.load(ROOT / f'embedding-{name}-cache.pt', map_location='cpu', weights_only=True)
        indices[name] = response_indices(brain, data[name], caches[name]['labels'])
        schedules[name] = json.loads((ROOT / ('schedule.json' if name == 'rehearsal' else 'contrast-schedule.json')).read_text())
    motor = adapter.motor_outputs(brain, data['rehearsal'][:24])
    protection = torch.load(ROOT / 'protection.pt', map_location='cpu', weights_only=True)
    canonical = protection['protected_features'].to(protection['initial'].dtype)
    trainable = [v for v in brain.parameters() if v.requires_grad]
    assert sum(v.numel() for v in trainable) == (174400 if arm == 'attention' else 141632)
    losses = []
    start = time.perf_counter()
    for step in range(plan['steps']):
        assert time.perf_counter() - start < plan['wall_seconds_per_arm']
        samples, chunks = [], []
        for name in ['rehearsal', 'contrast']:
            ids = schedules[name][step]
            assert len(ids) == 16
            samples += [data[name][i] for i in ids]
            pos = torch.cat([indices[name][i] for i in ids])
            chunks.append({k: v[pos] for k, v in caches[name].items()})
        joined = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        optimizer.zero_grad(set_to_none=True)
        value = backward(brain, samples, joined, teacher)
        canonical_loss = plan['retention_penalty'] * soft.penalty(
            brain.speech_utterance_conditioner.weight, protection['initial'], canonical)
        canonical_loss.backward()
        value += canonical_loss.detach()
        assert torch.isfinite(value)
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        losses.append(float(value.detach()))
        if (step + 1) % 128 == 0:
            print(arm, step + 1, losses[-1], time.perf_counter() - start, flush=True)
    elapsed = time.perf_counter() - start
    torch.save(optimizer.state_dict(), out / 'optimizer-final.pt')
    # Save the completed stage before post-training gates or generation so a
    # later verifier error cannot erase the actual optimizer/loss history.
    brain.save_bridge_checkpoint(out / 'candidate.pt', extra_meta={'experiment_plan_sha256': sha256_file(PLAN),
        'question_feature_mode': 'embedding', 'experimental_loader_required': False,
        'live_speech_attention_trial': True, 'training_arm': arm})
    write_json(out / 'optimization-receipt.json', {'steps': len(losses), 'losses': losses, 'seconds': elapsed,
        'candidate_sha256': sha256_file(out / 'candidate.pt'), 'optimizer_sha256': sha256_file(out / 'optimizer-final.pt')})
    assert all(torch.equal(v, dict(brain.named_parameters())[k]) for k, v in frozen.items())
    assert language_loss(brain) == raw
    assert all(torch.equal(a, b) for x, y in zip(motor, adapter.motor_outputs(brain, data['rehearsal'][:24]), strict=True) for a, b in zip(x, y, strict=True))
    adapter_effect = 0.
    if arm == 'attention':
        with torch.no_grad():
            on, _ = hidden_targets(brain, samples[:4])
            brain.speech_attention_adapters.enabled.fill_(False)
            off, _ = hidden_targets(brain, samples[:4])
            brain.speech_attention_adapters.enabled.fill_(True)
            adapter_effect = float((on - off).abs().max())
        assert adapter_effect > 0, 'Trained speech adapters must affect the live hidden states'
    preserved = adapter.check_payload(plan['parent'], out / 'candidate.pt', arm)
    restored = load_checkpoint(out / 'candidate.pt')
    assert bool(restored.speech_attention_adapters.enabled) == (arm == 'attention')
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in brain.state_dict().items())
    write_json(out / 'training.json', {'steps': len(losses), 'seconds': elapsed, 'all_frozen_parameters_exact': True,
        'frozen_parameter_tensors': len(frozen), 'trainable_parameters': sum(v.numel() for v in trainable),
        'raw_language_losses': raw, 'motor_cases_exact': 24, 'protected_payload_tensors': len(preserved),
        'ordinary_loader_all_states_exact': True, 'live_student_hidden_used': True, 'trained_adapter_hidden_max_effect': adapter_effect,
        'teacher': 'Frozen cached ancestral h plus fixed readout4k residual, full effective hidden MSE1; canonical MSE1.',
        'candidate_sha256': sha256_file(out / 'candidate.pt')})
    torch.set_num_threads(2)
    original.evaluate(restored, plan, out, 'embedding')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['prepare', 'train', 'initial'])
    parser.add_argument('--arm', choices=['readout', 'attention'])
    a = parser.parse_args()
    p = json.loads(PLAN.read_text())
    retention.check(p)
    assert sha256_file(Path(__file__)) == p['live_attention_source_sha256']
    torch.set_num_threads(p['training_threads'])
    torch.manual_seed(p['seed'])
    with patch.object(retention, 'ROOT', ROOT), patch.object(retention, 'PLAN', PLAN), patch.object(original, 'ROOT', ROOT), patch.object(original, 'PLAN', PLAN):
        if a.operation == 'prepare':
            prepare(p)
        else:
            original.check(p)
            if a.operation == 'train':
                assert a.arm is not None
                train(p, a.arm)
            else:
                out = ROOT / 'initial'
                out.mkdir(exist_ok=False)
                original.evaluate(load_checkpoint(p['parent']), p, out, 'embedding')


if __name__ == '__main__':
    main()

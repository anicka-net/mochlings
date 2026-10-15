"""No-update length-bucketed gradient accumulation parity and CPU cost check."""
import json
import statistics
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_live_attention_preflight as base
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/live-attention-buckets-20261015.json')
ROOT = Path('runs/live-attention-buckets-20261015')


def backward(brain, samples, cache, teacher):
    indices = response_indices(brain, samples, cache['labels'])
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]['text_ids']))
    total = torch.zeros(())
    for start in range(0, len(order), 8):
        ids = order[start:start + 8]
        positions = torch.cat([indices[i] for i in ids])
        chunk = {k: v[positions] for k, v in cache.items()}
        value = base.objective(brain, [samples[i] for i in ids], chunk, teacher)
        weighted = value * (len(positions) / len(cache['labels']))
        weighted.backward()
        total += weighted.detach()
    return total


def main():
    p = json.loads(PLAN.read_text())
    for path, digest in p['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261015)
    brain = base.retention.LOADER(p).eval()
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    teacher = SimpleNamespace(**{name: deepcopy(getattr(brain, name)).requires_grad_(False).eval() for name in sorted(base.adapter.TRAINED)})
    source = Path(p['source_root'])
    samples, chunks = [], []
    for name in ['rehearsal', 'contrast']:
        with patch.object(base.history, 'ROOT', source):
            rows = base.history.load_rows(name)
        schedule = json.loads((source / ('schedule.json' if name == 'rehearsal' else 'contrast-schedule.json')).read_text())
        cache = torch.load(source / f'embedding-{name}-cache.pt', map_location='cpu', weights_only=True)
        indices = response_indices(brain, rows, cache['labels'])
        ids = schedule[0]
        assert len(ids) == 16
        samples += [rows[i] for i in ids]
        positions = torch.cat([indices[i] for i in ids])
        chunks.append({k: v[positions] for k, v in cache.items()})
    joined = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    base.adapter.configure(brain, 'attention', p['rates'])
    checks = {}
    for probe in ['zero', 'nonzero']:
        if probe == 'nonzero':
            with torch.no_grad():
                for a in brain.speech_attention_adapters:
                    a[1].weight.add_(torch.randn_like(a[1].weight) * .001)
        brain.zero_grad(set_to_none=True)
        full = base.objective(brain, samples, joined, teacher)
        full.backward()
        grads = {k: v.grad.clone() for k, v in brain.named_parameters() if v.requires_grad}
        brain.zero_grad(set_to_none=True)
        micro = backward(brain, samples, joined, teacher)
        torch.testing.assert_close(full.detach(), micro, atol=1e-6, rtol=1e-6)
        diffs = {}
        for k, v in brain.named_parameters():
            if v.requires_grad:
                torch.testing.assert_close(v.grad, grads[k], atol=1e-6, rtol=1e-4)
                diffs[k] = float((v.grad - grads[k]).abs().max())
        checks[probe] = {'full_loss': float(full.detach()), 'bucketed_loss': float(micro), 'gradient_max_differences': diffs}
    brain.load_state_dict(before)
    timings = {}
    for arm in ['readout', 'attention']:
        base.adapter.configure(brain, arm, p['rates'])
        times = []
        for repeat in range(4):
            brain.zero_grad(set_to_none=True)
            start = time.perf_counter()
            value = backward(brain, samples, joined, teacher)
            elapsed = time.perf_counter() - start
            assert torch.isfinite(value)
            if repeat:
                times.append(elapsed)
        timings[arm] = times
    brain.load_state_dict(before)
    assert all(torch.equal(v, brain.state_dict()[k]) for k, v in before.items())
    medians = {k: statistics.median(v) for k, v in timings.items()}
    result = {'forward_backward_seconds': timings, 'median_step_seconds': medians, 'gradient_parity': checks,
              'all_model_states_exact': True, 'microbatch_size': 8, 'responses_per_optimizer_step': 32,
              'threads': 4, 'optimizer_updates': 0, 'estimated_2048_step_seconds': medians['attention'] * 2048,
              'scope': p['scope'], 'protocol_sha256': sha256_file(PLAN)}
    write_json(ROOT / 'results.json', result)
    assert medians['attention'] <= 2.
    print(result, flush=True)


if __name__ == '__main__':
    main()

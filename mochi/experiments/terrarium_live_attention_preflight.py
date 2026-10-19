"""No-update CPU feasibility check of existing speech-only adapters with retention."""
import json
import statistics
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_self_history as history
from mochi.experiments import terrarium_speech_adapter as adapter
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/live-attention-preflight-20261015.json')
ROOT = Path('runs/live-attention-preflight-20261015')


def objective(brain, samples, cache, teacher):
    hidden, labels = hidden_targets(brain, samples)
    keep = labels != -100
    h = hidden[keep]
    assert torch.equal(labels[keep], cache['labels'])
    f, u = cache['sensory'], cache['utterances']
    delta = readout.residual(brain, brain, h, f, u)
    with torch.no_grad():
        old_h = cache['hidden']
        target = old_h + readout.residual(brain, teacher, old_h, f, u)
    logits = brain.speech_logits(h, f, u)
    return F.cross_entropy(logits, cache['labels']) + (h + delta - target).square().mean()


def main():
    p = json.loads(PLAN.read_text())
    for path, digest in p['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    brain = retention.LOADER(p).eval()
    assert not bool(brain.speech_attention_adapters.enabled)
    assert all(a[1].weight.count_nonzero() == 0 for a in brain.speech_attention_adapters)
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    teacher = SimpleNamespace(**{name: deepcopy(getattr(brain, name)).requires_grad_(False).eval() for name in sorted(adapter.TRAINED)})
    source = Path(p['source_root'])
    samples = []
    chunks = []
    for name in ['rehearsal', 'contrast']:
        with patch.object(history, 'ROOT', source):
            rows = history.load_rows(name)
        schedule = json.loads((source / ('schedule.json' if name == 'rehearsal' else 'contrast-schedule.json')).read_text())
        cache = torch.load(source / f'embedding-{name}-cache.pt', map_location='cpu', weights_only=True)
        indices = response_indices(brain, rows, cache['labels'])
        selected = schedule[0]
        assert len(selected) == 16
        samples += [rows[i] for i in selected]
        positions = torch.cat([indices[i] for i in selected])
        chunks.append({k: v[positions] for k, v in cache.items()})
    joined = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    with torch.no_grad():
        initial_h, initial_labels = hidden_targets(brain, samples)
        initial_h = initial_h[initial_labels != -100]
        initial_difference = float((initial_h - joined['hidden']).abs().max())
    assert initial_difference <= 1e-5, 'Cached teacher and live student must agree within declared batching drift'
    timings = {}
    forwards = {}
    raw_hidden = None
    for arm in ['readout', 'attention']:
        adapter.configure(brain, arm, p['rates'])
        with torch.no_grad():
            hidden, labels = hidden_targets(brain, samples)
            if raw_hidden is None:
                raw_hidden = hidden.clone()
            else:
                assert torch.equal(hidden, raw_hidden), 'Zero adapters must preserve live hidden states exactly'
        timings[arm] = []
        forwards[arm] = []
        for repeat in range(6):
            brain.zero_grad(set_to_none=True)
            start = time.perf_counter()
            value = objective(brain, samples, joined, teacher)
            value.backward()
            elapsed = time.perf_counter() - start
            assert torch.isfinite(value)
            if repeat:
                timings[arm].append(elapsed)
            with torch.no_grad():
                start = time.perf_counter()
                hidden_targets(brain, samples)
                if repeat:
                    forwards[arm].append(time.perf_counter() - start)
        if arm == 'attention':
            assert all(a[1].weight.grad is not None and a[1].weight.grad.count_nonzero() for a in brain.speech_attention_adapters)
    medians = {k: statistics.median(v) for k, v in timings.items()}
    ratio = statistics.median(forwards['attention']) / statistics.median(forwards['readout'])
    brain.speech_attention_adapters.enabled.copy_(before['speech_attention_adapters.enabled'])
    assert all(torch.equal(v, brain.state_dict()[k]) for k, v in before.items())
    result = {'forward_backward_seconds': timings, 'forward_seconds': forwards, 'median_step_seconds': medians,
              'forward_overhead_ratio': ratio, 'estimated_2048_step_seconds': medians['attention'] * 2048,
              'all_model_states_exact': True, 'zero_adapter_live_hidden_exact': True, 'both_adapter_output_gradients_nonzero': True,
              'initial_cached_teacher_hidden_max_difference': initial_difference, 'responses_per_step': len(samples), 'reply_tokens_per_step': len(joined['labels']),
              'hidden_retention_scope': 'Full effective pre-vocabulary hidden, student live vs frozen cached teacher; not raw delta after changing h.',
              'protocol_sha256': sha256_file(PLAN)}
    write_json(ROOT / 'results.json', result)
    assert medians['attention'] <= p['maximum_step_seconds'] and ratio <= p['maximum_forward_ratio']
    print(result, flush=True)


if __name__ == '__main__':
    main()

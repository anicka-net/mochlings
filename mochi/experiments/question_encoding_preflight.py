"""CPU-only frozen-question encoding preflight; no runtime or training changes."""
import json
from pathlib import Path
import resource
import statistics
import time

import torch
import torch.nn.functional as F

from mochi.benchmarks.causal_cpu_benchmark import get_cpu_model
from mochi.checkpoints import sha256_file
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN = Path('research/tasks/question-encoding-preflight-20261012.json')
OUT = Path('research/results/question-encoding-preflight-20261012')


def contextual_features(brain, samples):
    """Independent causal question forwards, mean pool, same normalization/shape."""
    vectors = []
    for sample in samples:
        parts = []
        for name in ('question', 'previous_question'):
            words = sample.get(name) or ''
            ids = brain.tokenizer.encode(words, add_special_tokens=False)[-brain.context.max_tokens:] if words else []
            if ids:
                hidden = brain.model.base_model(
                    input_ids=torch.tensor([ids], device=brain.device), use_cache=False,
                ).last_hidden_state
                vector = hidden[0].mean(0)
            else:
                vector = torch.zeros(brain.d_model, device=brain.device,
                                     dtype=brain.model.get_input_embeddings().weight.dtype)
            parts.append(F.layer_norm(vector, (brain.d_model,)))
        vectors.append(torch.cat(parts))
    return torch.stack(vectors)


def main():
    plan = json.loads(PLAN.read_text())
    for path, expected in plan['sha256'].items():
        assert sha256_file(Path(path)) == expected, path
    torch.set_num_threads(plan['threads'])
    brain = TerrariumSession(checkpoint_path=Path(plan['checkpoint']),
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval()
    before = {k: v.detach().clone() for k, v in brain.state_dict().items()}
    rows = plan['samples']
    methods = {'embedding_mean': brain.speech_utterance_features,
               'contextual_mean': lambda samples: contextual_features(brain, samples)}
    times = {k: [] for k in methods}
    outputs = {}
    with torch.inference_mode():
        for name, fn in methods.items():
            for row in rows:
                a = fn([row]); b = fn([row])
                assert a.shape == (1, 2 * brain.d_model) and torch.isfinite(a).all()
                assert torch.equal(a, b), name
            for _ in range(plan['warmup']):
                fn([rows[0]])
        # Alternate paired order to avoid a systematic first/second-method bias.
        for repeat in range(plan['repeats']):
            for index, row in enumerate(rows):
                for name in list(methods)[::1 if (repeat + index) % 2 else -1]:
                    start = time.perf_counter(); value = methods[name]([row])
                    times[name].append((time.perf_counter() - start) * 1000)
                    if repeat == 0:
                        outputs.setdefault(name, []).append(value.tolist())
        empty = contextual_features(brain, [{'question': '', 'previous_question': ''}])
        assert torch.count_nonzero(empty) == 0
        # Same tokens, different order: baseline invariant, contextual path sensitive.
        ids = brain.tokenizer.encode(rows[0]['question'], add_special_tokens=False)
        ids = torch.tensor([ids, list(reversed(ids))], device=brain.device)
        embeddings = brain.model.get_input_embeddings()(ids).mean(1)
        assert torch.allclose(embeddings[0], embeddings[1], atol=1e-6)
        hidden = brain.model.base_model(input_ids=ids, use_cache=False).last_hidden_state.mean(1)
        order_delta = float((hidden[0] - hidden[1]).abs().max())
        assert order_delta > 1e-6
    assert all(torch.equal(before[k], v) for k, v in brain.state_dict().items())
    assert sha256_file(Path(plan['checkpoint'])) == plan['sha256'][plan['checkpoint']]
    scores = {name: {'median_ms': statistics.median(v),
                     'p95_ms': sorted(v)[int(.95 * (len(v)-1))],
                     'samples': len(v), 'raw_ms': v} for name, v in times.items()}
    result = {'plan_sha256': sha256_file(PLAN), 'cpu': get_cpu_model(),
              'threads': torch.get_num_threads(), 'torch': torch.__version__,
              'model': brain.model_name, 'revision': brain.ancestor_revision,
              'd_model': brain.d_model, 'rss_peak_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'timings': scores, 'checks': {'deterministic': True, 'finite_same_shape': True,
              'empty_zero': True, 'parameters_unchanged': True, 'order_delta_max': order_delta},
              'cost_gate_passed': scores['contextual_mean']['p95_ms'] <= plan['pair_p95_ceiling_ms'],
              'scope': 'Training-wording CPU preflight only; no dialogue scoring, training, reserved evaluation or runtime change.'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:v for k,v in result.items() if k != 'timings'})
    print({k:{n:x for n,x in v.items() if n != 'raw_ms'} for k,v in scores.items()})


if __name__ == '__main__':
    main()

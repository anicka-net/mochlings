"""Measure one-entry frozen question-vector reuse; experiment only."""
import json
from pathlib import Path
import statistics
import time

import torch

from mochi.benchmarks.causal_cpu_benchmark import get_cpu_model
from mochi.checkpoints import sha256_file
from mochi.experiments.question_encoding_preflight import contextual_features
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PLAN = Path('research/tasks/question-reuse-preflight-20261013.json')
OUT = Path('research/results/question-reuse-preflight-20261013')


def reuse_features(brain, row, previous=None):
    """Return exact contextual pair and one-entry cache for the next turn.

    Valid only for a frozen model in eval/inference mode. Caller discards the
    entry at episode boundaries. Misses recompute rather than use stale vectors.
    """
    if brain.model.training or torch.is_grad_enabled():
        raise ValueError('Question reuse requires frozen eval/inference mode')
    wte = brain.model.get_input_embeddings().weight
    identity = (id(brain.model), id(brain.tokenizer), brain.ancestor_revision,
                brain.context.max_tokens, str(brain.device), str(wte.dtype))
    ids = lambda text: tuple(brain.tokenizer.encode(text, add_special_tokens=False)[-brain.context.max_tokens:]) if text else ()
    question = row.get('question') or ''
    prior = row.get('previous_question') or ''
    prior_ids = ids(prior)
    hit = bool(prior_ids and previous is not None and previous['identity'] == identity
               and previous['ids'] == prior_ids)
    if hit:
        prior_vector = previous['vector']
    else:
        prior_vector = contextual_features(brain, [{'question': prior}])[0, :brain.d_model]
    vector = contextual_features(brain, [{'question': question}])[0, :brain.d_model]
    entry = {'identity': identity, 'ids': ids(question), 'vector': vector}
    return torch.cat([vector, prior_vector]).unsqueeze(0), entry, hit


def main():
    plan = json.loads(PLAN.read_text())
    for p, h in plan['sha256'].items():
        assert sha256_file(Path(p)) == h, p
    torch.set_num_threads(plan['threads'])
    brain = TerrariumSession(checkpoint_path=Path(plan['checkpoint']),
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval()
    before = {k: v.detach().clone() for k, v in brain.state_dict().items()}
    records = []
    with torch.inference_mode():
        # First ancestor forward in this process; cold model load is excluded.
        first = {'question': plan['samples'][-1]['question'], 'previous_question': ''}
        start = time.perf_counter(); value, _, _ = reuse_features(brain, first)
        cold_kernel_ms = (time.perf_counter() - start) * 1000
        for index, row in enumerate(plan['samples']):
            _, cache, _ = reuse_features(brain, {'question': row['previous_question']})
            ordinary = dict(row, previous_question='')
            expected = contextual_features(brain, [row])
            for mode in ('uncached_pair', 'reuse_hit', 'episode_start', 'recovery_miss'):
                values = []
                for repeat in range(plan['repeats']):
                    start = time.perf_counter()
                    if mode == 'uncached_pair':
                        actual = contextual_features(brain, [row]); hit = False
                    else:
                        actual, _, hit = reuse_features(brain, ordinary if mode == 'episode_start' else row,
                                                       cache if mode == 'reuse_hit' else None)
                    values.append((time.perf_counter() - start) * 1000)
                    oracle = contextual_features(brain, [ordinary]) if mode == 'episode_start' else expected
                    assert torch.equal(actual, oracle), (index, mode)
                    assert hit == (mode == 'reuse_hit' and bool(row['previous_question']))
                records.append({'sample_index': index, 'mode': mode,
                    'current_tokens': len(brain.tokenizer.encode(row['question'], add_special_tokens=False)[-brain.context.max_tokens:]),
                    'previous_tokens': len(brain.tokenizer.encode(row['previous_question'], add_special_tokens=False)[-brain.context.max_tokens:]),
                    'median_ms': statistics.median(values), 'maximum_ms': max(values), 'raw_ms': values})
    assert all(torch.equal(before[k], v) for k, v in brain.state_dict().items())
    assert sha256_file(Path(plan['checkpoint'])) == plan['sha256'][plan['checkpoint']]
    ordinary_max = max(r['maximum_ms'] for r in records if r['mode'] in ('reuse_hit', 'episode_start'))
    result = {'plan_sha256': sha256_file(PLAN), 'cpu': get_cpu_model(), 'threads': torch.get_num_threads(),
        'torch': torch.__version__, 'cold_kernel_ms': cold_kernel_ms, 'records': records,
        'ordinary_max_ms': ordinary_max, 'ordinary_cost_gate_passed': max(ordinary_max, cold_kernel_ms) <= plan['ordinary_ceiling_ms'],
        'recovery_max_ms': max(r['maximum_ms'] for r in records if r['mode'] == 'recovery_miss'),
        'checks': {'cached_uncached_bit_exact': True, 'frozen_parameters_exact': True, 'checkpoint_exact': True},
        'scope': 'CPU cost and exact reuse only. No runtime change, training, behavioral score or reserved evaluation.'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:v for k,v in result.items() if k != 'records'})
    print([r for r in records if r['sample_index'] == len(plan['samples'])-1])


if __name__ == '__main__':
    main()

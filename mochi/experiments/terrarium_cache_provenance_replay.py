"""Replay contrast cache creation batches through filtering/replacement/appending."""
import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_cache_integrity as audit
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/cache-provenance-replay-20261015.json')
ROOT = Path('runs/cache-provenance-replay-20261015')


def main():
    p = json.loads(PLAN.read_text())
    for path, digest in p['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    prior = json.loads(audit.PLAN.read_text())
    for path, digest in prior['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    brain = audit.retention.LOADER(prior).eval().requires_grad_(False)
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    def load(root):
        with patch.object(history, 'ROOT', Path(root)):
            return history.load_rows('contrast')
    final = load(prior['source_root'])
    covered = load('runs/word-coverage-20261013')
    filtered = load('runs/word-hygiene-20261013')
    replaced = load('runs/question-counterbalance-20261014')
    retained = json.loads(Path(p['retained_indices']).read_text())
    assert len(retained) == len(filtered) == len(replaced) == 8098
    assert len(covered) == 8275 and len(final) == 8560
    assert [history.serialize(r) for r in filtered] == [history.serialize(covered[i]) for i in retained]
    assert [history.serialize(r) for r in final[:8098]] == [history.serialize(r) for r in replaced]
    changed = [i for i, (a, b) in enumerate(zip(filtered, replaced, strict=True)) if history.serialize(a) != history.serialize(b)]
    ranks = {i: j for j, i in enumerate(changed)}
    creation = {'covered': covered, 'replaced': [replaced[i] for i in changed], 'appended': final[8098:]}
    ids = json.loads(Path(p['selection']).read_text())['selected_rows']
    groups = defaultdict(list)
    for i in ids:
        if i >= 8098:
            origin, index = 'appended', i - 8098
        elif i in ranks:
            origin, index = 'replaced', ranks[i]
        else:
            origin, index = 'covered', retained[i]
        assert history.serialize(final[i]) == history.serialize(creation[origin][index])
        groups[(origin, index // 12 * 12)].append((i, index % 12))
    write_json(ROOT / 'creation-batches.json', [{'origin': o, 'start': s, 'final_and_local_indices': pairs} for (o, s), pairs in sorted(groups.items())])
    cache = torch.load(Path(prior['source_root']) / 'embedding-contrast-cache.pt', map_location='cpu', weights_only=True)
    indices = response_indices(brain, final, cache['labels'])
    counts = defaultdict(int)
    for (origin, start), pairs in sorted(groups.items()):
        samples = creation[origin][start:start + 12]
        replay = cache_rows(brain, samples)
        local = response_indices(brain, samples, replay['labels'])
        for i, j in pairs:
            diffs = {k: float((cache[k][indices[i]] - v[local[j]]).abs().max()) for k, v in replay.items()}
            if any(diffs.values()):
                write_json(ROOT / 'mismatch.json', {'origin': origin, 'start': start, 'final_row': i, 'differences': diffs})
                raise AssertionError((origin, start, i, diffs))
            counts[origin] += 1
    for name in ['rehearsal', 'contrast']:
        fields = json.loads(Path(f'runs/cache-batch-replay-20261015/{name}-fields.json').read_text())
        assert not fields['mismatches']
    assert all(torch.equal(v, brain.state_dict()[k]) for k, v in before.items())
    result = {'selected_contrast_rows': len(ids), 'replayed_creation_batches': len(groups), 'selected_rows_by_origin': dict(counts),
              'all_selected_hidden_and_other_fields_bit_exact': True, 'all_16475_rows_input_fields_exact': True,
              'all_model_state_exact': True, 'protocol_sha256': sha256_file(PLAN), 'scope': p['scope']}
    write_json(ROOT / 'results.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()

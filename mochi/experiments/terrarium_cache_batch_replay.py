"""Diagnose regrouping drift using exact original twelve-row cache batches."""
import json
import random
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_cache_integrity as audit
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/cache-batch-replay-20261015.json')
ROOT = Path('runs/cache-batch-replay-20261015')


def main():
    p = json.loads(PLAN.read_text())
    assert sha256_file(Path(__file__)) == p['source_sha256']
    prior = json.loads(audit.PLAN.read_text())
    for path, digest in prior['input_sha256'].items():
        assert sha256_file(Path(path)) == digest, path
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    brain = audit.retention.LOADER(prior).eval().requires_grad_(False)
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    source = Path(prior['source_root'])
    with patch.object(history, 'ROOT', source):
        data = {n: history.load_rows(n) for n in ['rehearsal', 'contrast']}
    questions = sorted({r[k] for rows in data.values() for r in rows for k in ['question', 'previous_question']})
    with torch.no_grad():
        vectors = brain.speech_utterance_features([{'question': q} for q in questions])[:, :512]
    lookup = dict(zip(questions, vectors, strict=True))
    results = {}
    rng = random.Random(prior['seed'])
    for name, rows in data.items():
        cache = torch.load(source / f'embedding-{name}-cache.pt', map_location='cpu', weights_only=True)
        indices = response_indices(brain, rows, cache['labels'])
        bad = []
        with torch.no_grad():
            for i, row in enumerate(rows):
                words = torch.cat([lookup[row['question']], lookup[row['previous_question']]])
                sensory = brain.speech_features(brain.encoder.encode([row['observation']]))[0]
                if not (torch.equal(cache['utterances'][indices[i]], words.expand(len(indices[i]), -1)) and
                        torch.equal(cache['sensory'][indices[i]], sensory.expand(len(indices[i]), -1))):
                    bad.append(i)
        write_json(ROOT / f'{name}-fields.json', {'rows': len(rows), 'mismatches': bad})
        assert not bad, (name, bad)
        selected = {}
        for i, row in enumerate(rows):
            selected.setdefault(row['question'], i)
        ids = sorted(set(selected.values()) | set(rng.sample(range(len(rows)), prior['random_extra_rows'])))
        starts = sorted({i // 12 * 12 for i in ids})
        write_json(ROOT / f'{name}-selection.json', {'selected_rows': ids, 'original_batch_starts': starts})
        count = 0
        for start in starts:
            samples = rows[start:start + 12]
            positions = torch.cat(indices[start:start + 12])
            expected = cache_rows(brain, samples)
            differences = {k: float((cache[k][positions] - v).abs().max()) for k, v in expected.items()}
            if any(differences.values()):
                write_json(ROOT / f'{name}-mismatch-{start}.json', differences)
                torch.save(expected, ROOT / f'{name}-mismatch-{start}.pt')
                raise AssertionError((name, start, differences))
            count += len(samples)
        results[name] = {'all_row_fields_exact': True, 'rows': len(rows), 'unique_queries': len(selected),
                         'selected_rows': len(ids), 'replayed_original_batches': len(starts),
                         'replayed_rows': count, 'all_replayed_fields_including_hidden_bit_exact': True}
        print(name, results[name], flush=True)
    assert all(torch.equal(v, brain.state_dict()[k]) for k, v in before.items())
    write_json(ROOT / 'results.json', {'datasets': results, 'all_model_state_exact': True,
                                     'protocol_sha256': sha256_file(PLAN), 'scope': p['scope']})


if __name__ == '__main__':
    main()

"""Remove two unsuitable training question/target pairs; retain exact cached inputs."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_coverage as coverage
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/word-hygiene-plan-20261013.json')
ROOT = Path('runs/word-hygiene-20261013')


def usable(row, excluded):
    """Offline data hygiene, never an inference-time question classifier."""
    fields = [row['question'], row['previous_question'], row['text']]
    return not any(question.casefold() in field.casefold()
                   for question in excluded for field in fields)


def prepare(plan):
    retention.prepare(plan)
    brain = retention.preserved_loader(plan)
    old = original.rows('contrast')
    selected = [i for i, row in enumerate(old) if usable(row, plan['excluded_questions'])]
    assert len(selected) < len(old) and selected
    rows = [old[i] for i in selected]
    source = ROOT/'embedding-contrast-cache.pt'
    receipts = json.loads((ROOT/'cache-receipts.json').read_text())
    assert sha256_file(source) == receipts['embedding-contrast']['sha256']
    cache = torch.load(source, map_location='cpu', weights_only=True)
    old_indices = response_indices(brain, old, cache['labels'])
    positions = torch.cat([old_indices[i] for i in selected])
    subset = {name: tensor[positions] for name, tensor in cache.items()}
    indices = response_indices(brain, rows, subset['labels'])
    retention.word_configure(brain, 'readout', plan['rates'])
    verified = history.verify_cache(brain, rows, subset, indices)
    audit = history.row_audit(original.rows('rehearsal') + rows)
    coverage.replace_link('contrast-rows.json', [history.serialize(row) for row in rows])
    coverage.replace_link('embedding-contrast-cache.pt', tensor=subset)
    schedule = original.covering_schedule(history.groups(rows), plan['steps'], plan['batch_contrast'], plan['seed']+1)
    coverage.replace_link('contrast-schedule.json', schedule)
    receipts['embedding-contrast'] = {**verified, 'sha256': sha256_file(source), 'tokens': len(subset['labels'])}
    coverage.replace_link('cache-receipts.json', receipts)
    write_json(ROOT/'selected-contrast-indices.json', selected)
    manifest = json.loads((ROOT/'manifest.json').read_text())
    old_count = len(json.loads(Path(plan['original_contrast_rows']).read_text()))
    assert selected[:old_count] == list(range(old_count)), 'Old legitimate contrasts must remain intact'
    manifest['source_new_question_counts'] = manifest.pop('new_question_counts', {})
    manifest.update(contrast_rows=len(rows), new_rows=len(rows)-old_count,
        excluded_rows=len(old)-len(rows), raw_input_audit=audit,
        active_input_audits={'scope': 'Exact subset of previously contradiction-free active inputs; no new features, targets or prefixes introduced.'},
        cache_subset={'row_order_preserved': True, 'source_rows': len(old), 'selected_rows': len(rows),
            'whole_response_and_eos_indices': True, 'all_four_fields_selected_by_same_token_positions': True})
    manifest['sha256'] = {name: sha256_file(ROOT/name) for name in manifest['sha256']}
    manifest['sha256']['selected-contrast-indices.json'] = sha256_file(ROOT/'selected-contrast-indices.json')
    write_json(ROOT/'manifest.json', manifest)
    for variant in ('plain', 'anchored'):
        (ROOT/variant/'selected-contrast-indices.json').symlink_to((ROOT/'selected-contrast-indices.json').resolve())
        (ROOT/variant/'manifest.json').write_bytes((ROOT/'manifest.json').read_bytes())
    print('Prepared exact training subset', len(rows), 'excluded', len(old)-len(rows), audit, verified, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'train', 'control', 'baseline'])
    args = parser.parse_args(); plan = json.loads(PLAN.read_text()); retention.check(plan)
    assert sha256_file(Path(__file__)) == plan['hygiene_source_sha256']
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    with patch.object(retention, 'ROOT', ROOT), patch.object(retention, 'PLAN', PLAN), patch.object(original, 'ROOT', ROOT), patch.object(original, 'PLAN', PLAN), patch.object(coverage, 'ROOT', ROOT):
        if args.operation == 'prepare': prepare(plan)
        elif args.operation == 'train': retention.train(plan, 'anchored')
        else:
            original.check(plan); out = ROOT/args.operation; out.mkdir(exist_ok=False)
            brain = retention.LOADER(plan) if args.operation == 'baseline' else retention.TerrariumSession(checkpoint_path=plan['control_candidate'], habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain, plan, out, 'embedding')


if __name__ == '__main__': main()

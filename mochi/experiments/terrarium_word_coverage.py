"""Broader training wording under the same word-only retention constraint."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_dialogue import PHRASES, equivalent
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/word-coverage-plan-20261013.json')
ROOT = Path('runs/word-coverage-20261013')


def normalize(text):
    return ' '.join(text.lower().strip().rstrip('.!?').split())


def strings(value):
    if isinstance(value, str):
        yield normalize(value)
    elif isinstance(value, dict):
        for item in value.values(): yield from strings(item)
    elif isinstance(value, list):
        for item in value: yield from strings(item)


def check(plan):
    retention.check(plan)
    assert sha256_file(Path(__file__)) == plan['coverage_source_sha256']


def broaden(brain, episodes, transcripts, phrases, copies):
    counts = Counter(); rows = []
    for episode, transcript in zip(episodes, transcripts, strict=True):
        assert episode['seed'] == transcript['seed']
        assert len(episode['turns']) == 5
        rephrased = deepcopy(episode)
        for position, prior in enumerate(rephrased['turns']):
            key = 'ambiguous' if prior['kind'] == 'clarify' else prior['kind']
            pool = phrases[key]
            prior['question'] = pool[(episode['seed'] + position*7) % len(pool)]
        for index in range(6):
            turn = episode['turns'][min(index, 4)]
            previous = episode['turns'][index-1] if index else None
            correct = index == 0 or equivalent(transcript['turns'][index-1]['generated'], previous['target'])
            answers = history.targets(turn, previous, correct)
            answers.update(history.native_answers(episode, turn))
            for kind, target in answers.items():
                key = 'ambiguous' if kind == 'clarify' else kind
                for copy in range(copies):
                    question = phrases[key][counts[key] % len(phrases[key])]
                    counts[key] += 1
                    current = {**turn, 'question': question, 'kind': kind, 'target': target}
                    source = episode if copy == 0 else rephrased
                    rows.append(history.at_prefix(brain, source, index,
                        [prior['target'] for prior in episode['turns'][:index]], current))
            if index == 5:
                current = {**turn, 'question': 'Hi!', 'kind': 'greeting', 'target': 'Hi!'}
                rows.append(history.at_prefix(brain, rephrased, index,
                    [prior['target'] for prior in episode['turns']], current))
    assert all(counts[key] >= len(questions) for key, questions in phrases.items())
    return rows, dict(counts)


def replace_link(name, data=None, tensor=None):
    """Replace only this new phase's owned reuse links; retain prior artifacts."""
    path = ROOT/name
    assert path.is_symlink(), path
    path.unlink()
    if tensor is None: write_json(path, data)
    else: torch.save(tensor, path)
    for variant in ('plain', 'anchored'):
        child = ROOT/variant/name
        assert child.is_symlink(), child
        child.unlink(); child.symlink_to(path.resolve())


def prepare(plan):
    used = set(strings(PHRASES))
    for path in plan['prior_phrase_plans']:
        used.update(strings(json.loads(Path(path).read_text())))
    training = list(strings(plan['new_train_phrases']))
    development = list(strings(plan['development_phrases']))
    assert len(training) == len(set(training)) and not set(training) & used
    assert not set(training) & set(development)
    retention.prepare(plan)
    brain = retention.preserved_loader(plan)
    episodes = json.loads(Path(plan['native_training_episodes']).read_text())
    transcripts = json.loads(Path(plan['parent_training_transcripts']).read_text())
    assert [ep['seed'] for ep in episodes] == plan['train_seeds']
    new, counts = broaden(brain, episodes, transcripts, plan['new_train_phrases'], plan['new_questions_per_prefix_kind'])
    old = original.rows('contrast'); rehearsal = original.rows('rehearsal')
    contrasts = old + new
    audit = history.row_audit(rehearsal + contrasts)
    active = history.active_input_audit(brain, rehearsal + contrasts)
    replace_link('contrast-rows.json', [history.serialize(row) for row in contrasts])
    schedule = original.covering_schedule(history.groups(contrasts), plan['steps'], plan['batch_contrast'], plan['seed']+1)
    replace_link('contrast-schedule.json', schedule)
    cache = cache_rows(brain, contrasts)
    indices = response_indices(brain, contrasts, cache['labels'])
    retention.word_configure(brain, 'readout', plan['rates'])
    verified = history.verify_cache(brain, contrasts, cache, indices)
    replace_link('embedding-contrast-cache.pt', tensor=cache)
    receipts = json.loads((ROOT/'cache-receipts.json').read_text())
    receipts['embedding-contrast'] = {**verified, 'sha256': sha256_file(ROOT/'embedding-contrast-cache.pt'), 'tokens': len(cache['labels'])}
    replace_link('cache-receipts.json', receipts)
    manifest = json.loads((ROOT/'manifest.json').read_text())
    manifest.update(contrast_rows=len(contrasts), new_rows=len(new), new_question_counts=counts, raw_input_audit=audit)
    manifest['active_input_audits'] = {'embedding': active}
    manifest['sha256'] = {name: sha256_file(ROOT/name) for name in manifest['sha256']}
    write_json(ROOT/'manifest.json', manifest)
    for variant in ('plain', 'anchored'):
        (ROOT/variant/'manifest.json').write_bytes((ROOT/'manifest.json').read_bytes())
    print('Broader coverage prepared', manifest['contrast_rows'], manifest['new_rows'], counts, audit, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'train', 'control', 'baseline'])
    args = parser.parse_args(); plan = json.loads(PLAN.read_text()); check(plan)
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    with patch.object(retention, 'ROOT', ROOT), patch.object(retention, 'PLAN', PLAN), patch.object(original, 'ROOT', ROOT), patch.object(original, 'PLAN', PLAN):
        if args.operation == 'prepare': prepare(plan)
        elif args.operation == 'train': retention.train(plan, 'anchored')
        else:
            original.check(plan); out = ROOT/args.operation; out.mkdir(exist_ok=False)
            brain = retention.LOADER(plan) if args.operation == 'baseline' else retention.TerrariumSession(checkpoint_path=plan['control_candidate'], habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain, plan, out, 'embedding')


if __name__ == '__main__': main()

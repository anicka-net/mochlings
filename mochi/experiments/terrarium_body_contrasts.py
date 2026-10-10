"""Paired physiology supervision; no runtime intent labels or new architecture."""
from collections import defaultdict
from copy import deepcopy
import argparse
import json
from pathlib import Path
import random
import shutil

import torch
import torch.nn.functional as F

from mochi.checkpoints import sha256_file
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import (
    PHRASES, body_replies, capture_turn, evaluate, flatten, metrics,
)
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PARENT_SHA = '2ad4b2e98dd06911ed328db7a8d3b079034b70f1916a6ce6257da3a036c770d2'


def paired_episodes(session, seeds):
    """Real reset worlds with prescribed body fixtures and neutral gold history."""
    episodes = []
    for seed in seeds:
        session.reset_world(seed)
        rng = random.Random(seed)
        energy, curiosity = rng.choice([.45, .65, .85]), rng.choice([.25, .5, .75])
        for kind in ('hungry', 'sleepy', 'state', 'need'):
            cases = ([((.15, .15), (.65, .15)), ((.34, .15), (.36, .15)),
                      ((.15, .9), (.65, .9)), ((.34, .9), (.36, .9))] if kind == 'hungry'
                     else [((.15, .15), (.15, .9)), ((.15, .84), (.15, .86)),
                           ((.65, .15), (.65, .9)), ((.65, .84), (.65, .86))] if kind == 'sleepy'
                     else [((.15, .15), (.65, .15)), ((.34, .84), (.36, .84)),
                           ((.65, .15), (.65, .9)), ((.65, .84), (.65, .86))])
            for case, bodies in enumerate(cases):
                question = rng.choice(PHRASES['train'][kind])
                warm = (seed + case) % 2
                for variant, (hunger, fatigue) in enumerate(bodies):
                    session.habitat.body_state = BodyState(
                        energy=energy, hunger=hunger, fatigue=fatigue, curiosity=curiosity)
                    prior = [('Hi!', 'Hi!', 'greeting'),
                             ('Thanks!', 'You are welcome.', 'thanks'),
                             ('Hello!', 'Hi!', 'greeting')] if warm else []
                    turns = [capture_turn(session, q, a, k) for q, a, k in prior]
                    turns.append(capture_turn(session, question,
                                              body_replies(session.habitat.body_state)[kind], kind))
                    episodes.append({'seed': seed, 'family': 'paired_body',
                                     'pair': f'{seed}:{kind}:{case}', 'variant': variant,
                                     'turns': turns})
    return episodes


def final_rows(brain, episodes):
    return [flatten(brain, [ep])[-1] for ep in episodes]


def cache_rows(brain, rows):
    chunks = {k: [] for k in ('hidden', 'labels', 'sensory', 'utterances')}
    with torch.no_grad():
        for start in range(0, len(rows), 12):
            samples = rows[start:start + 12]
            hidden, labels = hidden_targets(brain, samples)
            keep = labels != -100
            chunks['hidden'].append(hidden[keep])
            chunks['labels'].append(labels[keep])
            sensory = brain.speech_features(brain.encoder.encode([r['observation'] for r in samples]))
            words = brain.speech_utterance_features(samples)
            for key, value in [('sensory', sensory), ('utterances', words)]:
                chunks[key].append(value[:, None, :].expand(-1, hidden.size(1), -1)[keep])
    return {k: torch.cat(v) for k, v in chunks.items()}


def response_indices(brain, rows, labels):
    indices, offset = [], 0
    for row in rows:
        gold = torch.tensor(brain.tokenizer.encode(row['target'], add_special_tokens=False)
                            + [brain.tokenizer.eos_token_id])
        assert torch.equal(labels[offset:offset + len(gold)], gold)
        indices.append(torch.arange(offset, offset + len(gold)))
        offset += len(gold)
    assert offset == len(labels)
    return indices


def fit(brain, cache, rows, indices):
    with torch.no_grad():
        predictions = torch.cat([brain.speech_logits(cache['hidden'][i:i + 128],
            cache['sensory'][i:i + 128], cache['utterances'][i:i + 128]).argmax(-1)
            for i in range(0, len(cache['labels']), 128)])
    counts = defaultdict(lambda: {'correct': 0, 'total': 0})
    for row, positions in zip(rows, indices):
        good = int(torch.equal(predictions[positions], cache['labels'][positions]))
        for kind in ('all', row['kind']):
            counts[kind]['correct'] += good
            counts[kind]['total'] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261011)
    parent_run = Path('runs/terrarium-dialogue-utterance-20261010')
    parent = parent_run / 'candidate.pt'
    assert sha256_file(parent) == PARENT_SHA
    data = Path('runs/terrarium-dialogue-data-v5-20261010')
    session = TerrariumSession(checkpoint_path=parent,
                              habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    assert not bool(brain.speech_attention_adapters.enabled)
    episodes = paired_episodes(session, range(14000, 14032))
    write_json(out / 'paired-train.json', episodes)
    pairs = final_rows(brain, episodes)
    old = flatten(brain, json.loads((data / 'train.json').read_text()), augment=True)
    dev = json.loads((data / 'development.json').read_text())
    write_json(out / 'plan.json', {'parent_sha256': PARENT_SHA, 'steps': 6000,
        'pair_worlds': [14000, 14031], 'paired_rows': len(pairs), 'old_rows': len(old),
        'sampling': '8 complete body pairs plus 16 kind-balanced original responses',
        'loss': 'mean CE per response, then mean responses',
        'learning_rates': {'numeric_body': .003, 'decoder': .0003, 'words': .0001},
        'schedule': 'cosine to .00005', 'development_checks': [2000, 4000, 6000],
        'selection': 'complete episodes then turns; reserved untouched',
        'data_sha256': {k: sha256_file(data / f'{k}.json') for k in ['train', 'development', 'reserved']},
        'paired_data_sha256': sha256_file(out / 'paired-train.json'),
        'source_sha256': {p: sha256_file(Path(p)) for p in [__file__,
            'mochi/brain/causal.py', 'mochi/experiments/terrarium_dialogue.py',
            'mochi/perception/encoder.py']}})
    baseline = metrics(evaluate(brain, dev))
    assert baseline['turn_rate'] == 106 / 120 and baseline['episode_rate'] == 16 / 24
    write_json(out / 'baseline.json', baseline)
    for p in brain.parameters():
        p.requires_grad_(False)
    for module in [brain.speech_readout, brain.speech_readout_conditioner,
                   brain.speech_body_conditioner, brain.speech_utterance_conditioner]:
        module.requires_grad_(True)
    frozen = {n: p.detach().clone() for n, p in brain.named_parameters() if not p.requires_grad}
    plain = language_loss(brain)
    cache = cache_rows(brain, pairs)
    old_cache = torch.load(parent_run / 'frozen-cache.pt', map_location='cpu', weights_only=True)
    old_indices = response_indices(brain, old, old_cache['labels'])
    with torch.no_grad():
        old_words = []
        for start in range(0, len(old), 128):
            for indices, words in zip(old_indices[start:start + 128],
                                      brain.speech_utterance_features(old[start:start + 128])):
                old_words.append(words.expand(len(indices), -1))
        old_cache['utterances'] = torch.cat(old_words)
        check = cache_rows(brain, old[:12])
        for key in check:
            assert torch.equal(check[key], old_cache[key][:len(check[key])]), key
    # Cache storage is part of the run, never a volatile /tmp dependency.
    torch.save(cache, out / 'paired-cache.pt')
    rows = pairs + old
    pair_indices = response_indices(brain, pairs, cache['labels'])
    offset = len(cache['labels'])
    indices = pair_indices + [i + offset for i in old_indices]
    cache = {key: torch.cat([cache[key], old_cache[key]]) for key in cache}
    groups = defaultdict(list)
    for i, row in enumerate(old):
        groups[row['kind']].append(i + len(pairs))
    write_json(out / 'fit-before.json', fit(brain, cache, rows, indices))
    opt = torch.optim.AdamW([
        {'params': list(brain.speech_readout_conditioner.parameters()) + list(brain.speech_body_conditioner.parameters()), 'lr': .003},
        {'params': brain.speech_readout.parameters(), 'lr': .0003},
        {'params': brain.speech_utterance_conditioner.parameters(), 'lr': .0001}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000, eta_min=.00005)
    rng = random.Random(20261011)
    candidates = []
    for step in range(1, 6001):
        selected = []
        for _ in range(8):
            pair = rng.randrange(len(pairs) // 2) * 2
            selected.extend([pair, pair + 1])
        selected += [rng.choice(groups[rng.choice(list(groups))]) for _ in range(16)]
        positions = torch.cat([indices[i] for i in selected])
        lengths = torch.tensor([len(indices[i]) for i in selected])
        which = torch.repeat_interleave(torch.arange(32), lengths)
        opt.zero_grad()
        logits = brain.speech_logits(cache['hidden'][positions], cache['sensory'][positions],
                                     cache['utterances'][positions])
        token_loss = F.cross_entropy(logits, cache['labels'][positions], reduction='none')
        value = (torch.zeros(32).scatter_add_(0, which, token_loss) / lengths).mean()
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad], 1.)
        opt.step()
        scheduler.step()
        if step % 500 == 0:
            print('Step', step, 'loss', value.item(), flush=True)
        if step in [2000, 4000, 6000]:
            path = out / f'step-{step}.pt'
            brain.save_bridge_checkpoint(path, extra_meta={'parent_sha256': PARENT_SHA, 'paired_body_steps': step})
            transcript = evaluate(brain, dev)
            result = metrics(transcript)
            write_json(out / f'development-{step}.json', {'metrics': result, 'transcripts': transcript})
            candidates.append((result['episode_rate'], result['turn_rate'], path))
            print('Development', step, result, flush=True)
    for n, p in brain.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    assert language_loss(brain) == plain
    best = max(candidates, key=lambda x: (x[0], x[1]))
    shutil.copyfile(best[2], out / 'candidate.pt')
    brain.load_bridge_checkpoint(out / 'candidate.pt')
    write_json(out / 'fit-after.json', fit(brain, cache, rows, indices))
    transcript = evaluate(brain, dev)
    write_json(out / 'transcripts.json', transcript)
    write_json(out / 'results.json', {**metrics(transcript), 'selected_step': best[2].name,
        'checkpoint_sha256': sha256_file(out / 'candidate.pt'),
        'all_non_speech_parameters_exact': True, 'plain_language_exact': True})


if __name__ == '__main__':
    main()

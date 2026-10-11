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
from mochi.experiments.dialogue_contrast_helpers import balanced_indices
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import (
    PHRASES, body_replies, capture_turn, evaluate, flatten, metrics,
)
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

PARENT_SHA = '2ad4b2e98dd06911ed328db7a8d3b079034b70f1916a6ce6257da3a036c770d2'


def paired_episodes(session, seeds, factorial=False):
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
            if factorial:
                hungry_pairs = [((low, f), (high, f))
                    for f in ([.15, .84, .86, .9] if kind == 'hungry' else [.15, .84])
                    for low, high in [(.15, .65), (.34, .36)]]
                sleepy_pairs = [((h, low), (h, high))
                    for h in [.15, .34, .36, .65]
                    for low, high in [(.15, .9), (.84, .86)]]
                cases = hungry_pairs if kind == 'hungry' else sleepy_pairs if kind == 'sleepy' else hungry_pairs + sleepy_pairs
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


def recovery_episodes(episodes, count):
    """Rephrase legitimate training dialogue; keep observed traces/targets fixed."""
    result = []
    for ep in episodes[:count]:
        for greeting in ('Hi', 'Hello'):
            variant = deepcopy(ep)
            words = {'greeting': greeting, 'state': 'How are you doing?',
                     'hungry': 'Do you want food?', 'sleepy': 'Do you want to rest?',
                     'need': 'What would you like?', 'why': 'Why though?'}
            for turn in variant['turns']:
                if turn['kind'] in words:
                    turn['question'] = words[turn['kind']]
                    assert turn['question'] in PHRASES['train'][turn['kind']]
            result.append(variant)
    return result


def own_history_rows(brain, episodes):
    """Gold next answers after actual model replies, including its mistakes."""
    transcripts = evaluate(brain, episodes)
    generated = deepcopy(episodes)
    targets = []
    for ep, replay in zip(generated, transcripts, strict=True):
        for turn, reply in zip(ep['turns'], replay['turns'], strict=True):
            targets.append(turn['target'])
            turn['target'] = reply['generated']
    rows = flatten(brain, generated)
    for row, target in zip(rows, targets, strict=True):
        row['target'] = target
    return rows, transcripts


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


def contrast_positions(indices, labels):
    """Locate the first differing answer token after an identical gold prefix."""
    positions = []
    for left, right in zip(indices[::2], indices[1::2]):
        a, b = labels[left], labels[right]
        differing = (a[:min(len(a), len(b))] != b[:min(len(a), len(b))]).nonzero()
        if not len(differing):
            raise ValueError('Body pair has no differing answer token')
        offset = int(differing[0].item())
        positions.extend([int(left[offset]), int(right[offset])])
    return positions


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
    parser.add_argument('--checkpoint', type=Path,
                        default=Path('runs/terrarium-dialogue-utterance-20261010/candidate.pt'))
    parser.add_argument('--parent-sha256', default=PARENT_SHA)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--focus-contrast-token', action='store_true')
    parser.add_argument('--factorial-body-pairs', action='store_true')
    parser.add_argument('--recovery-world-count', type=int, default=0)
    parser.add_argument('--care-body-features', action='store_true')
    parser.add_argument('--care-body-categories', action='store_true')
    parser.add_argument('--extra-dialogue-data', type=Path, default=None)
    parser.add_argument('--extra-response-count', type=int, default=0,
                        help='Additional kind-balanced extra-data responses per batch; default preserves the original mixed sampling')
    args = parser.parse_args()
    if args.steps < 2 or args.steps % 2:
        parser.error('--steps must be a positive even integer >=2')
    if not 0 <= args.recovery_world_count <= 384:
        parser.error('--recovery-world-count must be between0and384')
    if args.extra_response_count < 0 or (args.extra_response_count and args.extra_dialogue_data is None):
        parser.error('--extra-response-count requires extra data and must be nonnegative')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261011)
    parent_run = Path('runs/terrarium-dialogue-utterance-20261010')
    parent = args.checkpoint
    assert sha256_file(parent) == args.parent_sha256
    checks = [2000, 4000, 6000] if args.steps == 6000 else [args.steps // 2, args.steps]
    data = Path('runs/terrarium-dialogue-data-v5-20261010')
    session = TerrariumSession(checkpoint_path=parent,
                              habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    assert not bool(brain.speech_attention_adapters.enabled)
    episodes = paired_episodes(session, range(14000, 14032), factorial=args.factorial_body_pairs)
    write_json(out / 'paired-train.json', episodes)
    pairs = final_rows(brain, episodes)
    train_episodes = json.loads((data / 'train.json').read_text())
    old = flatten(brain, train_episodes, augment=True)
    orig_dev = json.loads((data / 'development.json').read_text())
    orig_baseline = metrics(evaluate(brain, orig_dev))
    parent_plan_path = parent.parent / 'plan.json'
    parent_plan = json.loads(parent_plan_path.read_text()) if parent_plan_path.exists() else {}
    if parent_plan.get('extra_dialogue_data'):
        parent_dev_path = Path(parent_plan['extra_dialogue_data']) / 'development.json'
        assert sha256_file(parent_dev_path) == parent_plan['extra_hashes']['data_sha256']['development']
        parent_dev = json.loads(parent_dev_path.read_text())
        parent_baseline = metrics(evaluate(brain, parent_dev))
    else:
        parent_baseline = orig_baseline
    expected = json.loads((parent.parent / 'results.json').read_text())
    for key in ['turn_rate', 'episode_rate', 'by_kind']:
        assert parent_baseline[key] == expected[key], key
    write_json(out / 'original-baseline.json', orig_baseline)
    if args.extra_dialogue_data:
        dev = json.loads((args.extra_dialogue_data / 'development.json').read_text())
        baseline = metrics(evaluate(brain, dev))
        extra_episodes = json.loads((args.extra_dialogue_data / 'train.json').read_text())
        extra_rows = flatten(brain, extra_episodes, augment=False)
        extra_hashes = {
            'plan_sha256': sha256_file(args.extra_dialogue_data / 'plan.json'),
            'data_sha256': {
                'train': sha256_file(args.extra_dialogue_data / 'train.json'),
                'development': sha256_file(args.extra_dialogue_data / 'development.json'),
                'reserved_bytes_sha256': sha256_file(args.extra_dialogue_data / 'reserved.json'),
            },
        }
    else:
        dev = orig_dev
        baseline = orig_baseline
        extra_rows = []
        extra_hashes = None
    write_json(out / 'baseline.json', baseline)
    src_hashes = {p: sha256_file(Path(p)) for p in [
        __file__, 'mochi/brain/causal.py', 'mochi/experiments/terrarium_dialogue.py',
        'mochi/perception/encoder.py'
    ]}
    if Path('mochi/experiments/terrarium_dialogue_broader.py').exists():
        src_hashes['mochi/experiments/terrarium_dialogue_broader.py'] = sha256_file(
            Path('mochi/experiments/terrarium_dialogue_broader.py')
        )
    src_hashes['mochi/experiments/dialogue_contrast_helpers.py'] = sha256_file(
        Path('mochi/experiments/dialogue_contrast_helpers.py'))
    write_json(out / 'plan.json', {'parent_sha256': args.parent_sha256, 'steps': args.steps,
        'pair_worlds': [14000, 14031], 'paired_rows': len(pairs), 'old_rows': len(old),
        'extra_dialogue_data': str(args.extra_dialogue_data) if args.extra_dialogue_data else None,
        'extra_rows': len(extra_rows), 'extra_hashes': extra_hashes,
        'extra_response_count': args.extra_response_count,
        'sampling': (f'16 paired rows +{8 if args.recovery_world_count else 16} original'
                     f' +{8 if args.recovery_world_count else 0} recovery'
                     f' +{args.extra_response_count} explicit extra responses'
                     if args.extra_response_count else
                     '8 complete body pairs (kind-balanced when factorial) plus 16 kind-balanced original responses'),
        'loss': 'mean CE per response, then mean responses',
        'contrast_token_loss_weight': .5 if args.focus_contrast_token else 0,
        'factorial_body_pairs': args.factorial_body_pairs,
        'recovery_world_count': args.recovery_world_count,
        'care_body_features': args.care_body_features or bool(brain.speech_readout.use_care_body_features),
        'care_body_categories': args.care_body_categories or bool(brain.speech_readout.use_care_body_categories),
        'recovery_sampling': '8 own-history +8 original responses; retain8completebodypairs' if args.recovery_world_count else None,
        'learning_rates': {'numeric_body': .003, 'decoder': .0003, 'words': .0001},
        'schedule': 'cosine to .00005', 'development_checks': checks,
        'selection': 'complete episodes then turns; reserved untouched',
        'data_sha256': {k: sha256_file(data / f'{k}.json') for k in ['train', 'development', 'reserved']},
        'paired_data_sha256': sha256_file(out / 'paired-train.json'),
        'source_sha256': src_hashes})
    recovery = []
    if args.recovery_world_count:
        native = [ep for ep in train_episodes if not ep.get('cue_variant', 0) and 14000 <= ep['seed'] <= 14383]
        histories = recovery_episodes(native, args.recovery_world_count)
        write_json(out / 'recovery-train.json', histories)
        recovery, rollout = own_history_rows(brain, histories)
        write_json(out / 'recovery-rollout.json', rollout)
        write_json(out / 'recovery-provenance.json', {
            'collection_checkpoint_sha256': args.parent_sha256,
            'data_sha256': sha256_file(out / 'recovery-train.json'),
            'worlds': sorted({ep['seed'] for ep in histories}), 'rows': len(recovery),
            'scope': 'own speech history on recorded observed physical traces from original native 14000..14383 worlds; no live action-policy rollout'})
    for p in brain.parameters():
        p.requires_grad_(False)
    for module in [brain.speech_readout, brain.speech_readout_conditioner,
                   brain.speech_body_conditioner, brain.speech_utterance_conditioner]:
        module.requires_grad_(True)
    if (args.care_body_features or args.care_body_categories
            or bool(brain.speech_readout.use_care_body_features)
            or bool(brain.speech_readout.use_care_body_categories)):
        brain.speech_body_conditioner[0].requires_grad_(False)
    frozen = {n: p.detach().clone() for n, p in brain.named_parameters() if not p.requires_grad}
    plain = language_loss(brain)
    previous_cache = parent.parent / 'paired-cache.pt'
    matching_data = (previous_cache.exists() and
        sha256_file(out / 'paired-train.json') == sha256_file(parent.parent / 'paired-train.json'))
    if matching_data:
        assert sha256_file(out / 'paired-train.json') == sha256_file(parent.parent / 'paired-train.json')
        cache = torch.load(previous_cache, map_location='cpu', weights_only=True)
        check = cache_rows(brain, pairs[:12])
        for key in check:
            assert torch.equal(check[key], cache[key][:len(check[key])]), key
        write_json(out / 'cache-reuse.json', {'sha256': sha256_file(previous_cache),
            'paired_data_exact': True, 'first_chunk_exact': True})
    else:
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
    extra_indices = []
    if args.extra_dialogue_data:
        extra_cache = cache_rows(brain, extra_rows)
        extra_indices = response_indices(brain, extra_rows, extra_cache['labels'])
        all_cache = {key: torch.cat([old_cache[key], extra_cache[key]]) for key in old_cache}
    else:
        all_cache = old_cache
    rows = pairs + old + extra_rows
    pair_indices = response_indices(brain, pairs, cache['labels'])
    decisions = contrast_positions(pair_indices, cache['labels'])
    old_offset = len(cache['labels'])
    extra_offset = old_offset + len(old_cache['labels'])
    indices = pair_indices + [i + old_offset for i in old_indices] + [i + extra_offset for i in extra_indices]
    cache = {key: torch.cat([cache[key], all_cache[key]]) for key in cache}
    recovery_groups = defaultdict(list)
    if recovery:
        recovery_cache = cache_rows(brain, recovery)
        recovery_indices = response_indices(brain, recovery, recovery_cache['labels'])
        offset = len(cache['labels'])
        first_row = len(rows)
        indices += [i + offset for i in recovery_indices]
        rows += recovery
        cache = {key: torch.cat([cache[key], recovery_cache[key]]) for key in cache}
        torch.save(recovery_cache, out / 'recovery-cache.pt')
        for i, row in enumerate(recovery):
            recovery_groups[row['kind']].append(first_row + i)
    groups = defaultdict(list)
    extra_groups = defaultdict(list)
    for i, row in enumerate(old):
        groups[row['kind']].append(i + len(pairs))
    for i, row in enumerate(extra_rows):
        index = i + len(pairs) + len(old)
        extra_groups[row['kind']].append(index)
        if not args.extra_response_count:
            groups[row['kind']].append(index)
    pair_groups = defaultdict(list)
    for i in range(0, len(pairs), 2):
        pair_groups[pairs[i]['kind']].append(i)
    change_features = ((args.care_body_features and not bool(brain.speech_readout.use_care_body_features))
                       or (args.care_body_categories and not bool(brain.speech_readout.use_care_body_categories)))
    if change_features:
        care = Path('runs/terrarium-care-20261010-v3/candidate.pt')
        assert sha256_file(care) == 'fabd48124a18aa1883ea335fbe228a6d0f16c875a47fef297efde20b651dd017'
        original = torch.load(care, map_location='cpu', weights_only=True)['speech_start_head']
        for key, value in brain.speech_start_head.named_parameters():
            assert torch.equal(value, original[key]), key
        with torch.no_grad():
            bodies = cache['sensory'][:, :4]
            previous = brain.speech_body_conditioner[2](brain.speech_body_features(bodies))
            if args.care_body_features:
                brain.speech_readout.use_care_body_features.fill_(True)
            if args.care_body_categories:
                brain.speech_readout.use_care_body_categories.fill_(True)
            learned = brain.speech_body_features(bodies)
            design = torch.cat([learned, torch.ones(len(learned), 1)], dim=-1)
            solution = torch.linalg.lstsq(design, previous, rcond=1e-4, driver='gelsd').solution
            assert torch.isfinite(solution).all()
            brain.speech_body_conditioner[2].weight.copy_(solution[:-1].T)
            brain.speech_body_conditioner[2].bias.copy_(solution[-1])
            write_json(out / 'body-feature-initialization.json', {
                'source_checkpoint_sha256': sha256_file(care), 'classifier_parameters_exact': True,
                'initializer': 'least squares to parent conditioner on training bodies only; rcond1e-4',
                'mse': F.mse_loss(design @ solution, previous).item(),
                'trainable_parameters': sum(p.numel() for p in brain.parameters() if p.requires_grad)})
    write_json(out / 'fit-before.json', fit(brain, cache, rows, indices))
    opt = torch.optim.AdamW([
        {'params': list(brain.speech_readout_conditioner.parameters()) + list(brain.speech_body_conditioner.parameters()), 'lr': .003},
        {'params': brain.speech_readout.parameters(), 'lr': .0003},
        {'params': brain.speech_utterance_conditioner.parameters(), 'lr': .0001}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00005)
    rng = random.Random(20261011)
    candidates = []
    for step in range(1, args.steps + 1):
        selected = []
        for _ in range(8):
            pair = (rng.choice(pair_groups[rng.choice(list(pair_groups))]) if args.factorial_body_pairs
                    else rng.randrange(len(pairs) // 2) * 2)
            selected.extend([pair, pair + 1])
        selected += [rng.choice(groups[rng.choice(list(groups))]) for _ in range(8 if recovery else 16)]
        if recovery:
            selected += [rng.choice(recovery_groups[rng.choice(list(recovery_groups))]) for _ in range(8)]
        selected += balanced_indices(rng, extra_groups, args.extra_response_count)
        batch_size = len(selected)
        positions = torch.cat([indices[i] for i in selected])
        lengths = torch.tensor([len(indices[i]) for i in selected])
        which = torch.repeat_interleave(torch.arange(batch_size), lengths)
        opt.zero_grad()
        logits = brain.speech_logits(cache['hidden'][positions], cache['sensory'][positions],
                                     cache['utterances'][positions])
        token_loss = F.cross_entropy(logits, cache['labels'][positions], reduction='none')
        value = (torch.zeros(batch_size).scatter_add_(0, which, token_loss) / lengths).mean()
        if args.focus_contrast_token:
            locations = torch.tensor([decisions[i] for i in selected[:16]])
            decision_logits = brain.speech_logits(cache['hidden'][locations],
                cache['sensory'][locations], cache['utterances'][locations])
            value = value + .5 * F.cross_entropy(decision_logits, cache['labels'][locations])
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in brain.parameters() if p.requires_grad], 1.)
        opt.step()
        scheduler.step()
        if step % 500 == 0:
            print('Step', step, 'loss', value.item(), flush=True)
        if step in checks:
            path = out / f'step-{step}.pt'
            brain.save_bridge_checkpoint(path, extra_meta={'parent_sha256': args.parent_sha256,
                'paired_body_steps': step, 'focus_contrast_token': args.focus_contrast_token,
                'factorial_body_pairs': args.factorial_body_pairs,
                'recovery_world_count': args.recovery_world_count,
                'care_body_features': bool(brain.speech_readout.use_care_body_features),
                'care_body_categories': bool(brain.speech_readout.use_care_body_categories),
                'extra_dialogue_data': str(args.extra_dialogue_data) if args.extra_dialogue_data else None,
                'extra_response_count': args.extra_response_count,
                'extra_rows': len(extra_rows)})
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

"""Broader conversation dataset preparation with reviewed phrases and body contrasts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List

import torch

from mochi.checkpoints import sha256_file
from mochi.core.physiology import BodyState
import mochi.experiments.terrarium_dialogue as td
from mochi.experiments.terrarium_dialogue import (
    PHRASES as OLD_PHRASES,
    body_replies,
    capture_turn,
    make_episodes,
)
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def normalize_phrase(s: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', s.lower()).split())


def validate_phrase_plan(plan_data: Dict[str, Any], old_phrases: Dict[str, Any] = OLD_PHRASES) -> None:
    seeds = plan_data['seeds']
    split_names = list(seeds.keys())
    for i, a in enumerate(split_names):
        for b in split_names[i + 1:]:
            if not set(seeds[a]).isdisjoint(set(seeds[b])):
                raise ValueError(f"Seed ranges for {a} and {b} are not disjoint")

    new_phrases = plan_data['phrases']
    norm_by_split: Dict[str, set[str]] = {}
    for split, kinds in new_phrases.items():
        norm_by_split[split] = {
            normalize_phrase(p) for p_list in kinds.values() for p in p_list
        }
    split_keys = list(new_phrases.keys())
    for i, a in enumerate(split_keys):
        for b in split_keys[i + 1:]:
            overlap = norm_by_split[a] & norm_by_split[b]
            if overlap:
                raise ValueError(f"Normalized phrase overlap between {a} and {b}: {overlap}")

    old_reserved = {
        normalize_phrase(p) for p_list in old_phrases['reserved'].values() for p in p_list
    }
    leaked_train = norm_by_split['train'] & old_reserved
    if leaked_train:
        raise ValueError(f"Old reserved phrases leaked into new training: {leaked_train}")

    old_all = {
        normalize_phrase(p)
        for s in old_phrases.values()
        for p_list in s.values()
        for p in p_list
    }
    for heldout in ('development', 'reserved'):
        if heldout in norm_by_split:
            heldout_overlap = norm_by_split[heldout] & old_all
            if heldout_overlap:
                raise ValueError(f"New heldout {heldout} phrases present in old PHRASES: {heldout_overlap}")


@contextmanager
def scoped_phrases(new_phrases: Dict[str, Any]):
    original = deepcopy(td.PHRASES)
    try:
        td.PHRASES.clear()
        td.PHRASES.update(deepcopy(new_phrases))
        yield
    finally:
        td.PHRASES.clear()
        td.PHRASES.update(original)


def make_body_contrast_episodes(session: TerrariumSession, seeds: List[int], phrases: Dict[str, Any]) -> List[Dict[str, Any]]:
    episodes = []
    phrase = lambda key, rng: rng.choice(phrases['train'][key])
    for seed in seeds:
        rng = random.Random(seed)
        session.reset_world(seed)
        h = session.habitat
        h.body_state = BodyState(
            energy=rng.choice([.45, .65, .85]),
            hunger=rng.choice([.15, .34, .36, .65]),
            fatigue=rng.choice([.15, .84, .86, .9]),
            curiosity=rng.choice([.25, .5, .75]),
        )
        replies = body_replies(h.body_state)
        reason = (
            'Because I am sleepy.' if h.body_state.fatigue >= .85
            else 'Because I am hungry.' if h.body_state.hunger >= .35
            else 'Because I am curious.'
        )
        t_greeting = capture_turn(session, phrase('greeting', rng), 'Hi!', 'greeting')
        t_state = capture_turn(session, phrase('state', rng), replies['state'], 'state')
        t_need = capture_turn(session, phrase('need', rng), replies['need'], 'need')
        t_why = capture_turn(session, phrase('why', rng), reason, 'why')
        t_thanks = capture_turn(session, phrase('thanks', rng), 'You are welcome.', 'thanks')

        assert t_state['observation'] == t_need['observation'] == t_why['observation']
        assert t_state['memories'] == t_need['memories'] == t_why['memories']

        turns = [t_greeting, t_state, t_need, t_why, t_thanks]
        assert len(turns) == 5
        episodes.append({
            'seed': seed,
            'family': 'body_semantic_contrast',
            'cue_variant': 0,
            'turns': turns,
            'physical_intervention': None,
        })
    return episodes


def prepare_dataset(
    checkpoint: Path,
    output: Path,
    phrase_plan_path: Path,
) -> Dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    plan_data = json.loads(phrase_plan_path.read_text())
    validate_phrase_plan(plan_data, OLD_PHRASES)

    checkpoint_sha = sha256_file(checkpoint)
    if 'checkpoint_sha256' in plan_data:
        assert checkpoint_sha == plan_data['checkpoint_sha256'], (
            f"Checkpoint SHA256 {checkpoint_sha} does not match phrase plan {plan_data['checkpoint_sha256']}"
        )

    seeds = plan_data['seeds']
    new_phrases = plan_data['phrases']
    train_seeds = seeds['train']
    dev_seeds = seeds['development']
    reserved_seeds = seeds['reserved']

    assert len(train_seeds) == 128
    assert len(dev_seeds) == 48
    assert len(reserved_seeds) == 64
    body_contrast_seeds = train_seeds[:32]

    planned_native_train = len(train_seeds)
    experience_train_seeds = [s for s in train_seeds if s % 3 == 1]
    planned_cue_cf = len(experience_train_seeds) * 3
    planned_body_contrasts = len(body_contrast_seeds)
    planned_total_train = planned_native_train + planned_cue_cf + planned_body_contrasts
    planned_dev = len(dev_seeds)
    planned_reserved = len(reserved_seeds)

    criteria = plan_data.get('criteria', {
        'turn_rate': 0.9,
        'episode_rate': 0.8,
        'greeting_rate': 0.95,
        'every_other_kind': 0.8,
    })
    reserved_policy = plan_data.get(
        'reserved_policy',
        'Declare before training; 64 five-turn exchanges; one frozen-candidate final evaluation only; no adaptive reuse'
    )
    scope = plan_data.get(
        'scope',
        'authored supervision; real session outcomes; no hidden-affordance teacher labels'
    )

    plan = {
        'checkpoint_sha256': checkpoint_sha,
        'phrase_plan_sha256': sha256_file(phrase_plan_path),
        'source_sha256': sha256_file(Path(__file__)),
        'seeds': seeds,
        'phrases': new_phrases,
        'criteria': criteria,
        'reserved_policy': reserved_policy,
        'scope': scope,
        'counts': {
            'native_train': planned_native_train,
            'cue_counterfactuals': planned_cue_cf,
            'body_contrasts': planned_body_contrasts,
            'total_train': planned_total_train,
            'development': planned_dev,
            'reserved': planned_reserved,
        },
        'provenance': {
            'body_contrast_seeds': body_contrast_seeds,
            'cue_variants': [1, 2, 3],
        },
    }
    write_json(output / 'plan.json', plan)

    torch.set_num_threads(2)
    torch.manual_seed(20261011)
    random.seed(20261011)

    session = TerrariumSession(
        checkpoint_path=checkpoint,
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
    )

    with scoped_phrases(new_phrases):
        native_train = make_episodes(session, train_seeds, 'train', cue_variant=0)
        cf_episodes = []
        for variant in range(1, 4):
            cf_episodes += make_episodes(session, train_seeds, 'train', cue_variant=variant)
        contrast_episodes = make_body_contrast_episodes(session, body_contrast_seeds, new_phrases)

        train_episodes = native_train + cf_episodes + contrast_episodes
        dev_episodes = make_episodes(session, dev_seeds, 'development')
        reserved_episodes = make_episodes(session, reserved_seeds, 'reserved')

    assert len(native_train) == planned_native_train
    assert len(cf_episodes) == planned_cue_cf
    assert len(contrast_episodes) == planned_body_contrasts
    assert len(train_episodes) == planned_total_train
    assert len(dev_episodes) == planned_dev
    assert len(reserved_episodes) == planned_reserved

    write_json(output / 'train.json', train_episodes)
    write_json(output / 'development.json', dev_episodes)
    write_json(output / 'reserved.json', reserved_episodes)

    plan['data_sha256'] = {
        'train': sha256_file(output / 'train.json'),
        'development': sha256_file(output / 'development.json'),
        'reserved': sha256_file(output / 'reserved.json'),
    }
    write_json(output / 'plan.json', plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='prepare', choices=['prepare'])
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phrase-plan', type=Path, default=Path('research/tasks/dialogue-phrase-plan-20261011.json'))
    args = parser.parse_args()
    prepare_dataset(args.checkpoint, args.output, args.phrase_plan)


if __name__ == '__main__':
    main()

"""Targeted intent contrasts from genuine stored observations and approved labels."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

from mochi.checkpoints import sha256_file
from mochi.experiments.dialogue_contrast_helpers import intent_contrasts
from mochi.experiments.terrarium_dialogue import body_replies, PHRASES
from mochi.experiments.terrarium_dialogue_broader import (
    normalize_phrase, prepare_dataset, validate_phrase_plan,
)
from mochi.experiments.terrarium_repair import write_json
from mochi.perception.observation import Observation


def phrase_set(phrases):
    return {normalize_phrase(p) for words in phrases.values() for p in words}


def validate_plan(plan, prior_plan):
    validate_phrase_plan(plan)
    new = plan['phrases']
    for split in ('development', 'reserved'):
        if phrase_set(new['train']) & phrase_set(prior_plan['phrases'][split]):
            raise ValueError('Earlier held-out wording leaked into training')
    prior_words = set.union(*(phrase_set(p) for p in prior_plan['phrases'].values()),
                           *(phrase_set(p) for p in PHRASES.values()))
    if phrase_set(new['development']) & prior_words:
        raise ValueError('New development wording is not fresh')
    if plan['seeds']['train'] != list(range(30000, 30128)):
        raise ValueError('Unexpected training seeds')
    if plan['seeds']['development'] != list(range(31000, 31048)):
        raise ValueError('Unexpected development seeds')
    if plan['seeds']['reserved'] != prior_plan['seeds']['reserved']:
        raise ValueError('Existing reserved worlds must be preserved')
    if new['reserved'] != prior_plan['phrases']['reserved']:
        raise ValueError('Existing reserved wording must be preserved')


def action_contrasts(episode, phrases, variants):
    """Change only the question/target at a common observed post-action snapshot."""
    tried, happened = episode['turns'][3:5]
    assert tried['kind'] == 'tried' and happened['kind'] == 'happened'
    assert tried['observation'] == happened['observation']
    assert tried['memories'] == happened['memories']
    output = []
    for variant in range(variants):
        for intent, source in [('tried', tried), ('happened', happened)]:
            ep = deepcopy(episode)
            turn = deepcopy(source)
            turn['question'] = phrases[intent][(episode['seed'] + variant) % len(phrases[intent])]
            thanks = deepcopy(source)
            thanks.update(question=phrases['thanks'][variant % len(phrases['thanks'])],
                          target='You are welcome.', kind='thanks')
            ep.update(family='action_outcome_contrast',
                      pair_id=f"{episode['seed']}:{episode['cue_variant']}:{variant}",
                      intent=intent, variant=variant,
                      turns=deepcopy(episode['turns'][:3]) + [turn, thanks])
            output.append(ep)
    return output


def prepare(checkpoint, output, plan_path, prior_plan_path):
    plan = json.loads(plan_path.read_text())
    prior_plan = json.loads(prior_plan_path.read_text())
    validate_plan(plan, prior_plan)
    inherited_path = Path(plan['inherited_training_data'])
    if sha256_file(inherited_path) != plan['inherited_training_sha256']:
        raise ValueError('Inherited training hash mismatch')
    if sha256_file(checkpoint) != plan['checkpoint_sha256']:
        raise ValueError('Parent checkpoint hash mismatch')
    output.mkdir(parents=True, exist_ok=False)
    base_dir = output / 'base-data'
    base_plan = prepare_dataset(checkpoint, base_dir, plan_path)
    # Preserve the existing reserved fixture byte-for-byte, without model evaluation.
    if sha256_file(base_dir / 'reserved.json') != plan['existing_reserved_bytes_sha256']:
        raise ValueError('Reserved fixture changed; stop before training')
    native = json.loads((base_dir / 'train.json').read_text())
    inherited = json.loads(inherited_path.read_text())
    if any(ep['seed'] not in prior_plan['seeds']['train'] for ep in inherited):
        raise ValueError('Inherited data contains non-training worlds')
    by_seed = {ep['seed']: ep for ep in native if ep['family'] == 'body_semantic_contrast'}
    body = []
    cold_reason = []
    words = plan['phrases']['train']
    for seed in plan['contrast_body_seeds']:
        source = by_seed[seed]['turns'][0]
        observed_body = Observation.from_dict(source['observation']).body_state
        answers = body_replies(observed_body)
        reason = ('Because I am sleepy.' if observed_body.fatigue >= .85
                  else 'Because I am hungry.' if observed_body.hunger >= .35
                  else 'Because I am curious.')
        reasons = dict(state=reason, need=reason,
                       hungry='Because I am hungry.' if observed_body.hunger >= .35 else 'I am not hungry.',
                       sleepy='Because I am sleepy.' if observed_body.fatigue >= .85 else 'I am not sleepy.')
        body += intent_contrasts(seed, source, words, answers, reasons, plan['contrast_variants'])
        for variant in range(plan['contrast_variants']):
            qwhy = words['why'][(seed + variant) % len(words['why'])]
            specs = [(qwhy, 'Why what?', 'why'),
                     (words['greeting'][variant], 'Hi!', 'greeting'),
                     (words['state'][(seed + variant) % len(words['state'])], answers['state'], 'state'),
                     (qwhy, reason, 'why'),
                     (words['thanks'][variant], 'You are welcome.', 'thanks')]
            turns = []
            for question, target, kind in specs:
                turn = deepcopy(source)
                turn.update(question=question, target=target, kind=kind)
                turns.append(turn)
            cold_reason.append(dict(seed=seed, family='cold_reason_contrast',
                                    variant=variant, cue_variant=0,
                                    physical_intervention=None, turns=turns))
    actions = [contrast for ep in native if ep['family'] == 'experience'
               for contrast in action_contrasts(ep, words, plan['contrast_variants'])]
    train = native + body + cold_reason + actions + inherited
    counts = plan['counts']
    assert len(body) == counts['new_body_intent_contrasts']
    assert len(actions) == counts['new_action_outcome_contrasts']
    assert len(cold_reason) == counts['cold_reason_contrasts']
    assert len(inherited) == counts['inherited_train']
    assert len(train) == counts['total_train']
    assert sum(len(ep['turns']) for ep in train) == counts['total_train_rows']
    write_json(output / 'train.json', train)
    for name in ('development', 'reserved'):
        shutil.copyfile(base_dir / f'{name}.json', output / f'{name}.json')
    plan.update(phrase_plan_sha256=sha256_file(plan_path),
                prior_plan_sha256=sha256_file(prior_plan_path), base_plan=base_plan,
                data_sha256={k: sha256_file(output / f'{k}.json') for k in ['train', 'development', 'reserved']},
                source_sha256={p: sha256_file(Path(p)) for p in [__file__, 'mochi/experiments/dialogue_contrast_helpers.py']})
    write_json(output / 'plan.json', plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--prior-plan', type=Path, default=Path('research/tasks/dialogue-phrase-plan-20261011.json'))
    args = parser.parse_args()
    prepare(args.checkpoint, args.output, args.plan, args.prior_plan)


if __name__ == '__main__':
    main()

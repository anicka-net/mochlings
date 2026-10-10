"""Validate an explicit local checkpoint on declared play and speech seeds."""
from collections import Counter
import argparse
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_repair import (
    FINAL_SEEDS, evaluate_play, evaluate_interactions, rates, interaction_failures, write_json,
)
from mochi.experiments.terrarium_speech_query import make_samples, evaluate
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

def evaluate_continuous(session, seeds, ticks=120):
    continuous = []
    for seed in seeds:
        session.reset_world(seed)
        h=session.habitat
        pending=None; offered=0; meals=0; feed_started=0; touching_until=0
        trace=[]
        for tick in range(ticks):
            if pending and pending not in h.entities:
                meals+=1; pending=None; h.point_at(None)
                h.move_entity('blue_star',h.creature_pos.x+.2,h.creature_pos.y)
            if not pending and (h.body_state.hunger>=.40 or h.body_state.energy<=.25):
                pending=h.spawn_entity(kind='food',shape='circle',color='red',x=h.creature_pos.x+.6,y=h.creature_pos.y)
                h.point_at(pending); offered+=1; feed_started=tick
                session.handle_say('hello')
            if h.body_state.fatigue>=.65 and not pending and touching_until<=tick:
                touching_until=tick+10
                h.move_hand(h.creature_pos.x,h.creature_pos.y); h.touch_mochling(True)
            if touching_until and tick>=touching_until:
                h.touch_mochling(False); touching_until=0
            state=session.step(force_step=True)
            trace.append({'tick':state.tick,'action':state.mochling.action,'status':state.mochling.action_status,
                          'body':state.mochling.body,'utterance':state.mochling.last_utterance,
                          'awaiting_food_ticks':tick-feed_started if pending else None})
        if pending and pending not in h.entities:
            meals += 1
            pending = None
        row={'seed':seed,'offered':offered,'meals':meals,'pending':pending,
             'minimum_energy':min(r['body']['energy'] for r in trace),
             'maximum_hunger':max(r['body']['hunger'] for r in trace),
             'actions':dict(Counter(r['action']['verb'] for r in trace)),'trace':trace}
        continuous.append(row)
        print('Continuous:',{k:v for k,v in row.items() if k!='trace'},flush=True)
    return continuous


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', action='store_true', help='Reuse diagnostic seeds instead of consuming reserved seeds')
    parser.add_argument('--care-only', action='store_true', help='Validate care while a separate dialogue gate replaces the old three-word speech objective')
    parser.add_argument('--continuous-ticks', type=int, default=120)
    parser.add_argument('--fresh-seed-offset', type=int, default=0, help='Declare a new validation set after adapting to a previous one')
    args = parser.parse_args()
    checkpoint, output = args.checkpoint, args.output
    if args.fresh_seed_offset < 0 or (args.development and args.fresh_seed_offset):
        parser.error('--fresh-seed-offset must be nonnegative and applies only to validation')
    core_seeds = list(range(9101, 9107)) if args.development else [seed + args.fresh_seed_offset for seed in FINAL_SEEDS]
    speech_seeds = list(range(9401, 9407)) if args.development else [seed + args.fresh_seed_offset for seed in range(9701, 9707)]
    if args.care_only:
        speech_seeds = []
    care_seeds = list(range(9501, 9505)) if args.development else [seed + args.fresh_seed_offset for seed in range(9801, 9805)]
    output.mkdir(exist_ok=False)
    write_json(output/'plan.json', {
        'candidate': str(checkpoint), 'sha256': sha256_file(checkpoint),
        'core_and_interaction_seeds': core_seeds, 'speech_seeds': speech_seeds,
        'continuous_seeds': care_seeds, 'evaluation_role': 'development' if args.development else 'reserved validation',
        'continuous_ticks': args.continuous_ticks,
        'care_only': args.care_only,
        'care': 'Offer food at hunger >= .40 or energy <= .25; offer a toy after feeding; touch at fatigue >= .65.',
        'criteria': 'Pointed feed >=90%, unpointed >=75%, compound feed >=90%, toy >=80%, touch WAIT >=90%. Continuous care: >=2 meals, maximum hunger <.85, minimum energy >.15, no food offered for more than 20 ticks unconsumed.' + (' Separate conversation gate required.' if args.care_only else ' Each speech class >=90%.'),
    })
    session = TerrariumSession(checkpoint_path=checkpoint, habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    core = evaluate_play(session, seeds=core_seeds)
    write_json(output/'core.json', core)
    print('Fresh core:', rates(core), flush=True)
    interactions = evaluate_interactions(session, seeds=core_seeds)
    write_json(output/'interactions.json', interactions)
    metrics, failures = interaction_failures(interactions)
    print('Fresh interactions:', metrics, failures, flush=True)
    speech = [] if args.care_only else evaluate(session.brain, make_samples(session, speech_seeds))
    write_json(output/'speech.json', speech)
    speech_rates = {} if args.care_only else {state:sum(r['correct'] for r in speech if r['target']==state)/sum(r['target']==state for r in speech)
                    for state in ('Hungry.', 'Sleepy.', 'Play.')}
    print('Fresh speech:', speech_rates, flush=True)
    continuous = evaluate_continuous(session, care_seeds, ticks=args.continuous_ticks)
    write_json(output/'continuous.json',continuous)
    failures = list(failures)
    for pointing, threshold in (('True', .90), ('False', .75)):
        if rates(core)[pointing] < threshold:
            failures.append('core feeding ' + pointing)
    for state, rate in speech_rates.items():
        if rate < .90:
            failures.append('speech ' + state)
    for row in continuous:
        if (row['meals'] < 2 or row['maximum_hunger'] >= .85 or row['minimum_energy'] <= .15
                or any((t['awaiting_food_ticks'] or 0) > 20 for t in row['trace'])):
            failures.append('continuous care seed ' + str(row['seed']))
    print('Play validation failures:', failures, flush=True)
    write_json(output/'results.json',{
        'checkpoint_sha256':sha256_file(checkpoint), 'failures': failures, 'core_rates':rates(core),
        'care_only': args.care_only,
        'interaction_metrics':metrics, 'speech_rates':speech_rates,
        'continuous':[{k:v for k,v in r.items() if k!='trace'} for r in continuous],
    })


if __name__ == "__main__":
    main()

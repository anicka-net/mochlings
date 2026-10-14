"""Descriptive audit of inherited gold-history eligibility; no model calls."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_self_history import targets


def main():
    paths=['runs/self-history-contrast-20261012/native-train.json','runs/self-history-contrast-20261012/parent-training-transcripts.json',
        'runs/readout-retention-20261014/rehearsal-rows.json','runs/readout-retention-20261014/contrast-rows.json',
        'mochi/experiments/terrarium_word_coverage.py','mochi/experiments/terrarium_self_history.py']
    episodes=json.loads(Path(paths[0]).read_text());archive=json.loads(Path(paths[1]).read_text())
    records=[]
    for ep,ar in zip(episodes,archive,strict=True):
        assert ep['seed']==ar['seed']
        for index in range(1,6):
            previous=ep['turns'][index-1];turn=ep['turns'][min(index,4)]
            if previous['kind'] not in ['state','hungry','sleepy','need']:continue
            assert previous['observation']['body_state']==turn['observation']['body_state'], 'Past/current explanation body differs'
            kept=equivalent(ar['turns'][index-1]['generated'],previous['target'])
            gold_target=targets(turn,previous,True)['why']
            assert ('why' in targets(turn,previous,kept))==kept
            records.append({'seed':ep['seed'],'prefix_index':index,'previous_kind':previous['kind'],'previous_question':previous['question'],
                'gold_prior_reply':previous['target'],'old_parent_reply':ar['turns'][index-1]['generated'],'included':kept,
                'why_target':gold_target,'body':turn['observation']['body_state']})
    groups=defaultdict(list)
    for r in records:groups[(r['previous_kind'],r['why_target'])].append(r)
    assert all(any(r['included'] for r in group) for group in groups.values())
    raw=[]
    for p in paths[2:4]:raw+=json.loads(Path(p).read_text())
    kinds=defaultdict(set)
    for r in raw:kinds[r['question']].add(r['kind'])
    assert all(len(k)==1 for k in kinds.values())
    count=Counter(('EMPTY' if not r['previous_question'] else next(iter(kinds[r['previous_question']])),r['target']) for r in raw if r['kind']=='why')
    result={'inputs_sha256':{p:sha256_file(Path(p)) for p in paths},'eligible_prefixes':len(records),
        'included':sum(r['included'] for r in records),'omitted':sum(not r['included'] for r in records),
        'groups':[{'previous_kind':k,'target':t,'included':sum(r['included'] for r in group),'omitted':sum(not r['included'] for r in group)} for (k,t),group in sorted(groups.items())],
        'actual_training_why_counts':[{'previous_kind':k,'target':t,'rows':n} for (k,t),n in sorted(count.items())],
        'records':records,'all_prior_current_body_states_equal':True,
        'scope':'Training sources only, descriptive audit after observing counts, no prospective outcome claim. Old gate was reasonable for matched gold/own histories; gold-only descendants inherited its restriction. No contradictory-target or capacity conclusion.'}
    Path(__file__).with_name('audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:result[k] for k in ['eligible_prefixes','included','omitted']})


if __name__=='__main__':main()

"""Retrospective source-row coverage profile; no model calls or causal attribution."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def main():
    plan_path=Path('research/tasks/familiar-exchanges-20261019.json')
    p=json.loads(plan_path.read_text())
    paths=p['training_rows']+[p['fresh_fixture']]
    hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in paths}
    assert all(hashes[name]==p['input_sha256'][name] for name in paths)
    rows=[r for name in p['training_rows'] for r in json.loads(Path(name).read_text())]
    def body(r):
        b=r['observation']['body_state'];return b['hunger']>=.35,b['fatigue']>=.85
    kinds=defaultdict(set)
    for row in rows:kinds[row['question']].add(row['kind'])
    why=[r for r in rows if r['kind']=='why']
    exact=Counter((r['question'],r['previous_question'],r['target'],*body(r)) for r in why)
    coarse=Counter((tuple(sorted(kinds.get(r['previous_question'],{'empty' if not r['previous_question'] else 'unmapped'}))),r['target'],*body(r)) for r in why)
    fixture=json.loads(Path(p['fresh_fixture']).read_text());cases=[]
    for condition in ['original','familiar1','familiar2']:
        for ep in fixture:
            for j,t in enumerate(ep['turns']):
                if t['kind']!='why':continue
                prev=ep['turns'][j-1]
                q=t['question'] if condition=='original' else p['selected']['why'][int(condition[-1])-1][0]
                previous=prev['question'] if condition=='original' else p['selected'][prev['kind']][int(condition[-1])-1][0]
                cases.append({'condition':condition,'seed':ep['seed'],'turn':j,'question':q,'previous_question':previous,
                    'previous_kind':prev['kind'],'target':t['target'],'hungry_sleepy':body(t),
                    'exact_question_pair_target_body_flag_raw_occurrences':exact[q,previous,t['target'],*body(t)],
                    'previous_kind_target_body_flag_raw_occurrences':coarse[(prev['kind'],),t['target'],*body(t)]})
    out={'status':'retrospective descriptive source coverage, after model outputs; not a new controlled model experiment',
         'rows':len(rows),'why_rows':len(why),'why_target_counts':dict(Counter(r['target'] for r in why)),
         'previous_kind_counts':dict(Counter('/'.join(sorted(kinds.get(r['previous_question'],{'empty' if not r['previous_question'] else 'unmapped'}))) for r in why)),
         'counts_are_raw_occurrences_not_exposure_weighted_or_independent':True,
         'only_hunger_fatigue_thresholds_matched_not_full_physical_context_or_history':True,
         'source_sha256':hashes,'cases':cases}
    Path(__file__).with_name('source-support.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:out[k] for k in ['rows','why_rows','why_target_counts','previous_kind_counts']})


if __name__=='__main__':main()

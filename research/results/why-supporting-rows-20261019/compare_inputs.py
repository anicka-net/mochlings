"""Retrospective comparison of all source-support pairs; no model generation."""
from pathlib import Path
from collections import defaultdict
import json


def main():
    p=json.loads(Path('research/tasks/why-supporting-rows-20261019.json').read_text())
    original=json.loads(Path(p['exchange_plan']).read_text())
    profile=json.loads(Path(p['support_profile']).read_text())
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    replay={(r['arm'],r['source'],r['index']):r for r in map(json.loads,Path('runs/why-supporting-rows-20261019/attempts.jsonl').read_text().splitlines()) if r['phase']=='initial'}
    fresh={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in map(json.loads,Path('runs/familiar-exchanges-20261019/attempts.jsonl').read_text().splitlines()) if r['phase']=='fresh'}
    counts=defaultdict(int);remaining=[];sensory_matches=[]
    for case in profile['cases']:
        for arm in original['heads']:
            matches=[]
            for name,j in p['selection']:
                source=sources[name][j];b=source['observation']['body_state']
                if (source['question'],source['previous_question'],source['target'],b['hunger']>=.35,b['fatigue']>=.85)!=(case['question'],case['previous_question'],case['target'],*case['hungry_sleepy']):continue
                a=replay[arm,name,j];z=fresh[arm,case['condition'],case['seed'],case['turn']]
                counts['source_case_pairs']+=1
                for field in ['words','sensory','hidden']:
                    counts[field+'_hash_matches']+=a['capture']['first_inputs'][field]==z['capture']['first_inputs'][field]
                counts['source_correct']+=a['correct']
                if a['capture']['first_inputs']['sensory']==z['capture']['first_inputs']['sensory']:
                    sensory_matches.append({'arm':arm,'source':name,'index':j,'condition':case['condition'],
                        'seed':case['seed'],'turn':case['turn'],'source_token_ids':a['input_token_ids'],
                        'new_token_ids':z['input_token_ids'],'source_reply':a['generated'],'new_reply':z['generated']})

                matches.append({'source':name,'index':j,'source_correct':a['correct'],
                                'words_equal':a['capture']['first_inputs']['words']==z['capture']['first_inputs']['words'],
                                'sensory_equal':a['capture']['first_inputs']['sensory']==z['capture']['first_inputs']['sensory'],
                                'hidden_equal':a['capture']['first_inputs']['hidden']==z['capture']['first_inputs']['hidden']})
            if matches:counts['supported_cases_across_heads']+=1
            if (case['condition'],case['seed'],case['turn']) in [('familiar1',94020,1),('familiar2',94023,2)]:
                remaining.append({'arm':arm,'condition':case['condition'],'seed':case['seed'],'turn':case['turn'],'matches':matches})
    result={'status':'retrospective comparison of all predefined matching pairs, no new model calls or causal localization',
            'counts':dict(counts),'sensory_matches':sensory_matches,'remaining_local_errors':remaining}
    Path(__file__).with_name('input-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(dict(counts))


if __name__=='__main__':main()

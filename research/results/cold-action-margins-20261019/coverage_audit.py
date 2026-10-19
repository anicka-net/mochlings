"""Post-hoc training-coverage census; no model calls or evaluation wording reuse."""
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCES = {
    'rehearsal':'runs/language-coverage-20261016/rehearsal-rows.json',
    'contrast':'runs/language-coverage-20261016/contrast-rows.json',
    'prior_body':'runs/language-coverage-20261016/novel/added-rows.json',
    'new_why':'runs/why-coverage-20261017/novel/added-rows.json',
}
output = {'status':'Post-hoc census after the frozen margin experiment; no generations/fits.',
          'cold_definition':'Both history_tokens and previous_question empty, matching the replay inputs.',
          'sources':{}}
for name,path in SOURCES.items():
    rows=json.loads(Path(path).read_text())
    kinds={}
    for kind in sorted({r['kind'] for r in rows}):
        selected=[r for r in rows if r['kind']==kind]
        cold=[r for r in selected if not r['history_tokens'] and not r['previous_question']]
        kinds[kind]={'total':len(selected),'cold':len(cold),'cold_target_counts':dict(Counter(r['target'] for r in cold))}
    output['sources'][name]={'path':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'rows':len(rows),'kinds':kinds}
assert sum(v['rows'] for v in output['sources'].values())==17499
output['action_outcome_totals']={kind:{field:sum(v['kinds'].get(kind,{}).get(field,0) for v in output['sources'].values())
                                            for field in ['total','cold']} for kind in ['tried','happened']}
assert output['action_outcome_totals']=={'tried':{'total':888,'cold':0},'happened':{'total':888,'cold':0}}
output['hypothesis']='History-distribution coverage gap: matched cold non-Why action/outcome supervision is a training hypothesis, not an established repair.'
Path(__file__).with_name('coverage.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output['action_outcome_totals']))

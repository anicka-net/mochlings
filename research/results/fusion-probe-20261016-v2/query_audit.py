"""Retrospective query groups and lexical inventory; no model calls or gates."""
from pathlib import Path
import json

ROOT=Path('runs/fusion-probe-20261016-v2')
OUT=Path(__file__).parent
rows=[r for r in json.loads((ROOT/'contexts.json').read_text()) if r['kind']=='why']
pred=json.loads((ROOT/'predictions.json').read_text())
archive={e['seed']:e for e in json.loads(Path('runs/body-gated-logits-20261016-v2/learned/fresh-transcripts.json').read_text())}
groups={}
for i,row in enumerate(rows):
    group=groups.setdefault(row['previous_question'],dict.fromkeys(['total','why_correct','previous_reply_correct','probe_previous_words','probe_previous_projection','probe_joint_tanh'],0))
    group['total']+=1;turns=archive[row['seed']]['turns']
    group['why_correct']+=int(turns[row['turn_index']]['correct'])
    group['previous_reply_correct']+=int(turns[row['turn_index']-1]['correct'])
    for key in ['previous_words','previous_projection','joint_tanh']:group['probe_'+key]+=int(pred[key]['true'][i]==row['label'])
(OUT/'query-groups.json').write_text(json.dumps({'groups':groups,'scope':'Retrospective descriptive grouping on consumed32Whycontexts; classifier errors and actual replies can dissociate, no causal attribution.'},indent=2)+'\n')
training=[]
for name in ['rehearsal','contrast']:training+=json.loads((Path('runs/why-coverage-20261014/omitted')/f'{name}-rows.json').read_text())
questions={r['question']:r['kind'] for r in training}
found={q:k for q,k in sorted(questions.items()) if 'fatigu' in q.lower()}
(OUT/'fatigue-training-coverage.json').write_text(json.dumps({'unique_training_queries':len(questions),'questions_with_fatigu_stem':found,'scope':'Retrospective descriptive substring inventory of existingtrainingqueries; not runtime classification, a semantic vocabulary inventory or an automatic curriculum gate.'},indent=2)+'\n')
print('groups',len(groups),'training_queries',len(questions),'fatigu_stem_queries',len(found))

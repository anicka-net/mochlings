"""Independently recount every symbolic recipe and its matched old-data control."""
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from policy_v2 import target

OUT=Path(__file__).parent
PLAN=Path('research/tasks/body-context-curriculum-proposal-20261020.json')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=json.loads(PLAN.read_text());v=json.loads((OUT/'design-validation.json').read_text())
    tok=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True)
    path=Path('runs/body-context-curriculum-audit-20261020/design-recipes.jsonl')
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    sources={n:json.loads(Path(n).read_text()) for n in p['source_rows']}
    body_fields=['hunger','fatigue','energy','curiosity']
    bodies=list(product(*(p['body_grid'][k] for k in body_fields)))
    wanted=set()
    for seed,body,kind,history,alignment in product(p['world_seeds'],bodies,p['previous_questions'],p['history_modes'],p['antecedents']):
        for q,w in product(p['previous_questions'][kind],p['why_questions']):wanted.add((seed,body,kind,history,alignment,q,w))
    for seed,body,w in product(p['world_seeds'],bodies,p['why_questions']):wanted.add((seed,body,None,'cold','missing','',w))
    keys=[(r['seed'],tuple(r['body'][k] for k in body_fields),r['previous_kind'],r['history_mode'],r['alignment'],r['previous_question'],r['question']) for r in rows]
    assert len(keys)==len(set(keys))==len(wanted)==p['expected_total']==12544
    assert set(keys)==wanted
    def check(r):
        segments=[]
        if r['history_mode']=='long':
            for q,a in [('Hi!','Hi!'),('Thanks!','You are welcome.'),('Hello!','Hi!')]:segments.extend([f'Caretaker: {q}\nMochi:',f' {a}\n'])
        if r['previous_kind']:
            segments.extend([f"Caretaker: {r['previous_question']}\nMochi:",f" {r['previous_reply']}\n"])
        current=f"Caretaker: {r['question']}\nMochi:"
        segments.append(current)
        ids=[]
        for segment in segments:ids=(ids+tok.encode(segment,add_special_tokens=False))[-p['context_max_tokens']:]
        assert ids==r['text_ids']
        assert r['history_tokens']==len(ids)-len(tok.encode(current,add_special_tokens=False))
        assert r['target']==target(r['body'],r['previous_kind'],r['previous_reply'],r['previous_kind'] is not None)
        control=r['repeat_control'];original=sources[control['source']][control['index']]
        assert original['kind']=='why' and original['target']==r['target']
        for name,threshold in [('hunger',.35),('fatigue',.85)]:
            assert (r['body'][name]>=threshold)==(original['observation']['body_state'][name]>=threshold)
        assert r['alignment']=='supported' or r['target']=='Why what?'
    for r in rows:check(r)
    assert Counter(r['alignment'] for r in rows)==v['alignment_counts']
    assert max(len(r['text_ids']) for r in rows)==v['max_context_tokens']==87
    assert len({(r['repeat_control']['source'],r['repeat_control']['index']) for r in rows})==v['control_unique_source_rows']==2235
    assert v['recipe_sha256']==sha(path) and v['proposal_sha256']==sha(PLAN)
    for field in ('target','history_tokens','text_ids'):
        r=json.loads(json.dumps(rows[0]))
        if field=='target':r[field]+=' tampered'
        elif field=='history_tokens':r[field]+=1
        else:r[field].append(999)
        try:check(r)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    receipt={'symbolic_recipes':len(rows),'exact_factorial_coverage':True,'complete_context_reconstruction':True,
             'matched_old_target_hf_strata':True,'actual_control_unique_rows':2235,'tamper_rejections':3,
             'proposal_sha256':sha(PLAN),'recipes_sha256':sha(path),'model_calls':0,'training_steps':0,
             'source_sha256':{str(f):sha(f) for f in [OUT/'policy_v2.py',OUT/'check_design.py',Path(__file__)]}}
    (OUT/'independent-design-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('PASS: all 12,544 symbolic recipes, exact factor coverage, actual matched controls, token contexts and three tamper rejections.')


if __name__=='__main__':main()

"""Check symbolic recipe feasibility; does not build neural/world training inputs."""
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from mochi.brain.causal import RollingInteractionContext
from mochi.experiments.terrarium_language_coverage import question_span
from policy_v2 import target

OUT=Path(__file__).parent
PLAN=Path('research/tasks/body-context-curriculum-proposal-20261020.json')


def main():
    p=json.loads(PLAN.read_text());tok=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True)
    assert hashlib.sha256(Path(p['parent']).read_bytes()).hexdigest()==p['parent_sha256']
    pools=defaultdict(list)
    for name in p['source_rows']:
        for i,row in enumerate(json.loads(Path(name).read_text())):
            if row['kind']=='why':
                b=row['observation']['body_state'];pools[row['target'],b['hunger']>=.35,b['fatigue']>=.85].append((name,i))
    pools={k:sorted(v) for k,v in pools.items()};draws=Counter();labels=Counter();control_labels=Counter()
    groups=Counter();seen={};maximum=0;warm=0;cold=0
    path=Path('runs/body-context-curriculum-audit-20261020/design-recipes.jsonl')
    assert not path.exists(),'Preserve previous design receipts'

    def append(body,seed,kind,question,why,mode,alignment,reply):
        nonlocal maximum,warm,cold
        ctx=RollingInteractionContext(p['context_max_tokens'])
        if mode=='long':
            for q,a in [('Hi!','Hi!'),('Thanks!','You are welcome.'),('Hello!','Hi!')]:
                ctx.append_text(f'Caretaker: {q}\nMochi:',tok);ctx.append_text(f' {a}\n',tok)
        if kind:
            ctx.append_text(f'Caretaker: {question}\nMochi:',tok);ctx.append_text(f' {reply}\n',tok)
        ctx.append_text(f'Caretaker: {why}\nMochi:',tok)
        answer=target(body,kind,reply,kind is not None)
        assert (answer!='Why what?')==(alignment=='supported')
        row={'seed':seed,'body':body,'previous_kind':kind,'previous_question':question,
             'question':why,'previous_reply':reply,'history_mode':mode,'alignment':alignment,
             'text_ids':ctx.token_ids,'target':answer}
        current=question_span(row,tok);assert current is not None
        row['history_tokens']=current[0];maximum=max(maximum,len(ctx.token_ids))
        if kind:
            assert question_span(row,tok,previous=True) is not None
            assert tok.decode(ctx.token_ids[:current[0]]).count('Caretaker:')==(4 if mode=='long' else 1)
            warm+=1
        else:
            assert row['history_tokens']==0;cold+=1
        group=answer,body['hunger']>=.35,body['fatigue']>=.85
        assert group in pools,group
        control=pools[group][draws[group]%len(pools[group])];draws[group]+=1
        row['repeat_control']={'source':control[0],'index':control[1]}
        key=json.dumps([seed,body,question,why,ctx.token_ids],sort_keys=True)
        assert key not in seen,'Duplicate symbolic recipe'
        seen[key]=answer;labels[group]+=1;control_labels[group]+=1
        groups[alignment]+=1
        with path.open('a') as f:f.write(json.dumps(row)+'\n')

    grid=p['body_grid'];bodies=[dict(zip(['hunger','fatigue','energy','curiosity'],v)) for v in product(*[grid[k] for k in ['hunger','fatigue','energy','curiosity']])]
    for seed,body,kind,mode,alignment in product(p['world_seeds'],bodies,p['previous_questions'],p['history_modes'],p['antecedents']):
        h,f=body['hunger']>=.35,body['fatigue']>=.85
        options=([('Yes.',h),('No.',not h)] if kind=='hungry' else [('Yes.',f),('No.',not f)] if kind=='sleepy' else
                 [('I am hungry.',h),('I am sleepy.',f),('I am ready to play.',not h and not f)] if kind=='state' else
                 [('I want to eat.',h),('I want to rest.',f),('I want to play.',not h and not f)])
        for qi,question in enumerate(p['previous_questions'][kind]):
            for wi,why in enumerate(p['why_questions']):
                if alignment=='unrecognized':reply='I do not know yet.'
                else:
                    choices=[s for s,supported in options if supported==(alignment=='supported')]
                    reply=choices[(qi+wi)%len(choices)]
                append(body,seed,kind,question,why,mode,alignment,reply)
    for seed,body,why in product(p['world_seeds'],bodies,p['why_questions']):
        append(body,seed,None,'',why,'cold','missing',None)
    assert warm==p['expected_warm_recipes']==12288 and cold==p['expected_cold_recipes']==256
    assert len(seen)==p['expected_total']==12544 and labels==control_labels
    receipt={'status':'symbolic design preflight, not physical training data or model evaluation',
             'warm_recipes':warm,'cold_recipes':cold,'unique_symbolic_inputs':len(seen),
             'alignment_counts':dict(groups),'max_context_tokens':maximum,'complete_immediate_antecedents':warm,
             'matched_control_target_hf_marginals':True,'control_unique_source_rows':len({x for pool in pools.values() for x in pool}),
             'target_hf_counts':[{'target':k[0],'hungry':k[1],'sleepy':k[2],'rows':n} for k,n in sorted(labels.items())],
             'recipe_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'proposal_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),
             'model_calls':0,'training_steps':0,'physical_fixtures_generated':0}
    (OUT/'design-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()

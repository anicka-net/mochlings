"""Conditional why-history diagnosis on consumed development, never training data."""
import json
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn,validate_inputs
from mochi.experiments.terrarium_repair import write_json
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/why-gold-replay-plan-20261014.json')
ROOT=Path('runs/why-gold-replay-20261014')


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    episodes=json.loads(Path(plan['episodes']).read_text());archive=json.loads(Path(plan['archive']).read_text())
    validate_inputs(episodes,archive,plan['seeds']);gold={e['seed']:e for e in episodes};saved={e['seed']:e for e in archive}
    torch.set_num_threads(2);brain=TerrariumSession(checkpoint_path=plan['checkpoint'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    ROOT.mkdir(exist_ok=False);rows=[]
    with torch.no_grad():
        for case in plan['cases']:
            seed=case['seed'];i=case['turn_index'];ep=gold[seed];turn=ep['turns'][i];assert turn['kind']=='why'
            actual=[t['generated'] for t in saved[seed]['turns'][:i]];correct=[t['target'] for t in ep['turns'][:i]]
            row={**case,'question':turn['question'],'target':turn['target'],'all_prior_correct':all(t['correct'] for t in saved[seed]['turns'][:i]),'immediate_prior_correct':saved[seed]['turns'][i-1]['correct']}
            values={}
            for arm,fixture,index,replies,target in [('actual',ep,i,actual,turn['target']),('gold',ep,i,correct,turn['target']),('cold',{'seed':seed,'turns':[turn]},0,[],'Why what?')]:
                value=replay_turn(brain,fixture,index,replies,observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)._asdict()
                value['expected']=target;value['correct']=equivalent(value['generated'],target);values[arm]=value
            assert values['actual']['generated']==saved[seed]['turns'][i]['generated']
            assert values['actual']['correct']==saved[seed]['turns'][i]['correct']
            if values['actual']['input_token_ids']==values['gold']['input_token_ids']:assert values['actual']['generated']==values['gold']['generated']
            rows.append({**row,'arms':values})
    write_json(ROOT/'rows.json',rows)
    summary={arm:{'correct':sum(r['arms'][arm]['correct'] for r in rows),'total':len(rows)} for arm in ['actual','gold','cold']}
    summary['conditional']={'rescued_errors':sum(not r['arms']['actual']['correct'] and r['arms']['gold']['correct'] for r in rows),
        'harmed_controls':sum(r['arms']['actual']['correct'] and not r['arms']['gold']['correct'] for r in rows),
        'all_prior_correct':sum(r['all_prior_correct'] for r in rows),'immediate_prior_correct':sum(r['immediate_prior_correct'] for r in rows),
        'actual_gold_tokens_identical':sum(r['arms']['actual']['input_token_ids']==r['arms']['gold']['input_token_ids'] for r in rows)}
    write_json(ROOT/'summary.json',{'scores':summary,'baseline_replay_exact':len(rows),'protocol_sha256':sha256_file(PLAN),'rows_sha256':sha256_file(ROOT/'rows.json'),'scope':plan['claim_boundary']})
    print(summary)


if __name__=='__main__':main()

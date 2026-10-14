"""OFFLINE oracle: substitute current numerical word features, keep native text."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments.terrarium_dialogue import PHRASES,equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn,validate_inputs
from mochi.experiments.terrarium_repair import write_json
from mochi.perception.observation import Observation
from mochi.memory.engram import Engram

PLAN=Path('research/tasks/previous-conditioning-oracle-20261014.json')
ROOT=Path('runs/previous-conditioning-oracle-20261014')


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(2);ROOT.mkdir(exist_ok=False)
    episodes=json.loads(Path(plan['fixture']).read_text());archive=json.loads(Path(plan['archive']).read_text())
    validate_inputs(episodes,archive,list(range(74000,74048)))
    brain=retention.LOADER(plan);brain.eval();brain.requires_grad_(False)
    initial={k:v.clone() for k,v in brain.state_dict().items()}
    canonical={('clarify' if k=='ambiguous' else k):qs[0] for k,qs in PHRASES['train'].items()}
    kinds=sorted(canonical);old=brain.speech_utterance_features
    with torch.no_grad():vectors={k:old([{'question':q}])[0,:brain.d_model] for k,q in canonical.items()}
    old_rows=[json.loads(line) for line in Path(plan['current_oracle_rows']).read_text().splitlines()]
    old_current={(r['seed'],r['turn']):r['arms']['canonical_current'] for r in old_rows}
    current_correct=sum(r['correct'] for r in old_current.values())
    counts={a:{'correct':0,'rescues':0,'harms':0} for a in ['native','previous','both','wrong_previous','wrong_both']};rows=[]
    with torch.no_grad(),(ROOT/'rows.jsonl').open('w') as stream:
        for ep,ar in zip(episodes,archive,strict=True):
            assert ep['seed']==ar['seed']
            for index,turn in enumerate(ep['turns']):
                results={};prior=[t['generated'] for t in ar['turns'][:index]]
                for arm in counts:
                    def features(samples):
                        value=old(samples)
                        if arm in ['both','wrong_both']:value[:,:brain.d_model]=vectors[turn['kind']]
                        if arm!='native' and index>0:
                            kind=ep['turns'][index-1]['kind']
                            if arm in ['wrong_previous','wrong_both']:kind=kinds[(kinds.index(kind)+1)%len(kinds)]
                            value[:,brain.d_model:]=vectors[kind]
                        return value
                    with patch.object(brain,'speech_utterance_features',features):
                        result=replay_turn(brain,ep,index,prior,observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)
                    if arm=='native':assert result.generated==ar['turns'][index]['generated']
                    else:assert result.input_token_ids==results['native']['input_token_ids']
                    assert result.input_token_ids==old_current[ep['seed'],index]['input_token_ids']
                    if index==0:
                        expected=ar['turns'][index]['generated'] if arm in ['native','previous','wrong_previous'] else old_current[ep['seed'],index]['generated']
                        assert result.generated==expected
                    ok=equivalent(result.generated,turn['target']);base=ar['turns'][index]['correct']
                    counts[arm]['correct']+=int(ok);counts[arm]['rescues']+=int(ok and not base);counts[arm]['harms']+=int(base and not ok)
                    results[arm]={**result._asdict(),'correct':ok}
                row={'seed':ep['seed'],'turn':index,'kind':turn['kind'],'target':turn['target'],'arms':results}
                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
            print(ep['seed'],counts,flush=True)
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in initial.items())
    by_kind={a:{k:{'correct':sum(r['arms'][a]['correct'] for r in rows if r['kind']==k),'total':sum(r['kind']==k for r in rows)} for k in kinds} for a in counts}
    previous_gate=(counts['previous']['correct']>=counts['native']['correct']+8 and counts['previous']['correct']>=counts['wrong_previous']['correct']+8)
    both_gate=(counts['both']['correct']>=current_correct+8 and counts['both']['correct']>=counts['wrong_both']['correct']+8)
    passed=previous_gate or both_gate
    write_json(ROOT/'results.json',{'counts':counts,'by_kind':by_kind,'all_native_replies_exact':True,'initial_token_contexts_exact':True,'all_model_state_exact':True,
        'further_feasibility_gate':passed,'previous_only_gate':previous_gate,'both_incremental_gate':both_gate,'reused_current_only_correct':current_correct,'protocol_sha256':sha256_file(PLAN),'scope':plan['scope']})
    print(counts,'gate',passed)

if __name__=='__main__':main()

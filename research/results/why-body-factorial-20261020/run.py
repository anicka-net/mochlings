"""Body / other-observation / transcript factorial; no activation injection."""
from copy import deepcopy
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_description_specificity import tensor_sha
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.perception.observation import Observation

PLAN=Path('research/tasks/why-body-factorial-20261020.json')
ROOT=Path('runs/why-body-factorial-20261020')


def main():
    p=json.loads(PLAN.read_text());original=json.loads(Path(p['exchange_plan']).read_text())
    for name,digest in p['input_sha256'].items():assert sha256_file(Path(name))==digest,name
    sources={name:json.loads(Path(name).read_text()) for name in original['training_rows']}
    fixtures={ep['seed']:ep for ep in json.loads(Path(original['fresh_fixture']).read_text())}
    old={(r['arm'],r['condition'],r['seed'],r['turn']):r for r in map(json.loads,Path(p['fresh_attempts']).read_text().splitlines()) if r['phase']=='fresh'}
    trained={(r['arm'],r['source'],r['index']):r for r in map(json.loads,Path(p['source_attempts']).read_text().splitlines()) if r['phase']=='initial'}
    prior={(r['arm'],r['condition'],r['seed'],r['turn'],r['cell']):r for r in map(json.loads,Path(p['prior_attempts']).read_text().splitlines()) if r['phase']!='repeat'}
    ROOT.mkdir(exist_ok=False);torch.set_num_threads(2);started=time.perf_counter();records=[];receipts=[]
    assert equivalent('Because I am sleepy.','Because I am sleepy.') and not equivalent('bad','Because I am sleepy.')
    for phase in ['controls','mixed','repeat']:
        for arm,checkpoint in original['heads'].items():
            brain=load_gated(json.loads(Path(original['training_plan']).read_text()),Path(checkpoint));brain.memory_bank=None
            assert not any(v.requires_grad for v in brain.parameters())
            before=frozen_digest(brain);completed=0
            for pair in p['pairs']:
                seed,j,c=pair['seed'],pair['turn'],pair['condition']
                source=sources[pair['source']][pair['index']]
                new=fixtures[seed]['turns'][j];archive=old[arm,c,seed,j]
                assert not source['memories'] and not new['memories']
                assert source['target']==new['target'] and source['question']==archive['current_question'] and source['previous_question']==archive['previous_question']
                for cell in (p['controls'] if phase=='controls' else p['mixed'] if phase=='mixed' else p['controls']+p['mixed']):
                    assert time.perf_counter()-started<p['wall_seconds']
                    observation=deepcopy(source['observation'] if cell[1]=='S' else new['observation'])
                    observation['body_state']=deepcopy(source['observation']['body_state'] if cell[0]=='S' else new['observation']['body_state'])
                    ids=source['text_ids'] if cell[2]=='S' else archive['input_token_ids']
                    used_seed=source['seed'] if cell=='SSS' else seed
                    brain.reset(seed=used_seed);brain.context.append_tokens(ids)
                    assert brain.context.token_ids==ids
                    component_hashes={}
                    capture={'raw':[],'token_ids':[],'first_inputs':None,'memory':[]};logits=brain.speech_logits
                    def speech(h,f,u=None):
                        if capture['first_inputs'] is None:
                            capture['first_inputs']={k:tensor_sha(v) for k,v in [('hidden',h),('sensory',f),('words',u)]}
                        component_hashes.update(body=tensor_sha(f[:,:4]),other=tensor_sha(f[:,4:]))
                        value=logits(h,f,u);decision=value.clone();starts=brain.speech_start_head.token_ids
                        assert not bool(brain.speech_start_head.vocabulary_only)
                        if not capture['token_ids'] and bool((starts>=0).all()):decision[:,starts]+=brain.speech_start_head(f[:,:4])
                        capture['token_ids'].append(int(decision.argmax(-1).item()));return value
                    with patch.object(brain,'speech_logits',speech),torch.no_grad():
                        raw=brain.generate_grounded_speech(Observation.from_dict(observation),explicit_memories=[],temperature=0,max_new_tokens=16,current_question=source['question'],previous_question=source['previous_question'])
                    capture['raw'].append(raw);generated=raw.split('\n')[0].strip() or '...'
                    row={'phase':phase,'arm':arm,'condition':c,'seed':seed,'turn':j,'cell':cell,
                         'source':pair['source'],'index':pair['index'],'target':source['target'],'used_seed':used_seed,
                         'input_token_ids':ids,'generated':generated,'correct':equivalent(generated,source['target']),
                         'capture':capture,'component_hashes':component_hashes,'observation':observation}
                    with (ROOT/'attempts.jsonl').open('a') as output:output.write(json.dumps(row)+'\n')
                    if cell=='SSS':
                        ref=trained[arm,pair['source'],pair['index']]
                        assert generated==ref['generated'] and row['correct']==ref['correct']
                        assert capture=={'raw':[ref['raw']],**ref['capture'],'memory':[]}
                    if cell=='NNN':
                        assert all(row[k]==archive[k] for k in ['generated','correct','capture','input_token_ids','target'])
                    if phase=='controls':
                        ref=prior[arm,c,seed,j,cell[0]+cell[2]]
                        assert all(row[k]==ref[k] for k in ['generated','correct','capture','input_token_ids','target','used_seed'])
                    if phase=='repeat':
                        reference=next(r for r in records if all(r[k]==row[k] for k in ['arm','condition','seed','turn','cell']))
                        assert all(row[k]==reference[k] for k in row if k!='phase')
                    records.append(row);completed+=1
            assert before==frozen_digest(brain)
            receipts.append({'phase':phase,'arm':arm,'calls':completed,'parameter_sha256':before,'unchanged':True})
            print(phase,arm,completed,flush=True);del brain
    assert len(records)==736
    for name,digest in p['input_sha256'].items():assert sha256_file(Path(name))==digest,name
    assert sha256_file(Path(original['reserved_path']))==original['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'calls':736,'exact_prior_controls':184,'clean_repeats':368,
        'seconds':time.perf_counter()-started,'receipts':receipts,'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')


if __name__=='__main__':main()

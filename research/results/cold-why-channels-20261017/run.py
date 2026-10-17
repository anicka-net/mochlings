"""Frozen two-channel wording factorial on consumed cold Why inputs."""
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_body_gated_logits import load_gated
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import replay_turn, strip_first_line
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation

PLAN = Path('research/tasks/cold-why-channels-20261017.json')
ROOT = Path('runs/cold-why-channels-20261017')


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    p = json.loads(PLAN.read_text())
    for name,digest in p['input_sha256'].items():
        assert sha256_file(Path(name))==digest, name
    ROOT.mkdir(exist_ok=False)
    training = json.loads(Path(p['training_plan']).read_text())
    fixture = json.loads(Path(p['fixture']).read_text())
    cases = [(i,ep,j,t) for i,ep in enumerate(fixture) for j,t in enumerate(ep['turns']) if t['kind']=='why']
    assert len(fixture)==48 and all(len(ep['turns'])==5 for ep in fixture) and len(cases)==32
    references = {arm:{phase:json.loads((Path(p['previous_root'])/f'{arm}-{phase}.json').read_text())
                       for phase in ['original','familiar']} for arm in p['heads']}
    torch.set_num_threads(2)
    started = time.perf_counter()
    records, receipts = [], []

    def run(brain,case,cell,familiar):
        assert time.perf_counter()-started < p['wall_seconds']
        i,ep,j,turn = case
        text_question = turn['question'] if cell[0]=='O' else familiar
        feature_question = turn['question'] if cell[1]=='O' else familiar
        cold = {'seed':ep['seed'],'family':ep['family'],'turns':[dict(turn,target='Why what?')]}
        native_generate = brain.generate_grounded_speech
        native_words, native_sensory, native_hidden = brain.speech_utterance_features, brain.speech_features, brain.forward_speech_hidden
        expected_words = native_words([{'question':feature_question,'previous_question':''}])
        captured = {'raw':[], 'words':[], 'sensory':[], 'first_hidden':[]}
        def words(samples):
            assert samples==[{'question':feature_question,'previous_question':''}]
            value = native_words(samples)
            assert torch.equal(value,expected_words) and torch.count_nonzero(value[:,brain.d_model:])==0
            captured['words'].append(tensor_sha(value))
            return value
        def sensory(batch):
            value = native_sensory(batch)
            captured['sensory'].append(tensor_sha(value))
            return value
        def hidden(*args,**kwargs):
            value = native_hidden(*args,**kwargs)
            if not captured['first_hidden']: captured['first_hidden'].append(tensor_sha(value[:,-1,:]))
            return value
        def generate(*args,**kwargs):
            assert kwargs['current_question']==text_question and kwargs['previous_question']==''
            value = native_generate(*args,**{**kwargs,'current_question':feature_question})
            captured['raw'].append(value)
            return value
        with patch.object(brain,'generate_grounded_speech',generate), patch.object(brain,'speech_utterance_features',words), patch.object(brain,'speech_features',sensory), patch.object(brain,'forward_speech_hidden',hidden), torch.no_grad():
            replay = replay_turn(brain,cold,0,[],text_question,
                                 observation_decode=Observation.from_dict,memory_decode=Engram.from_dict)
        result = {'arm':arm,'phase':phase,'flat_turn':5*i+j,'seed':ep['seed'],'cell':cell,
                  'familiar_question':familiar,'text_question':text_question,'feature_question':feature_question,
                  'target':'Why what?','capture':captured,**replay._asdict(),
                  'correct':equivalent(replay.generated,'Why what?')}
        channel_input = {'observation':turn['observation'],'memories':turn['memories'],
                         'input_token_ids':replay.input_token_ids,'text_question':text_question,
                         'feature_question':feature_question,'previous_question':''}
        result['channel_digest'] = hashlib.sha256(json.dumps(channel_input,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with (ROOT/'attempts.jsonl').open('a') as log: log.write(json.dumps(result)+'\n')
        assert all(len(values)==1 for values in captured.values())
        assert replay.generated==strip_first_line(captured['raw'][0])
        expected_ids = brain.tokenizer.encode(f'Caretaker: {text_question}\nMochi:',add_special_tokens=False)[-brain.context.max_tokens:]
        assert replay.input_token_ids==expected_ids and replay.previous_question==''
        if cell in ['OO','FF']:
            source = references[arm]['original' if cell=='OO' else 'familiar']
            previous = next(r for r in source if r['flat_turn']==5*i+j and r['current_question']==text_question)
            assert all(result[k]==previous[k] for k in ['generated','correct','input_token_ids','digest'])
            assert captured['raw'][0]==previous['raw']
        return result

    # All concordant controls precede any inconsistent-channel intervention.
    for phase in ['controls','mixed','repeat']:
        for arm,path in p['heads'].items():
            brain = load_gated(training,Path(path))
            assert not any(t.requires_grad for t in brain.parameters())
            before = frozen_digest(brain)
            phase_records = []
            for case in cases[:p['repeat_cases']] if phase=='repeat' else cases:
                specifications = [('OO',None)] if phase=='controls' else []
                specifications += [(cell,q) for q in p['familiar_questions'] for cell in
                                   (['FF'] if phase=='controls' else ['FO','OF'] if phase=='mixed' else ['FF','FO','OF'])]
                if phase=='repeat': specifications.insert(0,('OO',None))
                for cell,question in specifications:
                    row = run(brain,case,cell,question)
                    if phase=='repeat':
                        source = next(r for r in records if r['arm']==arm and r['flat_turn']==row['flat_turn'] and r['cell']==cell and r['familiar_question']==question)
                        assert all(row[k]==source[k] for k in row if k not in ['seconds','phase'])
                    phase_records.append(row)
            assert before==frozen_digest(brain)
            receipts.append({'phase':phase,'arm':arm,'calls':len(phase_records),'all_parameters_unchanged':True,'parameter_sha256':before})
            records.extend(phase_records)
            (ROOT/f'{arm}-{phase}.json').write_text(json.dumps(phase_records,indent=2)+'\n')
            print(arm,phase,len(phase_records),sum(r['correct'] for r in phase_records),flush=True)
            del brain
    assert len(records)==504
    assert all(sha256_file(Path(name))==digest for name,digest in p['input_sha256'].items())
    assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
    (ROOT/'execution.json').write_text(json.dumps({'protocol_sha256':sha256_file(PLAN),'calls':len(records),
        'seconds':time.perf_counter()-started,'parameter_receipts':receipts,'all_concordant_controls_exact':True,
        'actual_question_features_verified':True,'empty_previous_features_zero':True,'clean_loader_repeats_exact':True,
        'all_input_hashes_unchanged':True,'reserved_hash_unchanged':True,'scope':p['scope']},indent=2)+'\n')


if __name__=='__main__': main()

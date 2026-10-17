"""Frozen wording-only replay on consumed cold Why cases; no fitting."""
import hashlib
import json
import time
from collections import Counter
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

PLAN = Path('research/tasks/cold-why-replay-20261017.json')
ROOT = Path('runs/cold-why-replay-20261017')


def write(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2)+'\n')


def main():
    p = json.loads(PLAN.read_text())
    for name, digest in p['input_sha256'].items():
        assert sha256_file(Path(name)) == digest, name
    ROOT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    training = json.loads(Path(p['training_plan']).read_text())
    rows = json.loads(Path(p['training_rows']).read_text())
    counts = Counter(r['question'] for r in rows if r['kind']=='why' and
                     r['history_tokens']==0 and r['previous_question']=='')
    phrases = sorted(counts, key=lambda q: (-counts[q], q))[:2]
    assert phrases == p['familiar_questions']
    fixtures = json.loads(Path(p['fixture']).read_text())
    assert len(fixtures)==48 and all(len(ep['turns'])==5 for ep in fixtures)
    cases = [(i, ep, j, t) for i,ep in enumerate(fixtures) for j,t in enumerate(ep['turns']) if t['kind']=='why']
    assert len(cases) == 32
    archives = {arm:[t for ep in json.loads(Path(path).read_text()) for t in ep['turns']]
                for arm,path in p['archives'].items()}
    assert all(len(a)==240 for a in archives.values())
    started = time.perf_counter()
    results = {arm:{} for arm in p['heads']}
    receipts = []

    def run(brain, case, question):
        assert time.perf_counter()-started < p['wall_seconds']
        i, ep, j, turn = case
        # The cold fixture preserves the selected physical observation and explicit
        # memories, but contains no preceding dialogue or previous-question field.
        cold = {'seed':ep['seed'], 'family':ep['family'], 'turns':[dict(turn, target='Why what?')]}
        raw = []
        generate = brain.generate_grounded_speech
        def recording(*args, **kwargs):
            value = generate(*args, **kwargs)
            raw.append(value)
            return value
        with patch.object(brain, 'generate_grounded_speech', recording), torch.no_grad():
            replay = replay_turn(brain, cold, 0, [], question,
                                 observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)
        with (ROOT/'attempts.jsonl').open('a') as log:
            log.write(json.dumps({'arm':arm, 'phase':phase, 'flat_turn':5*i+j,
                                  'raw':raw, **replay._asdict()})+'\n')
        expected_ids = brain.tokenizer.encode(f'Caretaker: {question}\nMochi:', add_special_tokens=False)[-brain.context.max_tokens:]
        assert replay.input_token_ids == expected_ids and replay.previous_question == ''
        assert len(raw)==1 and strip_first_line(raw[0])==replay.generated
        payload = {'observation':turn['observation'], 'memories':turn['memories'],
                   'input_token_ids':expected_ids, 'current_question':question, 'previous_question':''}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',',':')).encode()).hexdigest()
        assert replay.digest == digest
        return {'episode_index':i, 'turn_index':j, 'flat_turn':5*i+j, 'seed':ep['seed'],
                'target':'Why what?', 'raw':raw[0], **replay._asdict(),
                'correct':equivalent(replay.generated, 'Why what?')}

    # Complete both archive controls before any wording intervention.
    for phase in ['original', 'familiar', 'repeat']:
        for arm,path in p['heads'].items():
            brain = load_gated(training, Path(path))
            assert not any(t.requires_grad for t in brain.parameters())
            before = frozen_digest(brain)
            output = []
            selected = cases[:p['repeat_cases']] if phase=='repeat' else cases
            for case in selected:
                questions = [case[3]['question']] if phase=='original' else phrases
                if phase=='repeat': questions = [case[3]['question'], *phrases]
                for question in questions:
                    result = run(brain, case, question)
                    if phase=='original':
                        archived = archives[arm][result['flat_turn']]
                        assert archived['kind']=='why' and archived['target']=='Why what?'
                        assert result['generated']==archived['generated'] and result['correct']==archived['correct']
                    if phase=='repeat':
                        source_phase = 'original' if question==case[3]['question'] else 'familiar'
                        reference = next(r for r in results[arm][source_phase] if
                                         r['flat_turn']==result['flat_turn'] and r['current_question']==question)
                        assert all(result[k]==reference[k] for k in result if k!='seconds')
                    output.append(result)
            assert before==frozen_digest(brain)
            if phase=='original': assert sum(r['correct'] for r in output)==p['expected_original_correct'][arm]
            results[arm][phase] = output
            write(f'{arm}-{phase}.json', output)
            receipts.append({'phase':phase, 'arm':arm, 'calls':len(output), 'all_parameter_digest':before, 'parameters_unchanged':True})
            print(arm, phase, len(output), sum(r['correct'] for r in output), flush=True)
            del brain
    assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
    assert all(sha256_file(Path(name))==digest for name,digest in p['input_sha256'].items())
    summary = {arm:{'original_correct':sum(r['correct'] for r in v['original']),
                   'familiar_correct':{q:sum(r['correct'] for r in v['familiar'] if r['current_question']==q) for q in phrases},
                   'repeated_cases':p['repeat_cases']} for arm,v in results.items()}
    write('verification.json', {'protocol_sha256':sha256_file(PLAN), 'all_original_archive_outputs_exact':True,
          'direct_token_ids_and_input_digests_verified':True, 'clean_loader_repeats_exact':True,
          'reserved_hash_unchanged':True, 'parameter_receipts':receipts, 'summary':summary,
          'seconds':time.perf_counter()-started, 'no_training_or_promotion':True, 'scope':p['scope']})
    print(json.dumps(summary, indent=2), flush=True)


if __name__=='__main__':
    main()

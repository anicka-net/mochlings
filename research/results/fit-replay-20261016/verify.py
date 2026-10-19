"""Independent selection/score recount and clean-loader conditional replay."""
import json
from pathlib import Path
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_fit_replay as ex
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import strip_first_line
from mochi.experiments.terrarium_transfer_diagnostics import generate

torch.set_num_threads(2);p=json.loads(ex.PLAN.read_text());root=ex.ROOT
assert sha256_file(root/'selection.json')==p['selection_sha256']
selection=json.loads((root/'selection.json').read_text());data=ex.datasets(p)
statuses={name:{} for name in p['variants']}
for subset,rows in data.items():
    cache=torch.load(Path(p['training_root'])/f'embedding-{subset}-cache.pt',map_location='cpu',weights_only=True)
    for name in p['variants']:
        pred=torch.load(root/f'{name}-{subset}-predictions.pt',map_location='cpu',weights_only=True)
        # Reconstruct whole-answer boundaries independently from target token lengths.
        brain=ex.load(p,'baseline') if subset=='rehearsal' and name=='baseline' else brain
        offset=0;values=[]
        for row in rows:
            tokens=brain.tokenizer.encode(row['target'],add_special_tokens=False)+[brain.tokenizer.eos_token_id]
            assert cache['labels'][offset:offset+len(tokens)].tolist()==tokens
            values.append(pred[offset:offset+len(tokens)].tolist()==tokens);offset+=len(tokens)
        assert offset==len(pred)==len(cache['labels'])
        assert sum(values)==p['expected_fit_counts'][name][subset]
        statuses[name][subset]=values
expected=[]
for subset,rows in data.items():
    stable=[i for i in range(len(rows)) if all(statuses[n][subset][i] for n in statuses)][:8]
    for i,row in enumerate(rows):
        flags={n:statuses[n][subset][i] for n in statuses};reasons=[]
        if len(set(flags.values()))>1:reasons.append('changed_fit')
        if not flags['baseline']:reasons.append('baseline_error')
        if i in stable:reasons.append('stable_correct_control')
        if reasons:expected.append({'subset':subset,'index':i,'kind':row['kind'],'target':row['target'],'fits':flags,'reasons':reasons})
assert expected==selection['rows']
replays={};repeat_counts={}
for name in statuses:
    replay=json.loads((root/f'{name}-replay.json').read_text());results=replay['rows']
    assert len(results)==len(expected) and replay['parameters_exact']
    assert replay['serialized_repeat_controls']==min(6,len(expected))
    for case,result in zip(expected,results,strict=True):
        row=data[case['subset']][case['index']]
        assert all(result[k]==v for k,v in case.items())
        for field in ['question','previous_question','seed']:
            assert result[field]==row[field]
        assert result['input_token_ids']==row['text_ids']
        assert result['generated']==strip_first_line(result['raw'])
        assert result['correct']==equivalent(result['generated'],row['target'])
    fresh=ex.load(p,name)
    indices=sorted(set([0,1,2,len(results)//2,len(results)-3,len(results)-2,len(results)-1]))
    with torch.no_grad():
        for i in indices:
            result=results[i];row=data[result['subset']][result['index']]
            assert generate(fresh,row)==result['generated']
    repeat_counts[name]=len(indices);replays[name]=results
actual=json.loads((root/'summary.json').read_text())['arms'];recount={}
for name in statuses:
    if name=='baseline':continue
    pairs=list(zip(replays['baseline'],replays[name],strict=True))
    lost=[(b,r) for b,r in pairs if b['fits']['baseline'] and not b['fits'][name]]
    stats={'selected':len(pairs),'semantic_harms':sum(b['correct'] and not r['correct'] for b,r in pairs),'semantic_rescues':sum(not b['correct'] and r['correct'] for b,r in pairs),'lost_exact_fits':len(lost),'gained_exact_fits':sum(not b['fits']['baseline'] and b['fits'][name] for b,r in pairs),'lost_fit_semantic_harms':sum(b['correct'] and not r['correct'] for b,r in lost),'lost_fit_still_semantically_correct':sum(r['correct'] for b,r in lost)}
    assert stats==actual[name];recount[name]=stats
for trial in ['language-coverage-20261016','coverage-backtrack-20261016']:
    assert not any((Path('runs')/trial).rglob('*fresh*transcript*.json'))
assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
Path(__file__).with_name('verification.json').write_text(json.dumps({'selection_reconstructed_from_all_saved_predictions':True,'all_raw_replies_and_grades_recounted':True,'clean_loader_repeat_counts':repeat_counts,'summaries':recount,'all_86000_87000_scoring_skipped':True,'reserved_hash_unchanged':True},indent=2)+'\n')
print('Verified',recount,flush=True)

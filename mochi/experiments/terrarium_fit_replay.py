"""Training-only conditional generation audit of exact teacher-forced fit changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_language_coverage as study
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import strip_first_line
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_transfer_diagnostics import generate

PLAN=Path('research/tasks/fit-replay-plan-20261016.json')
ROOT=Path('runs/fit-replay-20261016')


def load(p,name):
    variant=p['variants'][name]
    brain=study.gated.load_gated(p,Path(variant['checkpoint']))
    if 'head' in variant:
        brain.speech_readout.body_gated_calibrator.load_state_dict(torch.load(variant['head'],map_location='cpu',weights_only=True))
    brain.eval().requires_grad_(False);brain.memory_bank=None
    return brain


def datasets(p):
    with patch.object(study.cal.history,'ROOT',Path(p['training_root'])):
        return {n:study.cal.history.load_rows(n) for n in ['rehearsal','contrast']}


def classify(predictions,labels,positions):
    return [torch.equal(predictions[pos],labels[pos]) for pos in positions]


def select(p):
    ROOT.mkdir(exist_ok=False);rows=datasets(p);statuses={};counts={}
    for name in p['variants']:
        brain=load(p,name);statuses[name]={};counts[name]={}
        for subset,data in rows.items():
            cache=torch.load(Path(p['training_root'])/f'embedding-{subset}-cache.pt',map_location='cpu',weights_only=True)
            with torch.no_grad():
                predictions=torch.cat([brain.speech_logits(cache['hidden'][i:i+128],cache['sensory'][i:i+128],cache['utterances'][i:i+128]).argmax(-1) for i in range(0,len(cache['labels']),128)])
            positions=response_indices(brain,data,cache['labels'])
            statuses[name][subset]=classify(predictions,cache['labels'],positions)
            counts[name][subset]=sum(statuses[name][subset])
            torch.save(predictions,ROOT/f'{name}-{subset}-predictions.pt')
        assert counts[name]==p['expected_fit_counts'][name]
        print(name,counts[name],flush=True)
    selected=[]
    for subset,data in rows.items():
        stable=[i for i in range(len(data)) if all(statuses[n][subset][i] for n in p['variants'])][:p['stable_controls_per_subset']]
        for i,row in enumerate(data):
            flags={n:statuses[n][subset][i] for n in p['variants']}
            reasons=[]
            if len(set(flags.values()))>1:reasons.append('changed_fit')
            if not flags['baseline']:reasons.append('baseline_error')
            if i in stable:reasons.append('stable_correct_control')
            if reasons:selected.append({'subset':subset,'index':i,'kind':row['kind'],'target':row['target'],'fits':flags,'reasons':reasons})
    (ROOT/'selection.json').write_text(json.dumps({'rows':selected,'counts':counts,'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')
    print('Selected',len(selected),'training prefixes. Generation has not run.',flush=True)


def replay(p):
    selection=ROOT/'selection.json'
    assert sha256_file(selection)==p['selection_sha256']
    selected=json.loads(selection.read_text())['rows'];rows=datasets(p);results={}
    for name in p['variants']:
        brain=load(p,name);before=frozen_digest(brain);out=[]
        with torch.no_grad():
            for case in selected:
                row=rows[case['subset']][case['index']]
                brain.reset(seed=row['seed']);brain.context.clear();brain.context.append_tokens(row['text_ids'])
                assert brain.context.token_ids==row['text_ids']
                raw=brain.generate_grounded_speech(row['observation'],explicit_memories=row['memories'],temperature=0,max_new_tokens=p['max_new_tokens'],current_question=row['question'],previous_question=row['previous_question'])
                reply=strip_first_line(raw)
                out.append({**case,'seed':row['seed'],'question':row['question'],'previous_question':row['previous_question'],'input_token_ids':row['text_ids'],'raw':raw,'generated':reply,'correct':equivalent(reply,row['target'])})
        assert frozen_digest(brain)==before
        # Repeat the first six selected prefixes from a clean serialized loader.
        fresh=load(p,name)
        with torch.no_grad():
            for case in out[:p['serialized_replay_controls']]:
                assert generate(fresh,rows[case['subset']][case['index']])==case['generated']
        results[name]=out
        (ROOT/f'{name}-replay.json').write_text(json.dumps({'rows':out,'parameters_exact':True,'serialized_repeat_controls':min(len(out),p['serialized_replay_controls']),'protocol_sha256':sha256_file(PLAN)},indent=2)+'\n')
        print(name,'semantic',sum(r['correct'] for r in out),'/',len(out),flush=True)
    summaries={}
    for name in p['variants']:
        if name=='baseline':continue
        summary=Counter()
        for b,r in zip(results['baseline'],results[name],strict=True):
            summary['selected']+=1
            summary['semantic_harms']+=int(b['correct'] and not r['correct'])
            summary['semantic_rescues']+=int(not b['correct'] and r['correct'])
            lost=b['fits']['baseline'] and not b['fits'][name]
            gained=not b['fits']['baseline'] and b['fits'][name]
            summary['lost_exact_fits']+=int(lost);summary['gained_exact_fits']+=int(gained)
            summary['lost_fit_semantic_harms']+=int(lost and b['correct'] and not r['correct'])
            summary['lost_fit_still_semantically_correct']+=int(lost and r['correct'])
        summaries[name]=dict(summary)
    (ROOT/'summary.json').write_text(json.dumps({'arms':summaries,'scope':p['claim_boundary'],'reserved_hash_unchanged':sha256_file(Path(p['reserved_path']))==p['reserved_sha256']},indent=2)+'\n')
    print(summaries,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['select','replay']);a=parser.parse_args();p=json.loads(PLAN.read_text())
    for path,digest in p['audit_input_sha256'].items():assert sha256_file(Path(path))==digest,path
    assert sha256_file(Path(p['reserved_path']))==p['reserved_sha256']
    torch.set_num_threads(2);torch.manual_seed(20261016)
    (select if a.operation=='select' else replay)(p)


if __name__=='__main__':main()

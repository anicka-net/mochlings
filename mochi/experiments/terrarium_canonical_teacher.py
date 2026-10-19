"""Training-only feasibility of a canonical-language teacher; no optimization."""
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_dialogue import PHRASES
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices,fit
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_repair import write_json
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/canonical-teacher-preflight-20261014.json')
ROOT=Path('runs/canonical-teacher-preflight-20261014')


def rewrite_segments(tokens,replacements):
    if any(not key for key in replacements):raise ValueError('Empty query segment')
    lengths=sorted({len(key) for key in replacements},reverse=True);out=[];count=0;position=0
    while position<len(tokens):
        for length in lengths:
            if position+length>len(tokens):continue
            key=tuple(tokens[position:position+length])
            if key in replacements:
                out.extend(replacements[key]);position+=length;count+=1;break
        else:out.append(tokens[position]);position+=1
    return out,count


def catalog(rows):
    kinds=defaultdict(set)
    canonical={('clarify' if k=='ambiguous' else k):qs[0] for k,qs in PHRASES['train'].items()}
    for row in rows:kinds[row['question']].add(row['kind'])
    for kind,qs in PHRASES['train'].items():
        for question in qs:kinds[question].add('clarify' if kind=='ambiguous' else kind)
    if not all(len(k)==1 for k in kinds.values()):raise ValueError('Conflicting question-type annotation')
    lookup={q:next(iter(k)) for q,k in kinds.items()}
    assert all(not r['previous_question'] or r['previous_question'] in lookup for r in rows)
    return lookup,canonical


def canonical_rows(brain,rows,lookup,canonical):
    def piece(q):return brain.tokenizer.encode(f'Caretaker: {q}\nMochi:',add_special_tokens=False)
    replacements={}
    for question,kind in lookup.items():
        key=tuple(piece(question));value=piece(canonical[kind])
        assert key not in replacements or replacements[key]==value
        replacements[key]=value
    result=[];counts=[]
    for row in rows:
        current=piece(row['question']);assert row['text_ids'][-len(current):]==current
        tokens,count=rewrite_segments(row['text_ids'],replacements)
        tokens=tokens[-brain.context.max_tokens:];q=canonical[row['kind']]
        assert tokens[-len(piece(q)):]==piece(q)
        previous=canonical[lookup[row['previous_question']]] if row['previous_question'] else ''
        result.append({**row,'question':q,'previous_question':previous,'text_ids':tokens,
            'text':brain.tokenizer.decode(tokens,clean_up_tokenization_spaces=False)})
        counts.append(count)
    return result,counts


def selected_indices(rows,base_count):
    chosen=set(range(base_count,len(rows)));seen=set()
    for i,row in enumerate(rows[:base_count]):
        keys=[('question',row['question']),('kind_target',row['kind'],row['target'])]
        if any(key not in seen for key in keys):chosen.add(i)
        seen.update(keys)
    return sorted(chosen)


def main():
    plan=json.loads(PLAN.read_text())
    for p,h in plan['input_sha256'].items():assert sha256_file(Path(p))==h,p
    torch.set_num_threads(2)
    source=Path(plan['source_root'])
    with patch.object(history,'ROOT',source):rows=history.load_rows('contrast');rehearsal=history.load_rows('rehearsal')
    lookup,canonical=catalog(rehearsal+rows)
    brain=TerrariumSession(checkpoint_path=plan['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval();brain.requires_grad_(False);before=frozen_digest(brain)
    assert bool((brain.speech_start_head.token_ids<0).all()),'First-token bias would require an adjusted greedy-equivalence check'
    teacher,counts=canonical_rows(brain,rows,lookup,canonical)
    selected=selected_indices(rows,plan['base_contrast_rows'])
    actual=[rows[i] for i in selected];familiar=[teacher[i] for i in selected]
    raw_audit=history.row_audit(familiar);active=history.active_input_audit(brain,familiar)
    cache=torch.load(source/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    indices=response_indices(brain,rows,cache['labels']);positions=torch.cat([indices[i] for i in selected])
    original={k:v[positions] for k,v in cache.items()};del cache
    transformed=cache_rows(brain,familiar)
    assert torch.equal(original['labels'],transformed['labels']) and torch.equal(original['sensory'],transformed['sensory'])
    local=response_indices(brain,actual,original['labels']);assert max(len(x) for x in local)<=16
    scores={}
    for name,values,samples in [('actual',original,actual),('canonical',transformed,familiar)]:
        scores[name]={'all':fit(brain,values,samples,local)}
        for subset,chosen in [('base',[j for j,i in enumerate(selected) if i<plan['base_contrast_rows']]),('added',[j for j,i in enumerate(selected) if i>=plan['base_contrast_rows']])]:
            pos=torch.cat([local[j] for j in chosen]);part={k:v[pos] for k,v in values.items()};sample=[samples[j] for j in chosen]
            scores[name][subset]=fit(brain,part,sample,response_indices(brain,sample,part['labels']))
    passed=(scores['canonical']['added']['all']['correct']>=scores['actual']['added']['all']['correct']+plan['minimum_added_gain'] and scores['canonical']['base']['all']['correct']>=scores['actual']['base']['all']['correct'])
    assert frozen_digest(brain)==before
    ROOT.mkdir(exist_ok=False)
    write_json(ROOT/'selected-indices.json',selected)
    write_json(ROOT/'results.json',{'scores':scores,'feasibility_gate_passed':passed,'sample_rows':len(selected),'all_contrast_rows_rewritten':len(rows),
        'catalog_questions':len(lookup),'rewritten_segment_counts':dict(sorted((str(k),counts.count(k)) for k in set(counts))),
        'labels_sensory_exact':True,'all_parameters_exact':True,'raw_teacher_audit':raw_audit,'active_teacher_audit':active,
        'protocol_sha256':sha256_file(PLAN),'scope':plan['claim_boundary']})
    print({k:{s:v['all'] for s,v in scopes.items()} for k,scopes in scores.items()},'gate',passed)


if __name__=='__main__':main()

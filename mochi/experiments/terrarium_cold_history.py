"""Training-only counterfactual dialogue removal with unchanged physical evidence."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_why_coverage import train as train_with_tail_checks
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/cold-history-plan-20261014.json')
ROOT=Path('runs/cold-history-20261014')


def cold_row(row,current_tokens):
    assert row['previous_question']
    return {**row,'text_ids':list(current_tokens),'text':f"Caretaker: {row['question']}\nMochi:",'previous_question':'',
        'target':'Why what?' if row['kind']=='why' else row['target'],'cold_counterfactual':True}


def prepare(plan):
    retention.prepare(plan)
    brain=retention.LOADER(plan);base=original.rows('contrast');rehearsal=original.rows('rehearsal');added=[];sources=[]
    assert len(base)==plan['base_contrast_rows']
    for index,row in enumerate(base):
        if not row['previous_question']:continue
        tokens=brain.tokenizer.encode(f"Caretaker: {row['question']}\nMochi:",add_special_tokens=False)
        assert len(tokens)<=brain.context.max_tokens and row['text_ids'][-len(tokens):]==tokens
        added.append(cold_row(row,tokens));sources.append(index)
    assert len(added)==plan['expected_added_rows']
    raw_base=[history.serialize(r) for r in base]
    write_json(ROOT/'cold-additions-rows.json',[history.serialize(r) for r in added]);write_json(ROOT/'cold-source-indices.json',sources)
    combined=base+added;raw=history.row_audit(rehearsal+combined);active=history.active_input_audit(brain,rehearsal+combined)
    write_json(ROOT/'cold-input-audit.json',{'raw':raw,'active':active,'old_contrast_rows':len(base),'added_rows':len(added),
        'source_indices':sources,'source_physiology_observations_memories_unchanged':True,'why_target_change_only':'Why what?',
        'scope':'Only genuine training physical snapshots; counterfactual reset of human dialogue, not a new world trace. No development inputs.'})
    old=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    new=cache_rows(brain,added);indices=response_indices(brain,added,new['labels']);checks={}
    selected={'first':list(range(12)),'tail':list(range(len(added)-12,len(added))),
        'each_kind':[next(i for i,r in enumerate(added) if r['kind']==k) for k in sorted({r['kind'] for r in added})]}
    for name,ids in selected.items():
        samples=[added[i] for i in ids];positions=torch.cat([indices[i] for i in ids]);subset={k:v[positions] for k,v in new.items()}
        checks[name]=history.verify_cache(brain,samples,subset,response_indices(brain,samples,subset['labels']))
    combined_cache={k:torch.cat([old[k],new[k]]) for k in old}
    assert all(torch.equal(combined_cache[k][:len(old[k])],old[k]) for k in old)
    child=ROOT/'cold';child.mkdir()
    for f in ROOT.iterdir():
        if f.is_file():(child/f.name).symlink_to(f.resolve())
    def replace(name,data=None,tensor=None):
        path=child/name;assert path.is_symlink();path.unlink()
        if tensor is None:write_json(path,data)
        else:torch.save(tensor,path)
    serialized=[history.serialize(r) for r in combined]
    assert serialized[:len(base)]==raw_base
    replace('contrast-rows.json',serialized);replace('embedding-contrast-cache.pt',tensor=combined_cache)
    schedule=original.covering_schedule(history.groups(combined),plan['steps'],plan['batch_contrast'],plan['cold_schedule_seed'])
    replace('contrast-schedule.json',schedule)
    receipts=json.loads((ROOT/'cache-receipts.json').read_text());receipts['embedding-contrast']={'sha256':sha256_file(child/'embedding-contrast-cache.pt'),'tokens':len(combined_cache['labels']),'added_live_cache_checks':checks}
    replace('cache-receipts.json',receipts)
    manifest=json.loads((ROOT/'manifest.json').read_text());manifest['sha256']={name:sha256_file(child/name) for name in manifest['sha256']}
    for name in ['cold-additions-rows.json','cold-source-indices.json','cold-input-audit.json']:manifest['sha256'][name]=sha256_file(child/name)
    manifest.update(contrast_rows=len(combined),raw_input_audit=raw,active_input_audits={'embedding':active},inactive_cached_arms=['contextual'])
    replace('manifest.json',manifest)
    write_json(ROOT/'cold-cache-receipt.json',{'old_contrast_rows_and_cache_exact':True,'rehearsal_rows_cache_schedule_exact':True,'added_checks':checks,
        'manifest_sha256':sha256_file(child/'manifest.json'),'new_cache_sha256':sha256_file(child/'embedding-contrast-cache.pt')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);a=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['cold_history_source_sha256']
    torch.set_num_threads(p['threads']);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':train_with_tail_checks(p,'cold')
        else:
            original.check(p);out=ROOT/a.operation;out.mkdir(exist_ok=False);parent=p['parent'] if a.operation=='initial' else p['native_candidate']
            original.evaluate(retention.LOADER({**p,'parent':parent}),p,out,'embedding')

if __name__=='__main__':main()

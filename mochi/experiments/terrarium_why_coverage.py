"""Matched gold-history coverage: omitted versus previously eligible prefixes."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/why-coverage-plan-20261014.json')
ROOT=Path('runs/why-coverage-20261014')


def match_prefixes(records,seed):
    eligible=defaultdict(list);counts=Counter();pairs=[]
    for row in records:
        if row['included']:eligible[(row['previous_kind'],row['why_target'])].append(row)
    for group in eligible.values():group.sort(key=lambda r:hashlib.sha256(f"{seed}:{r['seed']}:{r['prefix_index']}".encode()).digest())
    for row in sorted((r for r in records if not r['included']),key=lambda r:(r['seed'],r['prefix_index'])):
        key=(row['previous_kind'],row['why_target']);group=eligible[key]
        if not group:raise ValueError(f'No eligible match for {key}')
        pairs.append((row,group[counts[key]%len(group)]));counts[key]+=1
    return pairs


def prepare(plan):
    retention.prepare(plan)
    audit=json.loads(Path(plan['coverage_audit']).read_text())
    episodes={ep['seed']:ep for ep in json.loads(Path(plan['native_training_episodes']).read_text())}
    pairs=match_prefixes(audit['records'],plan['matching_seed'])
    assert len(pairs)==plan['expected_omitted_prefixes']
    brain=retention.LOADER(plan,reset=False)
    base=original.rows('contrast');rehearsal=original.rows('rehearsal')
    assert len(base)==plan['base_contrast_rows']
    old_cache=torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    variants={'omitted':[],'eligible':[]};margins={v:Counter() for v in variants}
    for omitted,eligible in pairs:
        for v,record in [('omitted',omitted),('eligible',eligible)]:
            ep=episodes[record['seed']];index=record['prefix_index'];previous=ep['turns'][index-1];turn=ep['turns'][min(index,4)]
            assert previous['kind']==record['previous_kind']
            assert previous['observation']['body_state']==turn['observation']['body_state']
            assert history.targets(turn,previous,True)['why']==record['why_target']
            for question in plan['why_questions']:
                current={**turn,'question':question,'kind':'why','target':record['why_target']}
                row=history.at_prefix(brain,ep,index,[t['target'] for t in ep['turns'][:index]],current)
                variants[v].append(row);margins[v][(question,record['previous_kind'],record['why_target'])]+=1
    assert margins['omitted']==margins['eligible']
    assert len(variants['omitted'])==plan['expected_added_rows']==len(variants['eligible'])
    combined={v:base+rows for v,rows in variants.items()}
    assert history.groups(combined['omitted'])==history.groups(combined['eligible'])
    schedule=original.covering_schedule(history.groups(combined['omitted']),plan['steps'],plan['batch_contrast'],plan['matching_seed'])
    receipts=json.loads((ROOT/'cache-receipts.json').read_text());results={}
    raw_base=[history.serialize(r) for r in base]
    for variant,added in variants.items():
        child=ROOT/variant;child.mkdir()
        for path in ROOT.iterdir():
            if path.is_file():(child/path.name).symlink_to(path.resolve())
        def replace(name,data=None,tensor=None):
            p=child/name;assert p.is_symlink();p.unlink()
            if tensor is None:write_json(p,data)
            else:torch.save(tensor,p)
        new_cache=cache_rows(brain,added)
        checks=history.verify_cache(brain,added,new_cache,response_indices(brain,added,new_cache['labels']))
        cache={k:torch.cat([old_cache[k],new_cache[k]]) for k in old_cache}
        assert all(torch.equal(cache[k][:len(old_cache[k])],old_cache[k]) for k in old_cache)
        rows=combined[variant];raw=[history.serialize(r) for r in rows];assert raw[:len(base)]==raw_base
        raw_audit=history.row_audit(rehearsal+rows);active=history.active_input_audit(brain,rehearsal+rows)
        replace('contrast-rows.json',raw);replace('embedding-contrast-cache.pt',tensor=cache)
        replace('contrast-schedule.json',schedule)
        own_receipts={**receipts,'embedding-contrast':{**checks,'sha256':sha256_file(child/'embedding-contrast-cache.pt'),'tokens':len(cache['labels'])}}
        replace('cache-receipts.json',own_receipts)
        manifest=json.loads((ROOT/'manifest.json').read_text())
        manifest['sha256']={name:sha256_file(child/name) for name in manifest['sha256']}
        manifest.update(raw_input_audit=raw_audit,active_input_audits={'embedding':active})
        replace('manifest.json',manifest)
        results[variant]={'added_rows':len(added),'original_rows_and_cache_exact':True,'raw_input_audit':raw_audit,
            'active_input_audit':active,'added_live_cache_checks':checks,'manifest_sha256':sha256_file(child/'manifest.json')}
    write_json(ROOT/'coverage-receipt.json',{'matched_joint_question_prior_type_target_counts':True,
        'same_row_index_schedule_across_arms':True,'rehearsal_schedule_unchanged':True,'pairs':[{'omitted':o,'eligible':e} for o,e in pairs],
        'variants':results,'scope':'Genuine native training prefixes/gold replies only; no development inputs; other state/history covariates may differ between matched prefixes.'})


def train(plan,variant):
    verify=history.verify_cache
    def with_added_tail(brain,rows,cache,indices):
        result={'first':verify(brain,rows,cache,indices)}
        if len(rows)>plan['base_contrast_rows']:
            samples=rows[-12:];positions=torch.cat(indices[-12:]);subset={k:v[positions] for k,v in cache.items()}
            result['added_tail']=verify(brain,samples,subset,response_indices(brain,samples,subset['labels']))
        return result
    with patch.object(history,'verify_cache',with_added_tail):readout.train(plan,variant)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=['prepare','train','control']);parser.add_argument('--variant',choices=['eligible','omitted']);args=parser.parse_args()
    plan=json.loads(PLAN.read_text());retention.check(plan)
    assert sha256_file(Path(__file__))==plan['why_coverage_source_sha256']
    torch.set_num_threads(plan['threads']);torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if args.operation=='prepare':prepare(plan)
        elif args.operation=='train':assert args.variant is not None;train(plan,args.variant)
        else:
            original.check(plan);out=ROOT/'control';out.mkdir(exist_ok=False)
            original.evaluate(retention.LOADER(plan,reset=False),plan,out,'embedding')


if __name__=='__main__':main()

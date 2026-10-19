"""Redistribute existing questions across real training prefixes within each world."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_coverage as coverage
from mochi.experiments import terrarium_word_hygiene as hygiene
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import cache_rows, response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN = Path('research/tasks/question-counterbalance-plan-20261014.json')
ROOT = Path('runs/question-counterbalance-20261014')


def assignments(records, seed):
    """Latin rotations; hash-ordered worlds avoid alignment with world-family IDs."""
    groups = defaultdict(list)
    for i, row in enumerate(records):
        if not row['fixed']: groups[(row['kind'], row['seed'])].append(i)
    ranks = {}
    for kind in sorted({kind for kind, world in groups}):
        worlds = [world for k, world in groups if k == kind]
        worlds.sort(key=lambda world: hashlib.sha256(f'{seed}:{kind}:world:{world}'.encode()).digest())
        ranks.update({(kind, world): rank for rank, world in enumerate(worlds)})
    result = [r['question'] for r in records]
    for key, indices in groups.items():
        questions = [records[i]['question'] for i in indices]
        offset = ranks[key] % len(indices)
        for position, i in enumerate(indices): result[i] = questions[(position+offset) % len(indices)]
    assert Counter((r['seed'], r['kind'], r['question']) for r in records) == Counter((r['seed'], r['kind'], q) for r,q in zip(records,result,strict=True))
    assert all(not r['fixed'] or r['question'] == q for r,q in zip(records,result,strict=True))
    return result


def profile(records, questions):
    grouped = defaultdict(list)
    for row, question in zip(records, questions, strict=True): grouped[(row['kind'], question)].append(row)
    return [{'kind':kind, 'question':question, 'rows':len(rows),
        'prefix_indices':sorted({r['prefix_index'] for r in rows}),
        'source_prior_styles':sorted({r['prior_style'] for r in rows})}
        for (kind,question),rows in sorted(grouped.items())]


def source_records(plan):
    source_plan = json.loads(Path(plan['source_broader_plan']).read_text())
    episodes = json.loads(Path(source_plan['native_training_episodes']).read_text())
    transcripts = json.loads(Path(source_plan['parent_training_transcripts']).read_text())
    native = {ep['seed']:[t['question'] for t in ep['turns']] for ep in episodes}
    def capture(brain, source, index, replies, current):
        bad_prior = any(t['question'] in plan['excluded_questions'] for t in source['turns'][:index])
        return {'seed':source['seed'], 'kind':current['kind'], 'question':current['question'],
            'prefix_index':index, 'prior_style':'native' if [t['question'] for t in source['turns']]==native[source['seed']] else 'rephrased',
            'fixed':current['question']=='Hi!' or bad_prior, 'source':source, 'current':current}
    with patch.object(history,'at_prefix',capture):
        records,_ = coverage.broaden(None,episodes,transcripts,source_plan['new_train_phrases'],2)
    return records


def prepare(plan):
    retention.prepare(plan)
    brain = retention.preserved_loader(plan); retention.word_configure(brain,'readout',plan['rates'])
    old = original.rows('contrast'); serialized = [history.serialize(row) for row in old]
    first = len(json.loads(Path(plan['original_contrast_rows']).read_text()))
    selected = json.loads(Path(plan['selected_source_indices']).read_text())
    assert selected[:first] == list(range(first)) and len(selected) == len(old)
    source = source_records(plan); records = []; row_indices = []
    for row_index, source_index in enumerate(selected):
        if source_index < first: continue
        record = source[source_index-first]; ep = record['source']; index = record['prefix_index']
        rebuilt = history.at_prefix(brain,ep,index,[t['target'] for t in ep['turns'][:index]],record['current'])
        assert history.serialize(rebuilt) == serialized[row_index], row_index
        records.append(record); row_indices.append(row_index)
    questions = assignments(records,plan['assignment_seed']); new = list(old); changed = []
    for row_index,record,question in zip(row_indices,records,questions,strict=True):
        if question == record['question']: continue
        ep = record['source']; index = record['prefix_index']
        row = history.at_prefix(brain,ep,index,[t['target'] for t in ep['turns'][:index]],{**record['current'],'question':question})
        value = history.serialize(row)
        for key in ['observation','memories','target','kind','previous_question']: assert value[key] == serialized[row_index][key]
        assert hygiene.usable(value,plan['excluded_questions'])
        new[row_index] = row; changed.append(row_index)
    assert changed
    before = profile(records,[r['question'] for r in records]); after = profile(records,questions)
    for item in after:
        if item['kind'] in ['state','hungry','sleepy'] and item['rows'] >= 32:
            assert len(item['prefix_indices']) >= plan['minimum_prefix_positions']
            assert len(item['source_prior_styles']) == 2
    receipts = json.loads((ROOT/'cache-receipts.json').read_text())
    assert sha256_file(ROOT/'embedding-contrast-cache.pt') == receipts['embedding-contrast']['sha256']
    old_cache = torch.load(ROOT/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
    indices = response_indices(brain,old,old_cache['labels'])
    samples = [new[i] for i in changed]; rebuilt_cache = cache_rows(brain,samples)
    positions = torch.cat([indices[i] for i in changed])
    for key in ['labels','sensory']: assert torch.equal(rebuilt_cache[key],old_cache[key][positions])
    cache = {key:value.clone() for key,value in old_cache.items()}
    for key in cache: cache[key][positions] = rebuilt_cache[key]
    for key in ['labels','sensory']: assert torch.equal(cache[key],old_cache[key])
    checks = {'original':history.verify_cache(brain,new,cache,response_indices(brain,new,cache['labels'])),
        'changed':history.verify_cache(brain,samples,rebuilt_cache,response_indices(brain,samples,rebuilt_cache['labels']))}
    rehearsal = original.rows('rehearsal'); audit = history.row_audit(rehearsal+new)
    active = history.active_input_audit(brain,rehearsal+new)
    coverage.replace_link('contrast-rows.json',[history.serialize(row) for row in new])
    coverage.replace_link('embedding-contrast-cache.pt',tensor=cache)
    receipts['embedding-contrast'] = {**checks['changed'],'sha256':sha256_file(ROOT/'embedding-contrast-cache.pt'),'tokens':len(cache['labels'])}
    coverage.replace_link('cache-receipts.json',receipts)
    write_json(ROOT/'assignment-receipt.json',{'retained_new_rows_reconstructed_exactly':len(records),'changed_rows':len(changed),
        'question_world_kind_multiset_exact':True,'all_targets_and_sensory_cache_bitexact':True,
        'all_original_contrasts_exact':True,'warm_hi_and_bad_full_prior_rows_fixed':sum(r['fixed'] for r in records),
        'before':before,'after':after,'live_cache_checks':checks})
    manifest = json.loads((ROOT/'manifest.json').read_text())
    manifest.update(raw_input_audit=audit,active_input_audits={'embedding':active})
    manifest['sha256'] = {name:sha256_file(ROOT/name) for name in manifest['sha256']}
    manifest['sha256']['assignment-receipt.json'] = sha256_file(ROOT/'assignment-receipt.json')
    write_json(ROOT/'manifest.json',manifest)
    for variant in ('plain','anchored'):
        (ROOT/variant/'assignment-receipt.json').symlink_to((ROOT/'assignment-receipt.json').resolve())
        (ROOT/variant/'manifest.json').write_bytes((ROOT/'manifest.json').read_bytes())
    print('Counterbalanced',len(changed),'of',len(records),'new rows; original rows/labels/sensory/schedules exact',audit,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('operation',choices=['prepare','train','control','baseline'])
    args = parser.parse_args(); plan = json.loads(PLAN.read_text()); retention.check(plan)
    assert sha256_file(Path(__file__)) == plan['counterbalance_source_sha256']
    torch.set_num_threads(plan['threads']); torch.manual_seed(plan['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN),patch.object(coverage,'ROOT',ROOT):
        if args.operation=='prepare': prepare(plan)
        elif args.operation=='train': retention.train(plan,'anchored')
        else:
            original.check(plan); out = ROOT/args.operation; out.mkdir(exist_ok=False)
            brain = retention.LOADER(plan) if args.operation=='baseline' else retention.TerrariumSession(checkpoint_path=plan['control_candidate'],habitat_profile=retention.TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
            original.evaluate(brain,plan,out,'embedding')


if __name__=='__main__': main()

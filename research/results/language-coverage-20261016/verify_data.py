"""Independent paired-corpus, exact frozen-cache and compressed-input audit."""
import json
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_language_coverage as ex
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_body_contrasts import response_indices

torch.set_num_threads(2)
p=json.loads(ex.PLAN.read_text());ex.cal.retention.check(p)
root=ex.ROOT;selection=json.loads((root/'selection.json').read_text())
source=json.loads((Path(p['previous_root'])/'contrast-rows.json').read_text())
control=json.loads((root/'control/added-rows.json').read_text());novel=json.loads((root/'novel/added-rows.json').read_text())
brain=ex.cal.NATIVE_LOADER(p,reset=False).eval().requires_grad_(False)
for r,c,n in zip(selection,control,novel,strict=True):
    original=source[r['source_index']];assert c==original
    assert all(c[k]==n[k] for k in c if k not in ['question','previous_question','text','text_ids','history_tokens'])
    field='previous_question' if r['previous_role'] else 'question'
    assert n[field]==r['new_question'] and n[field] in p['new_train_phrases'][r['kind']]
    assert n['question' if r['previous_role'] else 'previous_question']==c['question' if r['previous_role'] else 'previous_question']
    old=brain.tokenizer.encode(f"Caretaker: {c[field]}\nMochi:",add_special_tokens=False)
    new=brain.tokenizer.encode(f"Caretaker: {n[field]}\nMochi:",add_special_tokens=False)
    starts=[i for i in reversed(range(len(c['text_ids'])-len(old)+1)) if c['text_ids'][i:i+len(old)]==old]
    assert starts;start=starts[0]
    expected=(c['text_ids'][:start]+new+c['text_ids'][start+len(old):])[-brain.context.max_tokens:]
    assert expected==n['text_ids']
    assert brain.tokenizer.decode(expected,clean_up_tokenization_spaces=False)==n['text']
counts=Counter((r['previous_role'],r['kind'],r['hunger_high'],r['fatigue_high']) for r in selection)
assert len(counts)==32 and set(counts.values())=={16} and len(selection)==512
assert len({r['source_index'] for r in selection})==470
with patch.object(ex.cal.history,'ROOT',root):old_rows=ex.cal.history.load_rows('contrast')
old=torch.load(root/'embedding-contrast-cache.pt',map_location='cpu',weights_only=True)
indices=response_indices(brain,old_rows,old['labels']);pos=torch.cat([indices[r['source_index']] for r in selection])
c=torch.load(root/'control/added-cache.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(v,old[k][pos]) for k,v in c.items())
with patch.object(ex.cal.history,'ROOT',root/'novel'):rows=ex.cal.history.load_rows('added')
cache=torch.load(root/'novel/added-cache.pt',map_location='cpu',weights_only=True)
rebuilt={k:[] for k in cache}
with torch.no_grad():
    for start in range(0,len(rows),12):
        batch=rows[start:start+12];h,labels=hidden_targets(brain,batch);keep=labels!=-100
        rebuilt['hidden'].append(h[keep]);rebuilt['labels'].append(labels[keep])
        f=brain.speech_features(brain.encoder.encode([r['observation'] for r in batch]));u=brain.speech_utterance_features(batch)
        for k,v in [('sensory',f),('utterances',u)]:rebuilt[k].append(v[:,None,:].expand(-1,h.shape[1],-1)[keep])
assert all(torch.equal(torch.cat(v),cache[k]) for k,v in rebuilt.items())
state=torch.load(p['joint_head'],map_location='cpu',weights_only=True)['state_dict']
ids=torch.tensor(json.loads((ex.gated.BASE/'vocabulary.json').read_text())['token_ids']);checks={}
with torch.no_grad():
    for arm in ['control','novel']:
        c=torch.load(root/arm/'added-cache.pt',map_location='cpu',weights_only=True);values=torch.load(root/arm/'added-fit-inputs.pt',map_location='cpu',weights_only=True)
        for start in range(0,len(c['labels']),128):
            sl=slice(start,start+128);h,f,u=[c[k][sl] for k in ['hidden','sensory','utterances']]
            z=ex.cal.latent(brain,h,f,u);bits=2*((f[:,1:3]*state['weight']+state['bias'])>=0).to(z.dtype)-1
            assert torch.equal(torch.cat([z,z*bits[:,0,None],z*bits[:,1,None]],1),values['z'][sl])
            scores=brain.speech_logits(h,f,u).double();bank=scores[:,ids].clone();scores[:,ids]=-torch.inf
            assert torch.equal(bank,values['bank'][sl]) and torch.equal(torch.logsumexp(scores,1),values['outside'][sl])
        assert torch.equal(ids[values['labels']],c['labels'])
        with patch.object(ex.cal.history,'ROOT',root/arm):extra=ex.cal.history.load_rows('added')
        positions=response_indices(brain,extra,c['labels']);weight=torch.zeros(len(c['labels']),dtype=torch.float64)
        for position in positions:weight[position]=1/(512*len(position))
        assert torch.equal(weight,values['weights']) and abs(float(weight.sum())-1)<1e-12
        checks[arm]={'all_extra_features_logits_normalizers_labels_weights_exact':True,'tokens':len(weight)}
for name in ['rehearsal-rows.json','contrast-rows.json','schedule.json','contrast-schedule.json','embedding-rehearsal-cache.pt','embedding-contrast-cache.pt']:
    assert sha256_file(root/name)==sha256_file(Path(p['previous_root'])/name)
assert sha256_file(ex.PLAN)==json.loads((root/'manifest.json').read_text())['plan_sha256']
result={'paired_rows':512,'all_control_rows_exact_existing_source':True,'all_novel_splices_and_unchanged_facts_verified':True,'strata':32,'draws_per_stratum':16,'unique_sources':470,'all_control_cache_fields_exact_source_subset':True,'all_novel_hidden_sensory_words_labels_replayed_exact':True,'arms':checks,'all_original_rows_caches_schedules_exact':True,'prepare_manifest_matches_final_prefit_protocol':True}
Path(__file__).with_name('data-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

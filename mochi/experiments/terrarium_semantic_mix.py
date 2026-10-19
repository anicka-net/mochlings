"""Training-only paired genuine/canonical-mixed word-feature supervision."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_readout_retention as readout
from mochi.experiments import terrarium_question_encoding as original
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_dialogue import PHRASES
from mochi.experiments.terrarium_speech_query import hidden_targets
from mochi.experiments.terrarium_body_contrasts import response_indices
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/semantic-mix-plan-20261015.json')
ROOT=Path('runs/semantic-mix-20261015')


def paired_cache_loss(old,brain,cache,positions):
    # Only the genuine view passes through readout's retention capture. The
    # mixed view gets grounded CE, not distillation of an unvalidated teacher.
    genuine=old(brain,cache,positions)
    logits=type(brain).speech_logits(brain,cache['hidden'][positions],cache['sensory'][positions],cache['mixed_utterances'][positions])
    return .5*(genuine+F.cross_entropy(logits,cache['labels'][positions]))


def word_map(brain,data):
    kinds={}
    for rows in data.values():
        for row in rows:
            q,k=row['question'],row['kind'];assert q not in kinds or kinds[q]==k;kinds[q]=k
    canonical={('clarify' if k=='ambiguous' else k):qs[0] for k,qs in PHRASES['train'].items()}
    questions=sorted(set(kinds)|{r['previous_question'] for rows in data.values() for r in rows})
    assert all(not q or q in kinds for q in questions)
    with torch.no_grad():
        originals=brain.speech_utterance_features([{'question':q} for q in questions])[:,:512]
        centers={k:brain.speech_utterance_features([{'question':q}])[0,:512] for k,q in canonical.items()}
    lookup={}
    for q,u in zip(questions,originals,strict=True):
        mixed=F.layer_norm((u+centers[kinds[q]])*.5,(512,)) if q else u
        key=u.numpy().tobytes()
        assert key not in lookup or torch.equal(lookup[key],mixed)
        lookup[key]=mixed
    return lookup


def mix_words(words,lookup):
    return torch.stack([torch.cat([lookup[part.detach().numpy().tobytes()] for part in row.split(512)]) for row in words])


def prepare(plan):
    retention.prepare(plan);brain=retention.LOADER(plan)
    data={name:original.rows(name) for name in ['rehearsal','contrast']};lookup=word_map(brain,data)
    original_features=brain.speech_utterance_features
    def features(samples):
        u=original_features(samples);mixed=mix_words(u,lookup)
        return torch.stack([mixed[i] if r.get('semantic_mix_view') else u[i] for i,r in enumerate(samples)])
    paired=[r for rows in data.values() for r in rows]
    paired += [{**r,'semantic_mix_view':True} for r in paired]
    raw=history.row_audit(paired)
    with patch.object(brain,'speech_utterance_features',features):active=history.active_input_audit(brain,paired)
    write_json(ROOT/'paired-input-audit.json',{'raw':raw,'active':active,'scope':'Artificial numerical word-feature interpolation only in augmented training view; genuine prefix/observation/memory/target unchanged. Offline type labels choose equivalent canonical phrase. No inference classifier or lookup.'})
    child=ROOT/'mixed';child.mkdir()
    for f in ROOT.iterdir():
        if f.is_file():(child/f.name).symlink_to(f.resolve())
    receipts=json.loads((ROOT/'cache-receipts.json').read_text());checks={}
    for name,rows in data.items():
        path=child/f'embedding-{name}-cache.pt';old=torch.load(path,map_location='cpu',weights_only=True)
        updated={**old,'mixed_utterances':mix_words(old['utterances'],lookup)}
        assert all(torch.equal(updated[k],v) for k,v in old.items())
        assert path.is_symlink();path.unlink();torch.save(updated,path)
        receipts[f'embedding-{name}']['sha256']=sha256_file(path)
        checks[name]={'rows':len(rows),'all_four_original_cache_fields_exact':True,'changed_word_token_vectors':int((updated['mixed_utterances']!=old['utterances']).any(-1).sum())}
    path=child/'cache-receipts.json';assert path.is_symlink();path.unlink();write_json(path,receipts)
    manifest=json.loads((ROOT/'manifest.json').read_text());manifest['sha256']={f:sha256_file(child/f) for f in manifest['sha256']}
    manifest['sha256']['paired-input-audit.json']=sha256_file(child/'paired-input-audit.json')
    manifest['inactive_cached_arms']=['contextual'];path=child/'manifest.json';assert path.is_symlink();path.unlink();write_json(path,manifest)
    write_json(ROOT/'mixed-cache-receipt.json',checks)


def train(plan):
    with patch.object(history,'ROOT',ROOT/'mixed'):data={n:history.load_rows(n) for n in ['rehearsal','contrast']}
    lookup=word_map(retention.LOADER(plan),data);cached,live=history.cache_loss,history.loss
    def cache_loss(brain,cache,positions):return paired_cache_loss(cached,brain,cache,positions)
    def live_loss(brain,samples):
        genuine=live(brain,samples);h,labels=hidden_targets(brain,samples);keep=labels!=-100
        f=brain.speech_features(brain.encoder.encode([r['observation'] for r in samples]))
        u=mix_words(brain.speech_utterance_features(samples),lookup)
        logits=type(brain).speech_logits(brain,h,f,u)
        return .5*(genuine+F.cross_entropy(logits[keep],labels[keep]))
    verify=history.verify_cache
    def checked(brain,rows,cache,indices):
        checks={'first':verify(brain,rows,cache,indices)}
        groups={'tail':list(range(len(rows)-12,len(rows))),
                'each_kind':[next(i for i,r in enumerate(rows) if r['kind']==k) for k in sorted({r['kind'] for r in rows})]}
        for name,ids in groups.items():
            samples=[rows[i] for i in ids];positions=torch.cat([indices[i] for i in ids]);subset={k:v[positions] for k,v in cache.items()}
            checks[name]=verify(brain,samples,subset,response_indices(brain,samples,subset['labels']))
        return checks
    with patch.object(history,'cache_loss',cache_loss),patch.object(history,'loss',live_loss),patch.object(history,'verify_cache',checked):readout.train(plan,'mixed')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=['prepare','train','native','initial']);a=parser.parse_args()
    p=json.loads(PLAN.read_text());retention.check(p);assert sha256_file(Path(__file__))==p['semantic_mix_source_sha256']
    torch.set_num_threads(2);torch.manual_seed(p['seed'])
    with patch.object(retention,'ROOT',ROOT),patch.object(retention,'PLAN',PLAN),patch.object(readout,'ROOT',ROOT),patch.object(readout,'PLAN',PLAN),patch.object(original,'ROOT',ROOT),patch.object(original,'PLAN',PLAN):
        if a.operation=='prepare':prepare(p)
        elif a.operation=='train':train(p)
        else:
            original.check(p);out=ROOT/a.operation;out.mkdir(exist_ok=False)
            parent=p['parent'] if a.operation=='initial' else p['native_candidate']
            original.evaluate(retention.LOADER({**p,'parent':parent}),p,out,'embedding')


if __name__=='__main__':main()

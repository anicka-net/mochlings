"""Frozen direct-hidden skip ablation at the first speech token; no training."""
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_readout_retention import residual
from mochi.experiments.terrarium_transfer_diagnostics import generate
from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_repair import write_json
from mochi.perception.observation import Observation
from mochi.memory.engram import Engram
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/direct-skip-probe-20261014.json')
ROOT=Path('runs/direct-skip-probe-20261014')


def skip_logits(head,hidden,delta,alpha):
    return head(alpha*hidden+delta)


def validate_contexts(contexts,episodes):
    expected={(seed,index) for seed in episodes for index in range(6)}
    assert len(contexts)==len(expected)
    assert {(r['seed'],r['turn_index']) for r in contexts}==expected
    for row in contexts:
        index=row['turn_index'];turn=episodes[row['seed']]['turns'][min(index,4)]
        expected_fields={k:turn[k] for k in ['question','target','kind']} if index<5 else {'question':'Hi!','target':'Hi!','kind':'greeting'}
        assert all(row[k]==v for k,v in expected_fields.items())
        assert row['population']==('fresh' if index<5 else 'warm')
        previous=episodes[row['seed']]['turns'][index-1]['question'] if index else ''
        assert row['arms']['full']['previous_question']==previous
        assert row['arms']['full']['current_question']==row['question']


def summarize(rows,alphas):
    result={}
    for population in ['fresh','warm']:
        selected=[r for r in rows if r['population']==population]
        result[population]={}
        for alpha in alphas:
            key=str(alpha)
            def counts(group):
                return {'correct':sum(r['arms'][key]['gold_first_token_correct'] for r in group),'total':len(group),
                    'rescues':sum(not r['arms']['1.0']['gold_first_token_correct'] and r['arms'][key]['gold_first_token_correct'] for r in group),
                    'harms':sum(r['arms']['1.0']['gold_first_token_correct'] and not r['arms'][key]['gold_first_token_correct'] for r in group)}
            result[population][key]={**counts(selected),'by_kind':{kind:counts([r for r in selected if r['kind']==kind]) for kind in sorted({r['kind'] for r in selected})}}
    return result


def main():
    plan=json.loads(PLAN.read_text())
    for path,digest in plan['input_sha256'].items():assert sha256_file(Path(path))==digest,path
    contexts=json.loads(Path(plan['contexts']).read_text());episodes={ep['seed']:ep for ep in json.loads(Path(plan['episodes']).read_text())}
    assert set(episodes)==set(plan['seeds']);validate_contexts(contexts,episodes)
    torch.set_num_threads(plan['threads'])
    ROOT.mkdir(exist_ok=False);shutil.copyfile(PLAN,ROOT/'protocol.json');shutil.copyfile(__file__,ROOT/'executed-source.py')
    brain=TerrariumSession(checkpoint_path=plan['checkpoint'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT).brain
    brain.eval();brain.requires_grad_(False);brain.memory_bank=None
    before=frozen_digest(brain);buffers={k:v.clone() for k,v in brain.named_buffers()}
    assert bool((brain.speech_start_head.token_ids<0).all())
    native=brain.speech_logits;head=brain.model.get_output_embeddings();answer_ids={word:brain.tokenizer.encode(word,add_special_tokens=False)[0] for word in ['Yes.','No.']}
    rows=[];start=time.perf_counter()
    with torch.no_grad(),(ROOT/'rows.jsonl').open('x') as stream:
        for context in contexts:
            assert time.perf_counter()-start<plan['wall_seconds']
            turn=episodes[context['seed']]['turns'][min(context['turn_index'],4)]
            sample={**context,'observation':Observation.from_dict(turn['observation']),
                'memories':[Engram.from_dict(m) for m in turn['memories']],
                'text_ids':context['arms']['full']['input_token_ids'],'previous_question':context['arms']['full']['previous_question']}
            first={}
            def capture(hidden,features,utterances=None):
                logits=native(hidden,features,utterances)
                if not first:first.update(hidden=hidden.clone(),features=features.clone(),utterances=utterances.clone(),logits=logits.clone())
                return logits
            with patch.object(brain,'speech_logits',capture):baseline=generate(brain,sample)
            assert baseline==context['arms']['full']['generated']
            assert equivalent(baseline,context['target'])==context['arms']['full']['correct']
            assert brain.context.token_ids==sample['text_ids']
            delta=residual(brain,brain,first['hidden'],first['features'],first['utterances'])
            assert torch.equal(skip_logits(head,first['hidden'],delta,1.0),first['logits'])
            gold=brain.tokenizer.encode(context['target'],add_special_tokens=False)[0];arms={}
            for alpha in plan['alphas']:
                logits=skip_logits(head,first['hidden'],delta,alpha)[0];predicted=int(logits.argmax())
                other=logits.clone();other[gold]=-torch.inf
                arms[str(alpha)]={'first_token_id':predicted,'first_token_text':brain.tokenizer.decode([predicted]),
                    'gold_first_token_correct':predicted==gold,'gold_margin':float(logits[gold]-other.max()),
                    'yes_minus_no':float(logits[answer_ids['Yes.']]-logits[answer_ids['No.']]) if context['kind'] in ['hungry','sleepy'] else None}
            assert arms['1.0']['first_token_id']==int(first['logits'].argmax(-1).item())
            row={k:context[k] for k in ['seed','turn_index','population','kind','question','target']}
            row.update(baseline_generated=baseline,baseline_semantic_correct=context['arms']['full']['correct'],gold_first_token_id=gold,arms=arms)
            stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row)
            if len(rows)%24==0:print('replayed',len(rows),'of',len(contexts),'seconds',round(time.perf_counter()-start,2),flush=True)
    assert frozen_digest(brain)==before
    assert all(torch.equal(v,dict(brain.named_buffers())[k]) for k,v in buffers.items())
    baseline={pop:sum(r['baseline_semantic_correct'] for r in rows if r['population']==pop) for pop in ['fresh','warm']}
    assert baseline==plan['expected_semantic_baseline']
    write_json(ROOT/'results.json',{'scores':summarize(rows,plan['alphas']),'baseline_semantic_correct':baseline,
        'baseline_reply_replays_exact':len(rows),'native_first_logits_exact':len(rows),'parameters_and_buffers_exact':True,
        'seconds':time.perf_counter()-start,'protocol_sha256':sha256_file(PLAN),'raw_sha256':sha256_file(ROOT/'rows.jsonl'),'scope':plan['claim_boundary']})
    print('complete',baseline,flush=True)


if __name__=='__main__':main()

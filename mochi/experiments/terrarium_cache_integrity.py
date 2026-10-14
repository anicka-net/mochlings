"""All-row frozen input parity and query-covering hidden-cache replay; no updates."""
import json,random
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_word_retention as retention
from mochi.experiments import terrarium_self_history as history
from mochi.experiments.terrarium_body_contrasts import response_indices,cache_rows
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/cache-integrity-audit-20261014.json')
ROOT=Path('runs/cache-integrity-audit-20261014')


def main():
    p=json.loads(PLAN.read_text())
    for path,h in p['input_sha256'].items():assert sha256_file(Path(path))==h,path
    torch.set_num_threads(2);ROOT.mkdir(exist_ok=False);brain=retention.LOADER(p);brain.requires_grad_(False);brain.eval()
    before={k:v.clone() for k,v in brain.state_dict().items()};source=Path(p['source_root']);results={};rng=random.Random(p['seed'])
    with patch.object(history,'ROOT',source):data={n:history.load_rows(n) for n in ['rehearsal','contrast']}
    questions=sorted({r[k] for rows in data.values() for r in rows for k in ['question','previous_question']})
    with torch.no_grad():vectors=brain.speech_utterance_features([{'question':q} for q in questions])[:,:512]
    lookup=dict(zip(questions,vectors,strict=True))
    for name,rows in data.items():
        cache=torch.load(source/f'embedding-{name}-cache.pt',map_location='cpu',weights_only=True);indices=response_indices(brain,rows,cache['labels']);bad=[];max_u=0.;max_f=0.
        with torch.no_grad():
            for i,row in enumerate(rows):
                u=torch.cat([lookup[row['question']],lookup[row['previous_question']]])
                f=brain.speech_features(brain.encoder.encode([row['observation']]))[0]
                ids=indices[i];du=float((cache['utterances'][ids]-u).abs().max());df=float((cache['sensory'][ids]-f).abs().max())
                max_u=max(max_u,du);max_f=max(max_f,df)
                if du or df:bad.append({'row':i,'kind':row['kind'],'utterance_max_difference':du,'sensory_max_difference':df})
        write_json(ROOT/f'{name}-field-parity.json',{'rows':len(rows),'mismatches':bad,'utterance_max_difference':max_u,'sensory_max_difference':max_f})
        assert not bad,'Frozen cache input field mismatch; stop downstream optimization'
        selected={};
        for i,row in enumerate(rows):selected.setdefault(row['question'],i)
        ids=sorted(set(selected.values())|set(rng.sample(range(len(rows)),p['random_extra_rows'])))
        samples=[rows[i] for i in ids];positions=torch.cat([indices[i] for i in ids]);expected=cache_rows(brain,samples)
        torch.save(expected,ROOT/f'{name}-recomputed.pt');write_json(ROOT/f'{name}-selected.json',ids)
        diffs={}
        for key,value in expected.items():
            actual=cache[key][positions]
            if key=='hidden':torch.testing.assert_close(actual,value,atol=1e-6,rtol=1e-5)
            else:assert torch.equal(actual,value),key
            diffs[key]=float((actual-value).abs().max())
        results[name]={'all_row_input_fields_exact':True,'rows':len(rows),'unique_queries':len(selected),'hidden_replay_rows':len(ids),'hidden_replay_token_count':len(positions),'max_differences':diffs}
        print(name,results[name],flush=True)
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in before.items())
    write_json(ROOT/'results.json',{'datasets':results,'all_model_state_exact':True,'protocol_sha256':sha256_file(PLAN),'scope':p['scope']})

if __name__=='__main__':main()

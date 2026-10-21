"""Frozen CPU preparation pilot; backward checks only, never an optimizer."""
import hashlib,json,resource,time
from pathlib import Path
import torch
import torch.nn.functional as F
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.experiments.terrarium_body_gated_logits import load_gated,features
from mochi.experiments.terrarium_body_contrasts import cache_rows,response_indices
from mochi.experiments.terrarium_self_history import verify_cache
from mochi.experiments.terrarium_speech_adapter import frozen_digest
from mochi.experiments.terrarium_logit_calibration import latent,compressed_loss

PLAN=Path('research/tasks/body-context-cache-pilot-20261020.json')
OUT=Path(__file__).parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def main():
    p=json.loads(PLAN.read_text());root=Path(p['root']);assert not root.exists()
    def identities():
        for n,h in p['input_sha256'].items():assert sha(n)==h,n
        assert sha(p['parent'])==p['parent_sha256']
        assert sha(p['reserved_path'])==p['reserved_sha256']
    identities();root.mkdir();torch.set_num_threads(2);torch.manual_seed(p['seed']);start=time.perf_counter()
    def ceiling():assert time.perf_counter()-start<p['wall_seconds'],'Pilot ceiling; no automatic retry'
    def load():
        before=time.perf_counter();b=load_gated(json.loads(Path(p['training_plan']).read_text()),Path(p['parent']))
        assert all(v.device.type=='cpu' for v in b.parameters());assert not any(v.requires_grad for v in b.parameters())
        return b,time.perf_counter()-before
    brain,load_seconds=load();initial=frozen_digest(brain)
    head=brain.speech_readout.body_gated_calibrator
    assert sum(x.numel() for x in head.parameters())==9457
    mode=torch.load(p['parent'],map_location='cpu',weights_only=True)['metadata']['body_gate_mode']
    receipts={};cached={};datasets={}
    for name in ['control','candidate']:
        ceiling();raw=json.loads(Path(p[f'{name}_rows']).read_text());assert len(raw)==112
        rows=[{**r,'observation':Observation.from_dict(r['observation']),'memories':[Engram.from_dict(m) for m in r['memories']]} for r in raw]
        datasets[name]=rows;before=time.perf_counter();cache=cache_rows(brain,rows);seconds=time.perf_counter()-before
        assert all(v.device.type=='cpu' and not v.requires_grad for v in cache.values())
        indices=response_indices(brain,rows,cache['labels']);head.requires_grad_(True);parity=[];before=time.perf_counter()
        for offset in range(0,len(rows),12):
            ceiling();parity.append(verify_cache(brain,rows[offset:offset+12],cache,indices[offset:offset+12]))
        parity_seconds=time.perf_counter()-before
        # A deliberately wrong hidden cache must fail the same live/cache gate.
        bad={**cache,'hidden':torch.zeros_like(cache['hidden'])}
        try:verify_cache(brain,rows[:12],bad,indices[:12])
        except AssertionError:tamper_rejected=True
        else:raise AssertionError('Corrupted cache was accepted')
        head.requires_grad_(False);brain.zero_grad(set_to_none=True)
        assert frozen_digest(brain)==initial
        # Compress the exact full vocabulary normalizer, preserving all 49 target IDs.
        before=time.perf_counter();ids=brain.speech_readout.gated_token_ids
        arrays={k:[] for k in ['x','bank','outside','labels']};normalizer_error=0.;gradient_checks=0
        for offset in range(0,len(cache['labels']),128):
            ceiling();h,f,u=[cache[k][offset:offset+128] for k in ['hidden','sensory','utterances']];labels=cache['labels'][offset:offset+128]
            with torch.no_grad():
                z=latent(brain,h,f,u);x=features(z,f[:,:4],mode,brain.speech_readout.gate_weight,brain.speech_readout.gate_bias)
                scores=brain.speech_logits(h,f,u).double();bank=scores[:,ids].clone();normalizer=torch.logsumexp(scores,-1);scores[:,ids]=-torch.inf;outside=torch.logsumexp(scores,-1)
                split=torch.logaddexp(torch.logsumexp(bank,-1),outside)
                torch.testing.assert_close(normalizer,split,atol=1e-10,rtol=1e-10)
                normalizer_error=max(normalizer_error,float((normalizer-split).abs().max()))
                mapped=torch.searchsorted(ids,labels);assert torch.equal(ids[mapped],labels)
            # Delta at zero has the same gradient as the existing linear head.
            head.requires_grad_(True);brain.zero_grad(set_to_none=True)
            live=F.cross_entropy(brain.speech_logits(h,f,u),labels);live.backward()
            expected=[v.grad.clone() for v in head.parameters()]
            delta=torch.nn.Linear(192,len(ids),dtype=torch.float64)
            with torch.no_grad():delta.weight.zero_();delta.bias.zero_()
            compact=compressed_loss(bank,outside,delta(x.double()),mapped,torch.full((len(x),),1/len(x),dtype=torch.float64),0.)
            compact.backward();torch.testing.assert_close(live.double(),compact,atol=1e-6,rtol=1e-6)
            for actual,ref in zip(delta.parameters(),expected,strict=True):torch.testing.assert_close(actual.grad,ref.double(),atol=1e-6,rtol=1e-5)
            gradient_checks+=1;head.requires_grad_(False);brain.zero_grad(set_to_none=True)
            for k,v in zip(arrays,[x,bank,outside,mapped],strict=True):arrays[k].append(v.detach().cpu())
        compact={k:torch.cat(v) for k,v in arrays.items()};compression_seconds=time.perf_counter()-before
        assert frozen_digest(brain)==initial
        path=root/f'{name}-cache.pt';torch.save(cache,path);torch.save(compact,root/f'{name}-compressed.pt');cached[name]=cache
        receipts[name]={'rows':len(rows),'tokens':len(cache['labels']),'cache_seconds':seconds,'all_row_parity_seconds':parity_seconds,'parity_batches':parity,'corrupt_hidden_cache_rejected':tamper_rejected,'compression_and_gradient_seconds':compression_seconds,'normalizer_max_error':normalizer_error,'compressed_gradient_batches':gradient_checks,'tensor_bytes':sum(v.numel()*v.element_size() for v in cache.values()),'compressed_tensor_bytes':sum(v.numel()*v.element_size() for v in compact.values()),'cache_file_bytes':path.stat().st_size,'cache_sha256':sha(path),'memory_rows':sum(bool(r['memories']) for r in rows)}
        write(root/f'{name}-receipt.json',receipts[name]);print(name,json.dumps({k:v for k,v in receipts[name].items() if k!='parity_batches'}),flush=True)
    assert frozen_digest(brain)==initial;del brain
    replay,repeat_load_seconds=load();assert frozen_digest(replay)==initial
    for name in ['control','candidate']:
        ceiling();before=time.perf_counter();again=cache_rows(replay,datasets[name])
        assert all(torch.equal(v,again[k]) for k,v in cached[name].items()),name
        receipts[name]['clean_load_cache_bitwise_equal']=True;receipts[name]['repeat_cache_seconds']=time.perf_counter()-before
    identities();assert frozen_digest(replay)==initial;ceiling()
    estimate=sum(receipts[n]['cache_seconds'] for n in receipts)*12544/112
    result={'status':'passed','protocol_sha256':sha(PLAN),'load_seconds':load_seconds,'repeat_load_seconds':repeat_load_seconds,'arms':receipts,'model_parameter_digest':initial,'all_weights_unchanged':True,'training_steps':0,'free_generation_calls':0,'cpu_threads':torch.get_num_threads(),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'total_seconds':time.perf_counter()-start,'linear_full_two_arm_cache_seconds':estimate,'proposed_full_cache_ceiling_seconds':max(600,round(estimate*2)),'scope':'Teacher-forced cache construction/parity only; no free generation, held-out evaluation or fitting.'}
    write(OUT/'pilot-receipt.json',result);write(root/'receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k!='arms'}),flush=True)
if __name__=='__main__':main()

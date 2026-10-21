"""Full frozen-parent caches; preparation only, no optimizer or generation."""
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

PLAN=Path('research/tasks/body-context-full-cache-20261021.json')
OUT=Path(__file__).parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def rows(path):
    return [{**r,'observation':Observation.from_dict(r['observation']),'memories':[Engram.from_dict(m) for m in r['memories']]}
            for r in (json.loads(line) for line in Path(path).read_text().splitlines())]

def compress(brain,cache,mode,check):
    ids=brain.speech_readout.gated_token_ids;head=brain.speech_readout.body_gated_calibrator
    arrays={k:[] for k in ['x','bank','outside','labels']};error=0.;batches=0
    for offset in range(0,len(cache['labels']),128):
        check();h,f,u=[cache[k][offset:offset+128] for k in ['hidden','sensory','utterances']];labels=cache['labels'][offset:offset+128]
        with torch.no_grad():
            x=features(latent(brain,h,f,u),f[:,:4],mode,brain.speech_readout.gate_weight,brain.speech_readout.gate_bias)
            scores=brain.speech_logits(h,f,u).double();bank=scores[:,ids].clone();normalizer=torch.logsumexp(scores,-1)
            scores[:,ids]=-torch.inf;outside=torch.logsumexp(scores,-1)
            split=torch.logaddexp(torch.logsumexp(bank,-1),outside)
            torch.testing.assert_close(normalizer,split,atol=1e-10,rtol=1e-10)
            error=max(error,float((normalizer-split).abs().max()))
            mapped=torch.searchsorted(ids,labels);assert torch.equal(ids[mapped],labels)
        head.requires_grad_(True);brain.zero_grad(set_to_none=True)
        live=F.cross_entropy(brain.speech_logits(h,f,u),labels);live.backward()
        expected=[v.grad.clone() for v in head.parameters()]
        delta=torch.nn.Linear(192,len(ids),dtype=torch.float64)
        with torch.no_grad():delta.weight.zero_();delta.bias.zero_()
        compact=compressed_loss(bank,outside,delta(x.double()),mapped,torch.full((len(x),),1/len(x),dtype=torch.float64),0.)
        compact.backward();torch.testing.assert_close(live.double(),compact,atol=1e-6,rtol=1e-6)
        for actual,ref in zip(delta.parameters(),expected,strict=True):torch.testing.assert_close(actual.grad,ref.double(),atol=1e-6,rtol=1e-5)
        head.requires_grad_(False);brain.zero_grad(set_to_none=True)
        for k,v in zip(arrays,[x,bank,outside,mapped],strict=True):arrays[k].append(v.detach().cpu())
        batches+=1
    return {k:torch.cat(v) for k,v in arrays.items()},{'normalizer_max_error':error,'compressed_gradient_batches':batches}

def main():
    p=json.loads(PLAN.read_text());root=Path(p['root']);assert not root.exists(),'Preserve every attempt'
    def identities():
        for n,h in p['input_sha256'].items():assert sha(n)==h,n
        assert sha(p['reserved_path'])==p['reserved_sha256']
    identities();root.mkdir();torch.set_num_threads(2);torch.manual_seed(p['seed']);start=time.perf_counter()
    cache_seconds=0.;other_seconds=0.
    def ceiling():
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<p['peak_rss_ceiling_kib'],'Peak RSS ceiling'
        assert time.perf_counter()-start<p['total_wall_seconds'],'Total wall ceiling'
        assert cache_seconds<p['cache_wall_seconds'],'Aggregate construction ceiling'
        assert other_seconds<p['verification_wall_seconds'],'Verification ceiling'
    def load():
        b=load_gated(json.loads(Path(p['training_plan']).read_text()),Path(p['parent']))
        assert all(v.device.type=='cpu' and not v.requires_grad for v in b.parameters())
        assert sum(v.numel() for v in b.speech_readout.body_gated_calibrator.parameters())==9457
        return b
    brain=load();initial=frozen_digest(brain)
    mode=torch.load(p['parent'],map_location='cpu',weights_only=True)['metadata']['body_gate_mode']
    # Replay the old positive and deliberately corrupted-cache gates before expansion.
    preflight={}
    for name in p['arms_order']:
        sample=json.loads(Path(p[f'pilot_{name}_rows']).read_text())[:12]
        sample=[{**r,'observation':Observation.from_dict(r['observation']),'memories':[Engram.from_dict(m) for m in r['memories']]} for r in sample]
        cache=torch.load(p[f'pilot_{name}_cache'],map_location='cpu',weights_only=True)
        indices=response_indices(brain,sample,cache['labels'][:sum(len(brain.tokenizer.encode(r['target'],add_special_tokens=False))+1 for r in sample)])
        head=brain.speech_readout.body_gated_calibrator;head.requires_grad_(True)
        positive=verify_cache(brain,sample,cache,indices)
        try:verify_cache(brain,sample,{**cache,'hidden':torch.zeros_like(cache['hidden'])},indices)
        except AssertionError:pass
        else:raise AssertionError('Broken cache accepted')
        head.requires_grad_(False);brain.zero_grad(set_to_none=True)
        preflight[name]={**positive,'broken_cache_rejected':True};assert frozen_digest(brain)==initial
    other_seconds=time.perf_counter()-start;write(root/'preflight.json',preflight)
    receipts={}
    for name in p['arms_order']:
        data=rows(p[f'{name}_rows']);assert len(data)==12544
        chunks={k:[] for k in ['hidden','labels','sensory','utterances']};arm_seconds=0.
        for offset in range(0,len(data),12):
            ceiling();before=time.perf_counter();block=cache_rows(brain,data[offset:offset+12]);elapsed=time.perf_counter()-before
            cache_seconds+=elapsed;arm_seconds+=elapsed
            for k,v in block.items():
                assert v.device.type=='cpu' and not v.requires_grad;chunks[k].append(v)
            if offset%120==0:print(json.dumps({'phase':'cache','arm':name,'rows':offset+len(data[offset:offset+12]),'total_rows':len(data),'cache_seconds':cache_seconds}),flush=True)
        cache={k:torch.cat(v) for k,v in chunks.items()};del chunks
        indices=response_indices(brain,data,cache['labels']);assert len(cache['labels'])==58368
        index_path=root/f'{name}-index.json';write(index_path,[int(v[0]) for v in indices]+[len(cache['labels'])])
        ceiling();verify_start=time.perf_counter()
        def verification_ceiling():
            ceiling();assert other_seconds+time.perf_counter()-verify_start<p['verification_wall_seconds'],'Verification ceiling'
        parity=[];brain.speech_readout.body_gated_calibrator.requires_grad_(True)
        for offset in p['parity_block_offsets']:
            verification_ceiling();parity.append({'offset':offset,**verify_cache(brain,data[offset:offset+12],cache,indices[offset:offset+12])})
        brain.speech_readout.body_gated_calibrator.requires_grad_(False);brain.zero_grad(set_to_none=True)
        compact,compression=compress(brain,cache,mode,verification_ceiling)
        assert frozen_digest(brain)==initial
        cache_path=root/f'{name}-cache.pt';compact_path=root/f'{name}-compressed.pt'
        torch.save(cache,cache_path);torch.save(compact,compact_path)
        receipts[name]={'rows':len(data),'tokens':len(cache['labels']),'cache_seconds':arm_seconds,'parity_batches':parity,**compression,
            'cache_sha256':sha(cache_path),'compressed_sha256':sha(compact_path),'index_sha256':sha(index_path),
            'cache_tensor_bytes':sum(v.numel()*v.element_size() for v in cache.values()),'compressed_tensor_bytes':sum(v.numel()*v.element_size() for v in compact.values()),
            'cache_file_bytes':cache_path.stat().st_size,'compressed_file_bytes':compact_path.stat().st_size,
            'memory_rows':sum(bool(r['memories']) for r in data)}
        # A clean model load replays declared contiguous original-layout blocks.
        replay=load();assert frozen_digest(replay)==initial
        for offset in p['replay_block_offsets']:
            verification_ceiling();again=cache_rows(replay,data[offset:offset+12]);positions=torch.cat(indices[offset:offset+12])
            assert all(torch.equal(v,cache[k][positions]) for k,v in again.items()),(name,offset)
        assert frozen_digest(replay)==initial;del replay
        receipts[name]['clean_load_bitwise_replay_offsets']=p['replay_block_offsets']
        other_seconds+=time.perf_counter()-verify_start;ceiling()
        write(root/f'{name}-receipt.json',receipts[name]);print(json.dumps({'phase':'arm_complete','arm':name,'cache_seconds':arm_seconds,'tokens':len(cache['labels'])}),flush=True)
        del cache,compact,data
    identities();assert frozen_digest(brain)==initial;ceiling()
    result={'status':'passed','protocol_sha256':sha(PLAN),'preflight':preflight,'arms':receipts,
        'cache_seconds':cache_seconds,'verification_seconds':other_seconds,'total_seconds':time.perf_counter()-start,
        'model_parameter_digest':initial,'all_parameters_unchanged':True,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'cpu_threads':torch.get_num_threads(),'optimizer_steps':0,'free_generation_calls':0,
        'scope':'Full teacher-forced preparation; subset live/cache parity and clean-load replay; every token compressed/gradient-checked. No behavioral scoring or fitting.'}
    write(root/'receipt.json',result);write(OUT/'receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['arms','preflight']}),flush=True)
if __name__=='__main__':main()

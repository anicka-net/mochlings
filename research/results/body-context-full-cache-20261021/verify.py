"""Independent serialized artifact/label audit; no neural inference."""
import hashlib,json,time
from pathlib import Path
import torch
from transformers import AutoTokenizer

PLAN=Path('research/tasks/body-context-full-cache-20261021.json')
OUT=Path(__file__).parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def labels_equal(actual,expected):assert torch.equal(actual,expected),'Serialized response labels differ'
def main():
    start=time.perf_counter();p=json.loads(PLAN.read_text());root=Path(p['root'])
    r=json.loads((root/'receipt.json').read_text());assert r['status']=='passed' and r['protocol_sha256']==sha(PLAN)
    assert r['optimizer_steps']==r['free_generation_calls']==0 and r['all_parameters_unchanged']
    tokenizer=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True)
    ids=torch.load(p['parent'],map_location='cpu',weights_only=True)['speech_readout']['gated_token_ids'];arms={}
    for name in p['arms_order']:
        a=r['arms'][name]
        for suffix,key in [('cache.pt','cache_sha256'),('compressed.pt','compressed_sha256'),('index.json','index_sha256')]:assert sha(root/f'{name}-{suffix}')==a[key]
        cache=torch.load(root/f'{name}-cache.pt',map_location='cpu',weights_only=True)
        compact=torch.load(root/f'{name}-compressed.pt',map_location='cpu',weights_only=True)
        offsets=json.loads((root/f'{name}-index.json').read_text())
        rows=[json.loads(l) for l in Path(p[f'{name}_rows']).read_text().splitlines()]
        expected=[];expected_offsets=[0]
        for row in rows:
            expected+=tokenizer.encode(row['target'],add_special_tokens=False)+[tokenizer.eos_token_id];expected_offsets.append(len(expected))
        assert offsets==expected_offsets and len(rows)==12544 and len(expected)==58368
        labels_equal(cache['labels'],torch.tensor(expected))
        assert torch.equal(ids[compact['labels']],cache['labels'])
        assert compact['x'].shape==(58368,192) and compact['bank'].shape==(58368,49) and compact['outside'].shape==(58368,)
        for values in [cache,compact]:
            assert all(v.device.type=='cpu' and not v.requires_grad and len(v)==58368 for v in values.values())
            assert all(torch.isfinite(v).all() for v in values.values())
        assert [b['offset'] for b in a['parity_batches']]==p['parity_block_offsets']
        assert all(b['loss_and_gradients_match'] and b['gradient_tensor_count']==2 for b in a['parity_batches'])
        assert a['compressed_gradient_batches']==456
        assert a['clean_load_bitwise_replay_offsets']==p['replay_block_offsets']
        assert a['cache_tensor_bytes']==391532544 and a['compressed_tensor_bytes']==68640768
        bad=cache['labels'].clone();bad[0]+=1
        try:labels_equal(bad,torch.tensor(expected))
        except AssertionError:pass
        else:raise AssertionError('Corrupted serialized label accepted')
        arms[name]={'rows':len(rows),'tokens':len(expected),'parity_rows':sum(min(12,12544-i) for i in p['parity_block_offsets']),'parity_batches':len(a['parity_batches']),'compressed_gradient_batches':456,'clean_load_replay_rows':28,'serialized_label_tamper_rejected':True}
    for n,h in p['input_sha256'].items():assert sha(n)==h,n
    assert sha(p['reserved_path'])==p['reserved_sha256']
    result={'status':'passed','arms':arms,'all_frozen_identities_intact':True,'model_inference_calls':0,'seconds':time.perf_counter()-start,'receipt_sha256':sha(root/'receipt.json'),'verifier_sha256':sha(__file__)}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()

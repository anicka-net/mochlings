"""Independent static-inventory recount and decoded-transcript policy check."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from transformers import AutoTokenizer
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_dialogue import body_replies, equivalent
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation

PLAN = Path('research/tasks/body-context-curriculum-audit-20261020.json')
OUT = Path(__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def main():
    p = json.loads(PLAN.read_text()); inv = json.loads((OUT/'inventory.json').read_text())
    rec = json.loads((OUT/'validation.json').read_text())
    tok = AutoTokenizer.from_pretrained(p['ancestor'], local_files_only=True)
    sources = {n:json.loads(Path(n).read_text()) for n in p['sources']}
    lookup = defaultdict(set)
    for rows in sources.values():
        for row in rows: lookup[row['question']].add(row['kind'])
    root = Path(p['raw_root']); records = json.loads((root/'why-records.json').read_text())
    wanted = [(n,i) for n,rows in sources.items() for i,r in enumerate(rows) if r['kind']=='why']
    assert [(r['source'],r['index']) for r in records] == wanted

    def expected(row):
        ids = row['text_ids']; tail = tok.encode(f"Caretaker: {row['question']}\nMochi:", add_special_tokens=False)
        if ids[-len(tail):] != tail:
            return {'status':'current_question_unavailable','proposed_target':None}
        start = len(ids)-len(tail)
        text = tok.decode(ids[:start], clean_up_tokenization_spaces=False)
        result = {'history_tokens_actual':start,'history_tokens_metadata_matches':row['history_tokens']==start,
                  'history_depth':text.count('Caretaker:')}
        prev = row['previous_question']
        if not prev:
            return result|{'status':'missing_context' if start==0 else 'previous_metadata_missing',
                           'proposed_target':'Why what?' if start==0 else None}
        kinds = lookup.get(prev,set())
        if len(kinds)!=1:return result|{'status':'previous_kind_ambiguous','proposed_target':None}
        kind = next(iter(kinds)); result['previous_kind']=kind
        matches = list(re.finditer(r'Caretaker: (.*?)\nMochi:',text,re.DOTALL))
        matches = [m for m in matches if m.group(1)==prev]
        if not matches:return result|{'status':'previous_context_truncated','proposed_target':'Why what?'}
        reply = text[matches[-1].end():].strip();result['previous_reply']=reply
        if 'Caretaker:' in reply:return result|{'status':'intervening_question','proposed_target':None}
        possible = {'hungry':['Yes.','No.'],'sleepy':['Yes.','No.'],
                    'state':['I am hungry.','I am sleepy.','I am ready to play.'],
                    'need':['I want to eat.','I want to rest.','I want to play.']}
        if kind not in possible:return result|{'status':'non_body_antecedent','proposed_target':'Why what?'}
        if not any(equivalent(reply,t) for t in possible[kind]):
            return result|{'status':'unrecognized_body_reply','proposed_target':'Why what?'}
        body = BodyState.from_dict(row['observation']['body_state'])
        if not equivalent(reply,body_replies(body)[kind]):
            return result|{'status':'conflicts_with_current_body','proposed_target':'Why what?'}
        if kind=='hungry':target='Because I am hungry.' if body.hunger>=.35 else 'I am not hungry.'
        elif kind=='sleepy':target='Because I am sleepy.' if body.fatigue>=.85 else 'I am not sleepy.'
        else:target='Because I am sleepy.' if body.fatigue>=.85 else 'Because I am hungry.' if body.hunger>=.35 else 'Because I am curious.'
        return result|{'status':'aligned','proposed_target':target}

    def check(record):
        row = sources[record['source']][record['index']]
        for key in ('target','seed','question','previous_question'):assert record[key]==row[key]
        assert record['body']==row['observation']['body_state']
        ref=expected(row)
        assert {k:v for k,v in record.items() if k not in ('source','index','target','seed','question','previous_question','body')}==ref
    for r in records:check(r)
    template=next(r for r in records if r['status']=='aligned')
    for field in ('target','status','body','previous_reply','history_tokens_actual'):
        r=deepcopy(template)
        if field=='body':r[field]['energy']+=.01
        elif field=='history_tokens_actual':r[field]+=1
        else:r[field]+=' tampered'
        try:check(r)
        except AssertionError:pass
        else:raise AssertionError('Tampering accepted: '+field)
    assert inv['rows']==sum(map(len,sources.values()))
    assert inv['why_rows']==len(records)
    assert inv['why_status']==dict(Counter(r['status'] for r in records))
    changes=[r for r in records if r['proposed_target'] is not None and r['proposed_target']!=r['target']]
    assert changes==json.loads((root/'target-differences.json').read_text())
    assert inv['proposed_target_differences']==len(changes)
    assert inv['metadata_quarantine']==sum(r['proposed_target'] is None for r in records)
    assert inv['why_history_token_metadata_mismatches']==sum(r.get('history_tokens_metadata_matches') is False for r in records)
    joint=defaultdict(lambda:defaultdict(set))
    for r in records:
        b=r['body'];k=dump([r['question'],r['previous_question'],r['target'],b['hunger']>=.35,b['fatigue']>=.85,r['status']])
        joint[k]['ec'].add((b['energy'],b['curiosity']));joint[k]['hf'].add((b['hunger'],b['fatigue']))
        joint[k]['depth'].add(r.get('history_depth',-1))
    assert inv['joint_groups']==len(joint)
    for field,key in [('ec','joint_groups_with_single_ec_pair'),('hf','joint_groups_with_single_hf_pair'),('depth','joint_groups_with_single_history_depth')]:
        assert inv[key]==sum(len(v[field])==1 for v in joint.values())
    enc=SensoryEncoder(max_entities=8)
    for encoded,field in [(False,'raw_input_audit'),(True,'encoder_input_audit')]:
        groups=defaultdict(list)
        for name,rows in sources.items():
            for i,r in enumerate(rows):
                obs=r['observation']
                if encoded:
                    batch=enc.encode([Observation.from_dict(obs)])
                    obs={n:getattr(batch,n).tolist() for n in ('body_vector','shape_ids','color_ids','spatial_features','entity_mask','working_vector','caretaker_vector','caretaker_mask')}
                value={k:r[k] for k in ('memories','text_ids','question','previous_question')};value['observation']=obs
                groups[hashlib.sha256(dump(value).encode()).hexdigest()].append({'source':name,'index':i,'target':r['target']})
        assert inv[field]['unique_inputs']==len(groups)
        assert inv[field]['rows']==inv['rows']
        assert inv[field]['duplicate_occurrences']==inv['rows']-len(groups)
        conflicts=[{'input_sha256':key,'records':rs} for key,rs in groups.items() if len({r['target'] for r in rs})>1]
        assert inv[field]['conflicting_groups']==conflicts
    for name,digest in p['input_sha256'].items():assert sha(name)==digest,name
    assert sha(p['protected_reserved']['path'])==p['protected_reserved']['sha256']
    assert rec['protocol_sha256']==inv['protocol_sha256']==sha(PLAN)
    for key,path in [('inventory_sha256',OUT/'inventory.json'),('why_records_sha256',root/'why-records.json'),('target_differences_sha256',root/'target-differences.json')]:
        assert rec[key]==sha(path)
    assert rec['model_calls']==rec['training_steps']==0
    assert rec['controls']=={'authored_policy_controls':7,'input_tamper_controls':2}
    (OUT/'independent-validation.json').write_text(json.dumps({'rows':inv['rows'],'why_rows':len(records),
        'source_and_reserved_hashes_match':True,'inventory_sha256':sha(OUT/'inventory.json'),
        'tamper_rejections':5,'decoded_transcript_reconstruction_matches':True,'model_calls':0,'training_steps':0},indent=2)+'\n')
    print('PASS: independent full recount, decoded transcript policy, feature keys, receipts and five tamper rejections.')


if __name__=='__main__':main()

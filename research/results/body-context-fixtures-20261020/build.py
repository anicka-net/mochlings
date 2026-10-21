"""Real reset-world body fixtures plus outcome-independent cache-pilot selection."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from transformers import AutoTokenizer
from mochi.core.entities import ColorType, ShapeType
from mochi.core.physiology import BodyState
from mochi.experiments.terrarium_language_coverage import question_span
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat

PLAN=Path('research/tasks/body-context-fixtures-20261020.json')
OUT=Path(__file__).parent
sys.path.insert(0,str(Path('research/results/body-context-curriculum-audit-20261020').resolve()))
from policy_v2 import target


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()


def frame(seed,body):
    h=TerrariumHabitat(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,seed=seed)
    h.reset(seed);rng=random.Random(seed)
    for key in sorted(h.entities):
        h.entities[key].shape=rng.choice(list(ShapeType));h.entities[key].color=rng.choice(list(ColorType))
    h.body_state=BodyState(**body)
    return {'seed':seed,'world':h.to_dict(),'observation':h.get_observation().to_dict()}


def numerical(observation,encoder):
    b=encoder.encode([Observation.from_dict(observation)])
    return {k:getattr(b,k).tolist() for k in ('body_vector','shape_ids','color_ids','spatial_features','entity_mask','working_vector','caretaker_vector','caretaker_mask')}


def checks(observation,encoder):
    expected=numerical(observation,encoder)
    for mode in ('hidden_labels','ids','source_order'):
        data=deepcopy(observation)
        if mode=='source_order':data['perceived_entities'].reverse()
        if mode=='hidden_labels':
            for e in data['perceived_entities']:
                e['entity_type']='toy' if e['entity_type']!='toy' else 'food'
                for field in ('is_edible','is_movable','is_inspectable'):e[field]=not e[field]
        if mode=='ids':
            mapping={e['id']:'renamed_'+str(i) for i,e in enumerate(data['perceived_entities'])}
            for e in data['perceived_entities']:e['id']=mapping[e['id']]
            data['attended_target_id']=mapping.get(data['attended_target_id'],data['attended_target_id'])
            for key in ('pointed_entity_id','held_entity_id'):
                data['caretaker'][key]=mapping.get(data['caretaker'][key],data['caretaker'][key])
        assert numerical(data,encoder)==expected,mode
    changed=deepcopy(observation);changed['perceived_entities'][0]['color']=next(x.value for x in ColorType if x.value!=changed['perceived_entities'][0]['color'])
    assert numerical(changed,encoder)!=expected,'Observable positive control must change the encoder'
    return expected


def main():
    p=json.loads(PLAN.read_text());root=Path(p['root']);assert not root.exists(),'Preserve previous fixtures'
    for n,h in p['input_sha256'].items():assert sha(n)==h,n
    assert sha(p['reserved_path'])==p['reserved_sha256']
    root.mkdir();torch.set_num_threads(2);started=time.perf_counter()
    recipes=[json.loads(l) for l in Path(p['recipes']).read_text().splitlines()];assert len(recipes)==12544
    sources={n:json.loads(Path(n).read_text()) for n in p['source_rows']}
    tok=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True);encoder=SensoryEncoder()
    frames={};encodings={};rows=[];controls=[];seen={};repairs=0
    for index,recipe in enumerate(recipes):
        assert time.perf_counter()-started<p['build_wall_seconds']
        key=digest([recipe['seed'],recipe['body']])
        if key not in frames:
            f=frame(recipe['seed'],recipe['body']);assert f==frame(recipe['seed'],recipe['body'])
            frames[key]=f;encodings[key]=checks(f['observation'],encoder)
        obs=frames[key]['observation']
        assert obs['body_state']==recipe['body'] and obs['tick']==0
        assert target(obs['body_state'],recipe['previous_kind'],recipe['previous_reply'],recipe['previous_kind'] is not None)==recipe['target']
        row={'seed':recipe['seed'],'kind':'why','question':recipe['question'],
             'previous_question':recipe['previous_question'],'observation':obs,'memories':[],
             'text_ids':recipe['text_ids'],'text':tok.decode(recipe['text_ids'],clean_up_tokenization_spaces=False),
             'history_tokens':recipe['history_tokens'],'target':recipe['target'],
             'recipe_index':index,'frame_key':key,'history_mode':recipe['history_mode'],
             'antecedent':recipe['alignment'],'previous_kind':recipe['previous_kind']}
        assert question_span(row,tok)[0]==row['history_tokens']
        fingerprint=digest([encodings[key],row['text_ids'],row['question'],row['previous_question']])
        assert fingerprint not in seen,'Duplicate actual numerical/context input'
        seen[fingerprint]=row['target'];rows.append(row)
        ref=recipe['repeat_control'];old=sources[ref['source']][ref['index']]
        control=deepcopy(old);control['source_ref']=ref;control['recipe_index']=index
        actual=question_span(control,tok)[0];repairs+=actual!=control['history_tokens']
        control['source_history_tokens']=control['history_tokens'];control['history_tokens']=actual
        assert control['target']==row['target']
        for name,threshold in [('hunger',.35),('fatigue',.85)]:
            assert (control['observation']['body_state'][name]>=threshold)==(obs['body_state'][name]>=threshold)
        controls.append(control)
    assert len(frames)==128 and len(seen)==12544
    nonbody=defaultdict(set)
    for key,f in frames.items():nonbody[f['seed']].add(digest({k:v for k,v in encodings[key].items() if k!='body_vector'}))
    assert all(len(v)==1 for v in nonbody.values()) and len(set.union(*nonbody.values()))==2
    groups=defaultdict(list);cold=defaultdict(list)
    for i,r in enumerate(rows):
        b=r['observation']['body_state'];hf=(b['hunger']>=.35,b['fatigue']>=.85)
        if r['antecedent']=='missing':cold[hf+(b['energy'],b['curiosity'])].append(i)
        else:groups[(r['previous_kind'],*hf,r['antecedent'],r['history_mode'])].append(i)
    def choose(key,candidates):
        return min(candidates,key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{key}:{i}".encode()).hexdigest())
    selected=[choose(k,groups[k]) for k in sorted(groups)]+[choose(k,cold[k]) for k in sorted(cold)]
    assert len(groups)==96 and len(cold)==16 and len(set(selected))==112
    pilot=[rows[i] for i in selected]
    assert {r['seed'] for r in pilot}==set(p['world_seeds'])
    for field in ('energy','curiosity'):assert len({r['observation']['body_state'][field] for r in pilot})==2
    assert len({r['question'] for r in pilot})==2
    for kind in ('hungry','sleepy','state','need'):
        assert len({r['previous_question'] for r in pilot if r['previous_kind']==kind})==2
    for name,data in [('frames.json',frames),('pilot-candidate.json',pilot),('pilot-control.json',[controls[i] for i in selected]),('selection.json',selected)]:
        (root/name).write_text(json.dumps(data,indent=2)+'\n')
    for name,data in [('candidate-rows.jsonl',rows),('control-rows.jsonl',controls)]:
        with (root/name).open('x') as f:
            for row in data:f.write(json.dumps(row)+'\n')
    manifest={'protocol_sha256':sha(PLAN),'files':{x.name:sha(x) for x in root.iterdir() if x.is_file()}}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    receipt={'physical_initial_conditions':len(frames),'candidate_rows':len(rows),'repeat_rows':len(controls),
             'distinct_actual_candidate_inputs':len(seen),'distinct_nonbody_frames':2,
             'encoder_invariance_cases':len(frames)*3,'observable_positive_controls':len(frames),
             'deterministic_frame_replays':len(frames),'new_control_metadata_annotations_repaired':repairs,
             'pilot_candidate_rows':len(pilot),'pilot_matched_control_rows':len(pilot),
             'selection':selected,'pilot_antecedents':dict(Counter(r['antecedent'] for r in pilot)),
             'pilot_source_memory_rows':sum(bool(controls[i]['memories']) for i in selected),
             'seconds':time.perf_counter()-started,'manifest_sha256':sha(root/'manifest.json'),
             'model_calls':0,'training_steps':0,'scope':'Deterministic lab initial conditions and authored histories, not executed conversations.'}
    for n,h in p['input_sha256'].items():assert sha(n)==h,n
    assert sha(p['reserved_path'])==p['reserved_sha256']
    (OUT/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()

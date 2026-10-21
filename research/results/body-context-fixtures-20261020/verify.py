"""Model-free recount/reconstruction separate from the fixture writer."""
import hashlib,json,random,time
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch
from transformers import AutoTokenizer
from mochi.core.entities import ColorType,ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation
from mochi.experiments.terrarium_language_coverage import question_span
from mochi.terrarium.habitat import TerrariumHabitat

OUT=Path(__file__).parent
PLAN=Path('research/tasks/body-context-fixtures-20261020.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dumps(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def reject(fn):
    try:fn()
    except (AssertionError,KeyError):return
    raise AssertionError('Tampered fixture was accepted')
def check_row(row,recipe,frames,tok):
    for k in ('seed','target','text_ids','history_tokens','question','previous_question'):
        assert row[k]==recipe[k],k
    assert row['antecedent']==recipe['alignment']
    assert row['observation']==frames[row['frame_key']]['observation']
    assert row['observation']['body_state']==recipe['body']
    assert row['memories']==[]
    assert question_span(row,tok)[0]==row['history_tokens']

def main():
    started=time.perf_counter();torch.set_num_threads(2)
    p=json.loads(PLAN.read_text());root=Path(p['root']);manifest=json.loads((root/'manifest.json').read_text())
    assert sha(PLAN)==manifest['protocol_sha256']
    for n,h in manifest['files'].items():assert sha(root/n)==h
    recipes=[json.loads(l) for l in Path(p['recipes']).read_text().splitlines()]
    rows=[json.loads(l) for l in (root/'candidate-rows.jsonl').read_text().splitlines()]
    controls=[json.loads(l) for l in (root/'control-rows.jsonl').read_text().splitlines()]
    frames=json.loads((root/'frames.json').read_text());assert len(frames)==128
    tok=AutoTokenizer.from_pretrained(p['ancestor'],local_files_only=True);enc=SensoryEncoder();keys=set()
    for f in frames.values():
        habitat=TerrariumHabitat(profile='layered_habitat',seed=f['seed']);habitat.reset(f['seed'])
        rng=random.Random(f['seed'])
        for eid in sorted(habitat.entities):
            habitat.entities[eid].shape=rng.choice(list(ShapeType));habitat.entities[eid].color=rng.choice(list(ColorType))
        habitat.body_state=BodyState.from_dict(f['observation']['body_state'])
        assert habitat.to_dict()==f['world'] and habitat.get_observation().to_dict()==f['observation']
    sources={n:json.loads(Path(n).read_text()) for n in p['source_rows']}
    assert len(rows)==len(controls)==len(recipes)==12544
    for i,(row,recipe,control) in enumerate(zip(rows,recipes,controls,strict=True)):
        check_row(row,recipe,frames,tok);assert row['recipe_index']==control['recipe_index']==i
        batch=enc.encode([Observation.from_dict(row['observation'])])
        numeric={k:getattr(batch,k).tolist() for k in ('body_vector','shape_ids','color_ids','spatial_features','entity_mask','working_vector','caretaker_vector','caretaker_mask')}
        key=hashlib.sha256(dumps([numeric,row['text_ids'],row['question'],row['previous_question']]).encode()).hexdigest()
        assert key not in keys;keys.add(key)
        ref=recipe['repeat_control'];original=sources[ref['source']][ref['index']]
        assert {k:v for k,v in control.items() if k not in ('source_ref','recipe_index','source_history_tokens','history_tokens')}=={k:v for k,v in original.items() if k!='history_tokens'}
        assert control['source_history_tokens']==original['history_tokens'] and control['history_tokens']==question_span(control,tok)[0]
        assert control['target']==row['target']
    selection=json.loads((root/'selection.json').read_text());groups={}
    for i,r in enumerate(rows):
        b=r['observation']['body_state'];hf=(b['hunger']>=.35,b['fatigue']>=.85)
        key=(r['previous_kind'],*hf,r['antecedent'],r['history_mode']) if r['antecedent']!='missing' else hf+(b['energy'],b['curiosity'])
        groups.setdefault(('cold' if r['antecedent']=='missing' else 'warm',key),[]).append(i)
    expected={min(v,key=lambda i:hashlib.sha256(f"{p['selection_seed']}:{k[1]}:{i}".encode()).hexdigest()) for k,v in groups.items()}
    assert len(expected)==112 and set(selection)==expected
    for name,data in [('candidate',rows),('control',controls)]:assert json.loads((root/f'pilot-{name}.json').read_text())==[data[i] for i in selection]
    for field,value in [('target','bogus'),('history_tokens',-1),('text_ids',[])]:
        bad=deepcopy(rows[0]);bad[field]=value;reject(lambda:check_row(bad,recipes[0],frames,tok))
    for n,h in p['input_sha256'].items():assert sha(n)==h
    assert sha(p['reserved_path'])==p['reserved_sha256']
    receipt={'verified':True,'rows_per_arm':len(rows),'frames_reconstructed':len(frames),'distinct_numeric_context_inputs':len(keys),'pilot_rows_per_arm':len(selection),'antecedents':dict(Counter(r['antecedent'] for r in rows)),'tamper_rejections':3,'seconds':time.perf_counter()-started,'manifest_sha256':sha(root/'manifest.json'),'verifier_sha256':sha(__file__),'model_calls':0,'training_steps':0}
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()

from pathlib import Path
from copy import deepcopy
from collections import Counter
import json, hashlib
from unittest.mock import patch
import torch
from mochi.terrarium.session import TerrariumSession
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.experiments.terrarium_dialogue import PHRASES,make_episodes
from mochi.experiments.terrarium_dialogue_broader import scoped_phrases
old=json.loads(Path('research/tasks/cold-wording-replay-20261019.json').read_text())
training=json.loads(Path(old['training_plan']).read_text())
seeds=list(range(94000,94024))
rows=[r for name in old['training_rows'] for r in json.loads(Path(name).read_text())]
assert not set(seeds)&{r['seed'] for r in rows}
assert not set(seeds)&{ep['seed'] for ep in json.loads(Path(old['fixture']).read_text())}
root=Path('runs/familiar-exchanges-inputs-20261019')
root.mkdir(exist_ok=False)
phrases=deepcopy(PHRASES)
phrases['development']=training['development_phrases']
torch.set_num_threads(2)
session=TerrariumSession(checkpoint_path=training['parent'],habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,device='cpu')
with scoped_phrases(phrases):
    fixture=make_episodes(session,seeds,'development')
assert len(fixture)==24 and Counter(ep['family'] for ep in fixture)=={'body':8,'experience':8,'clarification':8}
path=root/'development.json'
path.write_text(json.dumps(fixture,indent=2)+'\n')
selected=deepcopy(old['selection_counts'])
selected['see']=json.loads(Path('research/tasks/description-specificity-20261019.json').read_text())['specific_selection']
p={k:old[k] for k in ['training_plan','ancestor','heads','reserved_path','reserved_sha256','context_max_tokens','threads','temperature','max_new_tokens','environment','training_rows']}
p.update({'consumed_fixture':old['fixture'],'fresh_fixture':str(path),'fresh_seeds':seeds,'selected':selected,
 'archives':{'starting':'runs/action-history-coverage-20261019/baseline/fresh-transcripts.json','coverage':'runs/action-history-coverage-20261019/coverage/fresh-transcripts.json'},
 'wall_seconds':600,'schedule':{'prior_parsed_controls':480,'fresh':720,'clean_repeats':90,'total':1290},
 'scope':'First all480 consumed92000 complete-exchange original controls must reproduce archived parsed outputs/grades BEFORE any fresh score. Historical raw/token IDs unavailable for these warm controls. Then24 new physical seeds94000..94023, three wording conditions (original22consumed unfamiliar questions, familiar rank1/rank2 by training frequency; see uses both previously frozen shape/color questions). Seedset absent from five current training-row sources and consumed92000; no assertion of unfamiliar wording. Rank2 see success was observed on consumed16cases before this new protocol; both ranks retained, no per-case selection. Complete5-turn exchanges with actual model-generated replies retained in history; updated previous-question feature. Prescribed physical outcomes and stored retrievals, not autonomous new world trajectories. All conditions share exact physical snapshots/authored targets. Fixture construction precedes speech scoring and is hash frozen. Both heads frozen, greedy CPU2 max16/context128,600s total, no retries/new fitting. Repeat first3fresh episodes eachcondition/head from clean loads =90 exact raw/token/input/hash repeats. Independent reconstruction of append-by-append rolling context, raw parsing/grading, schedule, hashes, unique inputs,5tamper controls, paired turn/exchange gains/losses. Positive/negative grader controls. No new model/runtime/default/MCP/visual/service/GPU/paid/dependency/promotion/publication changes. No training, gate relaxation or reserved/unscored evaluation;22000 hashonly and86000/87000 untouched. New physical-seed transfer under familiar questions is not unfamiliar-conversation acceptance or live whole-episode care. Why warm targets remain authored fixture labels rather than cold Whywhat.'})
paths=set(Path('mochi').rglob('*.py'))|{Path('tests/test_familiar_exchanges.py'),Path('research/results/familiar-exchanges-20261019/verify.py'),Path(p['training_plan']),Path('research/tasks/cold-wording-replay-20261019.json'),Path('research/tasks/description-specificity-20261019.json'),Path(p['fresh_fixture']),Path(p['consumed_fixture'])}|{Path(s) for s in list(p['heads'].values())+list(p['archives'].values())+p['training_rows']}
paths.add(Path('research/results/familiar-exchanges-20261019/prepare.py'))
p['input_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
Path('research/tasks/familiar-exchanges-20261019.json').write_text(json.dumps(p,indent=2)+'\n')
print('Prepared24unscored fresh physical fixtures;',len(paths),'input hashes')

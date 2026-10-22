import json,time,collections
from pathlib import Path
from mochi.terrarium.population_session import PopulationSession
s=PopulationSession(seed=42,count=2,habitat_profile='layered_habitat')
metrics={a.id:{'meals':0,'peer_proposals':collections.Counter(),'minimum_energy':1.,'first_zero_tick':None,'sleep_ticks':0} for a in s.actors}
samples=[]
start=time.perf_counter()
for tick in range(1,1501):
 s.step()
 for a in s.actors:
  m=metrics[a.id]; audit=s.runtime.last_step_audits[a.id];m['meals']+=audit['outcome']['nutrition_gained']>0
  m['minimum_energy']=min(m['minimum_energy'],a.state.body_state.energy)
  if a.state.body_state.energy<=0 and m['first_zero_tick'] is None:m['first_zero_tick']=tick
  if audit['proposed_action'].get('target_id') in {x.id for x in s.actors if x.id!=a.id}:m['peer_proposals'][audit['proposed_action']['verb']]+=1
  m['sleep_ticks']+=a.state.is_sleeping
 if tick % 50 == 0:
  samples.append({"tick":tick,"actors":{a.id:{"position":vars(a.state.position),"body":a.state.body_state.to_dict(),"proposed":s.runtime.last_step_audits[a.id]["proposed_action"],"executed":s.runtime.last_step_audits[a.id]["executed_action"]} for a in s.actors}})
 if tick in (100,500,1000,1500):print(json.dumps({'tick':tick,'metrics':metrics}),flush=True)
for a in s.actors:
 metrics[a.id]['end_body']=a.state.body_state.to_dict();metrics[a.id]['memory_count']=len(a.cognition.memory_bank)
result={'seed':42,'scenario':'prepared two-founder layered habitat, real CPU controllers, no caretaker commands','ticks':1500,'simulation_seconds':s.habitat.sim_clock,'elapsed_seconds':time.perf_counter()-start,'actors':metrics,'samples':samples}
Path('/tmp/mochi-play-loop-20261022/long-play.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

import json,platform,resource,statistics,time
from pathlib import Path
from mochi.terrarium.population_session import PopulationSession
s=PopulationSession(seed=42,count=2,habitat_profile='layered_habitat',family_demo=True)
for _ in range(2):s.step()
assert s.dispatch_command({'command':'pair_mochlings','parent_a':'mochi-1','parent_b':'mochi-2'})['status']=='ok'
for _ in range(20):s.step()
assert len(s.actors)==3 and s.actors[-1].cognition.action_event_seq==0
stats={a.id:{'latencies_ms':[],'meals':0,'minimum_energy':1.} for a in s.actors}
start=time.perf_counter()
for _ in range(100):
 s.step()
 for a in s.actors:
  row=stats[a.id];row['latencies_ms'].append(a.cognition.last_decision_latency_ms)
  row['meals']+=s.runtime.last_step_audits[a.id]['outcome']['nutrition_gained']>0
  row['minimum_energy']=min(row['minimum_energy'],a.state.body_state.energy)
elapsed=time.perf_counter()-start
for a in s.actors:
 row=stats[a.id];values=row.pop('latencies_ms');row['p50_decision_ms']=statistics.median(values);row['p95_decision_ms']=sorted(values)[94];row['memory_count']=len(a.cognition.memory_bank);row['end_body']=a.state.body_state.to_dict()
cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
out={'scenario':'explicit prepared family_demo=True; actual CPU controllers, no caretaker commands after pairing','seed':42,'profile':'layered_habitat','python':platform.python_version(),'machine':platform.machine(),'cpu':cpu,'threads':2,'active_creatures':3,'measured_steps':100,'simulation_seconds':40,'elapsed_seconds':elapsed,'decisions_per_second_per_creature':100/elapsed,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'actors':stats,'unattended_care_certified':False}
result_path=Path('/tmp/mochi-family-20261022/family-benchmark.json');result_path.parent.mkdir(parents=True,exist_ok=True);result_path.write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

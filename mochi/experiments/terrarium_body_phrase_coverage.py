"""Read-only audit of known question × near-boundary body coverage."""
import json
from collections import Counter
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import PHRASES
from mochi.experiments.terrarium_repair import write_json

PLAN=Path('research/tasks/body-phrase-coverage-20261015.json')
ROOT=Path('runs/body-phrase-coverage-20261015')


def main():
    p=json.loads(PLAN.read_text())
    for f,h in p['input_sha256'].items():assert sha256_file(Path(f))==h,f
    ROOT.mkdir(exist_ok=False)
    data=[r for name in ['rehearsal','contrast'] for r in json.loads((Path(p['source_root'])/f'{name}-rows.json').read_text())]
    results={};missing=0;total=0
    for kind in ['hungry','sleepy','state','need']:
        rows=[r for r in data if r['kind']==kind];questions=sorted({r['question'] for r in rows});records=[]
        for q in questions:
            subset=[r for r in rows if r['question']==q];cells=Counter();quadrants=Counter()
            for r in subset:
                b=r['observation']['body_state'];h,f=b['hunger'],b['fatigue']
                quadrants[f'H{int(h>=.35)}F{int(f>=.85)}']+=1
                for hi,hv in enumerate([.34,.36]):
                    for fi,fv in enumerate([.84,.86]):
                        if abs(h-hv)<1e-6 and abs(f-fv)<1e-6:cells[f'H{hi}F{fi}']+=1
            canonical=q in PHRASES['train'][kind]
            complete=len(cells)==4
            if not canonical:total+=1;missing+=not complete
            records.append({'question':q,'rows':len(subset),'canonical':canonical,'drive_quadrants':dict(quadrants),'near_boundary_cells':dict(cells),'all_four_near_cells':complete})
        results[kind]={'questions':len(questions),'records':records}
    ratio=missing/total if total else 0
    write_json(ROOT/'results.json',{'by_kind':results,'noncanonical_questions':total,'noncanonical_missing_near_cell':missing,'missing_fraction':ratio,'factorial_curriculum_feasibility_gate':ratio>=.5,'protocol_sha256':sha256_file(PLAN),'scope':p['scope']})
    print('noncanonical',total,'missing',missing,'ratio',ratio,'gate',ratio>=.5,flush=True)

if __name__=='__main__':main()

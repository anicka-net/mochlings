import json,os,signal,time
from pathlib import Path
pid=3628821
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ')
assert b'mochi.experiments.terrarium_live_attention train --arm readout' in cmd
receipt=Path('/home/anicka/playground/mochlings/runs/live-attention-20261015-v2/cpu-scheduling-receipt.json')
d={'pid':pid,'purpose':'Brief own-CPU-job pause to prioritize attention within unchanged one-hour wall caps; no optimizer/data/model changes.','pause_started_unix':time.time(),'maximum_pause_seconds':600}
receipt.write_text(json.dumps(d,indent=2)+'\n')
try:
    os.kill(pid,signal.SIGSTOP)
    for _ in range(10):time.sleep(60)
finally:
    os.kill(pid,signal.SIGCONT)
    d['resumed_unix']=time.time();receipt.write_text(json.dumps(d,indent=2)+'\n')
    print('Readout CPU pilot resumed.',flush=True)

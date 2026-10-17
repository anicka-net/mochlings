"""Supply omitted legacy benchmark metadata before the first fresh score."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_why_history_coverage as ex

p=Path('research/tasks/why-history-score-adapter-20261017.json')
a=json.loads(p.read_text());root=ex.ROOT
assert sha256_file(ex.PLAN)==a['protocol_sha256']
assert sha256_file(root/'scoring-entry.json')==a['failed_entry_sha256']
assert not any(root.rglob('fresh-transcripts.json'))
source=Path(a['source']);assert sha256_file(source)==a['source_sha256']
target=root/'schedule.json'
assert not target.exists()
target.symlink_to(source.resolve())
assert sha256_file(target)==a['source_sha256']
(root/'score-adapter-entry.json').write_text(json.dumps({'amendment_sha256':sha256_file(p),
    'adapter_sha256':sha256_file(Path(__file__)),'original_entry_preserved':True,
    'unchanged_benchmark_schedule_linked':True,'no_fresh_transcripts_before_adapter':True},indent=2)+'\n')
with patch.object(sys,'argv',['why_history_coverage','score']):ex.main()

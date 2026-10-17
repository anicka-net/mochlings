"""Recount fixed exploratory dialogue gates; no tuning or model selection."""
import json
from pathlib import Path
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import equivalent, metrics
from mochi.experiments import terrarium_why_history_coverage as ex


def main():
    p = json.loads(ex.PLAN.read_text())
    assert all(json.loads((ex.ROOT/arm/'final-gate.json').read_text())['passed'] for arm in ['control','novel'])
    summary, transcripts = {}, {}
    for arm in ['baseline', 'control', 'novel']:
        root = ex.ROOT/arm
        receipt = json.loads((root/'results.json').read_text())
        counts, transcripts[arm] = {}, {}
        for scope in ['fresh', 'original', 'cold']:
            eps = json.loads((root/f'{scope}-transcripts.json').read_text())
            turns = [t for e in eps for t in e['turns']]
            assert all(t['correct'] == equivalent(t['generated'], t['target']) for t in turns)
            measured = metrics(eps)
            assert all(measured[k] == receipt[scope][k] for k in ['turn_rate', 'episode_rate', 'by_kind'])
            counts[scope] = {'correct': sum(t['correct'] for t in turns), 'total': len(turns),
                'complete': sum(all(t['correct'] for t in e['turns']) for e in eps),
                'episodes': len(eps), 'by_kind': measured['by_kind']}
            transcripts[arm][scope] = turns
        warm = json.loads((root/'warm-transcripts.json').read_text())
        assert len(warm) == 48
        assert all(t['correct'] == equivalent(t['generated'], 'Hi!') for t in warm)
        assert sum(t['correct'] for t in warm) == receipt['warm_hi_correct']
        f, o, c = (counts[k] for k in ['fresh', 'original', 'cold'])
        assert (f['total'], f['episodes'], c['total'], o['total'], o['episodes']) == (240, 48, 240, 120, 24)
        gates = {'fresh_turns': f['correct'] >= 216, 'complete_episodes': f['complete'] >= 39,
            'fresh_per_kind': all(v >= (p['criteria']['greeting_rate'] if k == 'greeting' else p['criteria']['every_other_kind']) for k,v in f['by_kind'].items()),
            'original_turns': o['correct'] == 120, 'original_episodes': o['complete'] == 24,
            'warm_hi': receipt['warm_hi_correct'] == 48, 'cold_turns': c['correct'] >= 216,
            'cold_per_kind': all(v >= .8 for v in c['by_kind'].values())}
        assert receipt['reserved_evaluated'] is False
        summary[arm] = {**counts, 'warm_hi_correct': receipt['warm_hi_correct'],
                        'gates': gates, 'all_dialogue_gates_pass': all(gates.values())}
    paired = {}
    for arm in ['control','novel']:
        paired[arm] = {}
        for scope in ['fresh','original','cold']:
            left,right = transcripts['baseline'][scope],transcripts[arm][scope]
            assert all(a['question']==b['question'] and a['target']==b['target'] for a,b in zip(left,right,strict=True))
            paired[arm][scope] = {'rescues':sum(not a['correct'] and b['correct'] for a,b in zip(left,right,strict=True)),
                                  'harms':sum(a['correct'] and not b['correct'] for a,b in zip(left,right,strict=True))}
    assert sha256_file(Path(p['reserved_path'])) == p['reserved_sha256']
    result = {'arms': summary, 'paired_endpoint_changes': paired,
        'scope': 'Exploratory new fixture, endpoint pairing with potentially different generated history; not matched-prefix causality or formal confirmation.',
        'reserved_hash_unchanged': True, 'no_promotion_or_export': True}
    Path(__file__).with_name('dialogue-summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

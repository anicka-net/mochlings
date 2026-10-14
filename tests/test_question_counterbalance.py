from collections import Counter
from mochi.experiments.terrarium_question_counterbalance import assignments,profile


def test_rotations_cross_positions_without_changing_world_question_counts():
    records = []
    for world in range(64):
        for i in range(12):
            records.append({'seed':50000+world,'kind':'state','question':f'Question {i}',
                'prefix_index':i//2,'prior_style':'native' if i%2==0 else 'rephrased','fixed':False})
        records.append({'seed':50000+world,'kind':'greeting','question':'Hi!',
            'prefix_index':5,'prior_style':'rephrased','fixed':True})
    assigned = assignments(records,20261014)
    assert assigned == assignments(records,20261014)
    assert Counter((r['seed'],r['kind'],r['question']) for r in records) == Counter((r['seed'],r['kind'],q) for r,q in zip(records,assigned,strict=True))
    assert all(q == r['question'] for r,q in zip(records,assigned,strict=True) if r['fixed'])
    before = [r for r in profile(records,[r['question'] for r in records]) if r['kind']=='state']
    after = [r for r in profile(records,assigned) if r['kind']=='state']
    assert all(len(r['prefix_indices'])==1 and len(r['source_prior_styles'])==1 for r in before)
    assert all(r['prefix_indices']==list(range(6)) and len(r['source_prior_styles'])==2 for r in after)

import pytest
from mochi.experiments.terrarium_recent_history import last_pair


def test_retains_exact_immediate_pair_without_mutating_source():
    ep={'seed':7,'turns':[{'question':str(i)} for i in range(4)]}
    original=list(ep['turns'])
    for i in range(4):
        replies=[f'r{j}' for j in range(i)]
        e,index,p=last_pair(ep,i,replies)
        assert e['turns'][-1]==ep['turns'][i] and e['seed']==7
        assert index==min(i,1) and p==replies[max(0,i-1):]
        if i:assert e['turns'][0]==ep['turns'][i-1]
    assert ep['turns']==original
    with pytest.raises(ValueError):last_pair(ep,2,[])
    with pytest.raises(IndexError):last_pair(ep,4,['r']*4)

import pytest
from mochi.experiments.terrarium_why_coverage import match_prefixes


def test_matches_joint_group_with_deterministic_reuse_and_rejects_missing_group():
    def row(seed,kind,target,kept):return {'seed':seed,'prefix_index':1,'previous_kind':kind,'why_target':target,'included':kept}
    records=[row(1,'a','x',True),row(2,'b','y',True),row(3,'a','x',False),row(4,'a','x',False),row(5,'b','y',False)]
    pairs=match_prefixes(records,7)
    assert pairs==match_prefixes(list(reversed(records)),7)
    assert len(pairs)==3
    for missing,eligible in pairs:
        assert not missing['included'] and eligible['included']
        assert (missing['previous_kind'],missing['why_target'])==(eligible['previous_kind'],eligible['why_target'])
    with pytest.raises(ValueError):match_prefixes([row(1,'a','x',False)],7)

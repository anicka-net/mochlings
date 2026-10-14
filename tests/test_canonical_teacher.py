import pytest
from mochi.experiments.terrarium_canonical_teacher import rewrite_segments,selected_indices


def test_exact_longest_query_replacement_preserves_unknown_fragments():
    actual=[8,1,2,3,9,1,2,7]
    result,count=rewrite_segments(actual,{(1,2):[4],(1,2,3):[5,6]})
    assert result==[8,5,6,9,4,7] and count==2
    assert actual==[8,1,2,3,9,1,2,7]
    with pytest.raises(ValueError):rewrite_segments(actual,{():[]})
    rows=[{'question':'q','kind':'a','target':'x'},{'question':'q','kind':'a','target':'x'},{'question':'r','kind':'a','target':'y'},{'question':'s','kind':'b','target':'z'}]
    assert selected_indices(rows,3)==[0,2,3]

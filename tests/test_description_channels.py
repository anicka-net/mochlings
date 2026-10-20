import pytest
from mochi.experiments.terrarium_description_channels import channel_questions


def test_channel_assignment_keeps_text_and_numerical_question_distinct():
    phrases=[['first',22],['second',7]]
    assert channel_questions('original',phrases,'original')==('original','original')
    assert channel_questions('original',phrases,'joint2')==('second','second')
    assert channel_questions('original',phrases,'text1')==('first','original')
    assert channel_questions('original',phrases,'features2')==('original','second')
    with pytest.raises(ValueError):channel_questions('original',phrases,'unknown1')

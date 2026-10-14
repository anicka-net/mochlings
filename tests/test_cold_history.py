from mochi.experiments.terrarium_cold_history import cold_row


def test_cold_counterfactual_preserves_physical_evidence_and_changes_only_why_target():
    observation=object();memories=[object()]
    row={'question':'Why?','previous_question':'Are you hungry?','text':'old','text_ids':[1,2,3],
         'kind':'why','target':'Because I am hungry.','observation':observation,'memories':memories}
    result=cold_row(row,[7,8])
    assert result['text_ids']==[7,8] and result['previous_question']=='' and result['target']=='Why what?'
    assert result['observation'] is observation and result['memories'] is memories
    assert row['previous_question']=='Are you hungry?' and row['target']=='Because I am hungry.'
    assert cold_row({**row,'kind':'happened','target':'It worked.'},[7,8])['target']=='It worked.'

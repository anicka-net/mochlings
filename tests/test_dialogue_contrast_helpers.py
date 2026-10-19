"""Focused pytest suite for contrastive experiment data helpers."""

import random
import pytest
from mochi.experiments.dialogue_contrast_helpers import intent_contrasts, balanced_indices


@pytest.fixture
def valid_inputs():
    snapshot = {"observation": {"opaque": 1}, "memories": []}
    phrases = {
        "greeting": ["Hello?", "Hey there!"],
        "thanks": ["Thanks!"],
        "state": ["What is your state?"],
        "need": ["What do you need?"],
        "hungry": ["Are you hungry?"],
        "sleepy": ["Are you sleepy?"],
        "why": ["Why is that?", "Can you explain why?"],
    }
    answers = {
        "state": "I am functioning.",
        "need": "I require maintenance.",
        "hungry": "No, power is full.",
        "sleepy": "No, standby disabled.",
    }
    reasons = {
        "state": "Sensor check nominal.",
        "need": "Battery level is optimal.",
        "hungry": "No metabolic intake exists.",
        "sleepy": "Circadian cycle inactive.",
    }
    return snapshot, phrases, answers, reasons


def test_intent_contrasts_prefix_and_snapshots(valid_inputs):
    snapshot, phrases, answers, reasons = valid_inputs
    episodes = intent_contrasts(seed=10, snapshot=snapshot, phrases=phrases, answers=answers, reasons=reasons, variants=2)
    assert len(episodes) == 8

    for variant in range(2):
        variant_episodes = [ep for ep in episodes if ep["variant"] == variant]
        assert len(variant_episodes) == 4

        # First three turns identical across all four intents
        ref_prefix = [(t["question"], t["target"]) for t in variant_episodes[0]["turns"][:3]]
        assert ref_prefix[0][1] == "Hi!"
        assert ref_prefix[1][1] == "You are welcome."
        assert ref_prefix[2][1] == "Hi!"

        ref_why = variant_episodes[0]["turns"][4]["question"]
        for ep in variant_episodes:
            prefix = [(t["question"], t["target"]) for t in ep["turns"][:3]]
            assert prefix == ref_prefix
            assert ep["turns"][4]["question"] == ref_why
            assert ep["pair_id"] == f"10:{variant}"
            assert ep["family"] == "intent_contrast"
            assert ep["cue_variant"] == 0
            assert ep["physical_intervention"] is None
            for t in ep["turns"]:
                assert t["observation"] == {"opaque": 1}
                assert t["memories"] == []


def test_intent_contrasts_action_targets_not_computed(valid_inputs):
    snapshot, phrases, answers, reasons = valid_inputs
    custom_answers = {k: f"TARGET_{v}" for k, v in answers.items()}
    custom_reasons = {k: f"EXPLANATION_{v}" for k, v in reasons.items()}

    episodes = intent_contrasts(seed=7, snapshot=snapshot, phrases=phrases, answers=custom_answers, reasons=custom_reasons, variants=1)
    for ep in episodes:
        intent = ep["intent"]
        assert ep["turns"][3]["target"] == custom_answers[intent]
        assert ep["turns"][4]["target"] == custom_reasons[intent]


def test_intent_contrasts_same_seed_deterministic(valid_inputs):
    snapshot, phrases, answers, reasons = valid_inputs
    ep1 = intent_contrasts(42, snapshot, phrases, answers, reasons, variants=2)
    ep2 = intent_contrasts(42, snapshot, phrases, answers, reasons, variants=2)
    assert ep1 == ep2


def test_intent_contrasts_deepcopy_isolation(valid_inputs):
    snapshot, phrases, answers, reasons = valid_inputs
    episodes = intent_contrasts(3, snapshot, phrases, answers, reasons, variants=2)

    snapshot["observation"]["opaque"] = 999
    snapshot["memories"].append("leak")
    assert episodes[0]["turns"][0]["observation"] == {"opaque": 1}
    assert episodes[0]["turns"][0]["memories"] == []

    episodes[0]["turns"][0]["observation"]["opaque"] = 555
    assert episodes[1]["turns"][0]["observation"] == {"opaque": 1}
    assert episodes[0]["turns"][1]["observation"] == {"opaque": 1}


def test_intent_contrasts_invalid_inputs(valid_inputs):
    snapshot, phrases, answers, reasons = valid_inputs
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, phrases, answers, reasons, variants=True)
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, phrases, answers, reasons, variants=0)
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, phrases, answers, reasons, variants=-1)
    with pytest.raises(ValueError):
        intent_contrasts(0, {"memories": []}, phrases, answers, reasons)

    bad_phrases = dict(phrases)
    bad_phrases["state"] = []
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, bad_phrases, answers, reasons)

    bad_answers = dict(answers)
    bad_answers["state"] = ""
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, phrases, bad_answers, reasons)

    bad_reasons = dict(reasons)
    del bad_reasons["need"]
    with pytest.raises(ValueError):
        intent_contrasts(0, snapshot, phrases, answers, bad_reasons)


def test_balanced_indices_matches_stdlib_draws():
    groups = {"a": [10, 11, 12], "b": [20, 21], "c": [30]}
    rng1 = random.Random(12345)
    rng2 = random.Random(12345)

    expected = []
    kinds = list(groups)
    for _ in range(50):
        k = rng1.choice(kinds)
        expected.append(rng1.choice(groups[k]))

    actual = balanced_indices(rng2, groups, 50)
    assert actual == expected


def test_balanced_indices_count_zero():
    rng = random.Random(1)
    assert balanced_indices(rng, {}, 0) == []
    assert balanced_indices(rng, {"a": []}, 0) == []
    assert balanced_indices(rng, {"a": [1, 2]}, 0) == []


def test_balanced_indices_empty_groups_and_bad_counts():
    rng = random.Random(1)
    with pytest.raises(ValueError):
        balanced_indices(rng, {"a": [1]}, -1)
    with pytest.raises(ValueError):
        balanced_indices(rng, {"a": [1]}, True)
    with pytest.raises(ValueError):
        balanced_indices(rng, {"a": [1]}, 2.5)
    with pytest.raises(ValueError):
        balanced_indices(rng, {}, 5)
    with pytest.raises(ValueError):
        balanced_indices(rng, {"a": [1], "b": []}, 3)


def test_action_outcome_and_holdout_integrity(valid_inputs):
    import copy
    import json
    from pathlib import Path
    from mochi.experiments.terrarium_intent_contrasts import action_contrasts, validate_plan
    plan = json.loads(Path("research/tasks/dialogue-intent-contrast-plan-20261011.json").read_text())
    prior = json.loads(Path("research/tasks/dialogue-phrase-plan-20261011.json").read_text())
    validate_plan(plan, prior)
    tampered = copy.deepcopy(plan)
    tampered['phrases']['train']['why'].append(prior['phrases']['development']['why'][0])
    with pytest.raises(ValueError):
        validate_plan(tampered, prior)
    tampered = copy.deepcopy(plan)
    tampered['seeds']['development'][0] = plan['seeds']['train'][0]
    with pytest.raises(ValueError):
        validate_plan(tampered, prior)
    snapshot, phrases, answers, reasons = valid_inputs
    ep = intent_contrasts(7, snapshot, phrases, answers, reasons, variants=1)[0]
    assert [t['kind'] for t in ep['turns']] == ['greeting','thanks','greeting','state','why']
    ep['turns'][3].update(kind='tried', target='I pushed it.')
    ep['turns'][4].update(kind='happened', target='It moved.')
    words={'tried':['What did you try?'], 'happened':['What was the result?'], 'thanks':['Thanks!']}
    paired=action_contrasts(ep, words, 2)
    assert len(paired)==4
    assert paired[0]['turns'][:3] == paired[1]['turns'][:3]
    assert paired[0]['turns'][3]['observation'] == paired[1]['turns'][3]['observation']
    assert paired[0]['turns'][3]['target']=='I pushed it.'
    assert paired[1]['turns'][3]['target']=='It moved.'
    assert paired[0]['turns'][3]['kind']=='tried'
    assert paired[1]['turns'][3]['kind']=='happened'


def test_payload_parity_rejects_motor_or_protocol_changes(tmp_path):
    import copy
    import torch
    from mochi.experiments.terrarium_intent_validation import payload_parity
    parent = {'verb_head': {'weight': torch.ones(1)},
              'speech_readout': {k: torch.tensor(True) for k in
                  ['enabled', 'use_text_query', 'use_care_body_features', 'use_care_body_categories']},
              'speech_body_conditioner': {'0.weight': torch.ones(1), '0.bias': torch.zeros(1)},
              'metadata': {'run': 'parent'}}
    parent['speech_readout']['0.weight'] = torch.ones(1)
    p, c = tmp_path / 'parent.pt', tmp_path / 'child.pt'
    torch.save(parent, p)
    child = copy.deepcopy(parent)
    child['speech_readout']['0.weight'].add_(1)
    child['metadata'] = {'run': 'child'}
    torch.save(child, c)
    assert payload_parity(p, c)['exact']
    child['verb_head']['weight'].add_(1)
    torch.save(child, c)
    with pytest.raises(AssertionError, match='verb_head.weight'):
        payload_parity(p, c)
    child = copy.deepcopy(parent)
    child['speech_readout']['enabled'].fill_(False)
    torch.save(child, c)
    with pytest.raises(AssertionError, match='speech_readout.enabled'):
        payload_parity(p, c)

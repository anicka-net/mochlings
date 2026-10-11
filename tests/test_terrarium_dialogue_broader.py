"""Focused tests for broader dialogue preparation and body contrasts."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

import mochi.experiments.terrarium_dialogue as td
import mochi.experiments.terrarium_dialogue_broader as broader
from mochi.experiments.terrarium_dialogue_broader import (
    make_body_contrast_episodes,
    normalize_phrase,
    prepare_dataset,
    scoped_phrases,
    validate_phrase_plan,
)
from mochi.terrarium.habitat import TerrariumHabitat


def test_seed_leakage_rejection():
    plan = {
        'seeds': {
            'train': [1, 2, 3],
            'development': [3, 4, 5],
            'reserved': [6, 7],
        },
        'phrases': {'train': {}, 'development': {}, 'reserved': {}},
    }
    with pytest.raises(ValueError, match="Seed ranges for train and development are not disjoint"):
        validate_phrase_plan(plan, old_phrases={'train': {}, 'development': {}, 'reserved': {}})


def test_normalized_phrase_split_leakage_rejection():
    plan_overlap = {
        'seeds': {'train': [1], 'development': [2], 'reserved': [3]},
        'phrases': {
            'train': {'greeting': ['Hello!']},
            'development': {'greeting': ['hello']},
            'reserved': {'greeting': ['Hey!']},
        },
    }
    with pytest.raises(ValueError, match="Normalized phrase overlap between train and development"):
        validate_phrase_plan(plan_overlap, old_phrases={'train': {}, 'development': {}, 'reserved': {}})

    old_phrases = {
        'train': {},
        'development': {},
        'reserved': {'greeting': ['Hi again!']},
    }
    plan_leaked_train = {
        'seeds': {'train': [1], 'development': [2], 'reserved': [3]},
        'phrases': {
            'train': {'greeting': ['hi again']},
            'development': {'greeting': ['dev-greeting']},
            'reserved': {'greeting': ['res-greeting']},
        },
    }
    with pytest.raises(ValueError, match="Old reserved phrases leaked into new training"):
        validate_phrase_plan(plan_leaked_train, old_phrases=old_phrases)

    old_phrases_all = {
        'train': {'state': ['How are you?']},
        'development': {},
        'reserved': {},
    }
    plan_leaked_heldout = {
        'seeds': {'train': [1], 'development': [2], 'reserved': [3]},
        'phrases': {
            'train': {'state': ['train-state']},
            'development': {'state': ['How are you?']},
            'reserved': {'state': ['res-state']},
        },
    }
    with pytest.raises(ValueError, match="New heldout development phrases present in old PHRASES"):
        validate_phrase_plan(plan_leaked_heldout, old_phrases=old_phrases_all)


def test_punctuation_leak_regression():
    assert normalize_phrase("How's that, then-friend?") == "how s that then friend"
    plan_punct = {
        'seeds': {'train': [1], 'development': [2], 'reserved': [3]},
        'phrases': {
            'train': {'state': ['how-are-you']},
            'development': {'state': ['how, are you?']},
            'reserved': {'state': ['something else']},
        },
    }
    with pytest.raises(ValueError, match="Normalized phrase overlap between train and development"):
        validate_phrase_plan(plan_punct, old_phrases={'train': {}, 'development': {}, 'reserved': {}})


def test_global_phrases_restoration_even_if_make_episodes_raises():
    original_train_greeting = list(td.PHRASES['train']['greeting'])
    dummy_phrases = {'train': {'greeting': ['Temporary!']}}
    with pytest.raises(RuntimeError, match="Simulated failure during make_episodes"):
        with scoped_phrases(dummy_phrases):
            assert td.PHRASES['train']['greeting'] == ['Temporary!']
            raise RuntimeError("Simulated failure during make_episodes")
    assert td.PHRASES['train']['greeting'] == original_train_greeting


def test_real_training_contrasts_have_equal_observations_and_different_targets():
    class SessionWithRealHabitat:
        def __init__(self):
            self.habitat = TerrariumHabitat(seed=20000, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
            self.memory_bank = SimpleNamespace(retrieve=lambda *args, **kw: [])
            self.brain = SimpleNamespace(max_retrieved_memories=4, memory_min_similarity=0)

        def reset_world(self, seed):
            self.habitat.reset(seed)

    phrases = {
        'train': {
            'greeting': ['Hi!'],
            'state': ['How are you?'],
            'need': ['What do you want?'],
            'why': ['Why?'],
            'thanks': ['Thanks!'],
        }
    }
    session = SessionWithRealHabitat()
    episodes = make_body_contrast_episodes(session, [20000, 20001], phrases)
    assert len(episodes) == 2
    for ep in episodes:
        assert ep['family'] == 'body_semantic_contrast'
        assert len(ep['turns']) == 5
        by_kind = {t['kind']: t for t in ep['turns']}
        assert set(by_kind.keys()) == {'greeting', 'state', 'need', 'why', 'thanks'}

        assert by_kind['state']['observation'] == by_kind['need']['observation']
        assert by_kind['need']['observation'] == by_kind['why']['observation']
        assert by_kind['state']['memories'] == by_kind['need']['memories']

        assert by_kind['state']['target'] != by_kind['need']['target']
        assert by_kind['state']['target'] in ('I am sleepy.', 'I am hungry.', 'I am ready to play.')
        assert by_kind['need']['target'] in ('I want to rest.', 'I want to eat.', 'I want to play.')
        assert by_kind['why']['target'] in ('Because I am sleepy.', 'Because I am hungry.', 'Because I am curious.')


def test_broader_plan_planned_counts_derivation(monkeypatch, tmp_path):
    phrase_plan_path = Path("research/tasks/dialogue-phrase-plan-20261011.json")
    if not phrase_plan_path.exists():
        phrase_plan_path = Path(__file__).resolve().parents[1] / "research/tasks/dialogue-phrase-plan-20261011.json"

    plan_data = json.loads(phrase_plan_path.read_text())
    expected_sha = plan_data.get(
        "checkpoint_sha256",
        "45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84",
    )

    fake_checkpoint = tmp_path / "fake_checkpoint.pt"
    fake_checkpoint.write_text("fake")
    output_dir = tmp_path / "dataset"

    monkeypatch.setattr(broader, "sha256_file", lambda p: expected_sha)
    monkeypatch.setattr(broader, "TerrariumSession", lambda **kw: SimpleNamespace())

    def fake_make_episodes(session, seeds, split, cue_variant=0):
        if cue_variant != 0:
            active_seeds = [s for s in seeds if s % 3 == 1]
        else:
            active_seeds = list(seeds)
        return [{"seed": s, "split": split, "cue_variant": cue_variant} for s in active_seeds]

    monkeypatch.setattr(broader, "make_episodes", fake_make_episodes)
    monkeypatch.setattr(
        broader,
        "make_body_contrast_episodes",
        lambda session, seeds, phrases: [{"seed": s, "family": "body_semantic_contrast"} for s in seeds],
    )

    plan = prepare_dataset(fake_checkpoint, output_dir, phrase_plan_path)

    assert plan["counts"]["native_train"] == 128
    assert plan["counts"]["cue_counterfactuals"] == 126
    assert plan["counts"]["body_contrasts"] == 32
    assert plan["counts"]["total_train"] == 286
    assert plan["counts"]["development"] == 48
    assert plan["counts"]["reserved"] == 64

    written_plan = json.loads((output_dir / "plan.json").read_text())
    assert written_plan["counts"] == plan["counts"]

    train_episodes = json.loads((output_dir / "train.json").read_text())
    dev_episodes = json.loads((output_dir / "development.json").read_text())
    reserved_episodes = json.loads((output_dir / "reserved.json").read_text())

    assert len(train_episodes) == 286
    assert len(dev_episodes) == 48
    assert len(reserved_episodes) == 64

    cf_episodes = [ep for ep in train_episodes if ep.get("cue_variant", 0) in (1, 2, 3)]
    assert len(cf_episodes) == 126

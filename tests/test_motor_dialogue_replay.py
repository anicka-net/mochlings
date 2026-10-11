"""Unit and regression tests for motor-head dialogue replay and speech preservation."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.experiments.terrarium_repair import (
    assert_preserved,
    configure_motor_heads,
    snapshot_unselected_and_speech,
)
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.trainer import SensorimotorTrainer


def get_tiny_test_brain(seed: int = 42) -> MochiCausalBrain:
    """Helper creating a lightweight 2-layer causal brain for instant CI testing."""
    cfg = GPT2Config(
        vocab_size=200,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=cfg, max_entities=8, device="cpu", seed=seed)


def test_dialogue_token_ids_parity_and_forward_text_capture():
    """Verify recorded token IDs priority, empty override, legacy text fallback, and left-padding masks."""
    brain = get_tiny_test_brain(seed=42)
    brain.context.max_tokens = 8

    class DummyTokenizer:
        vocab_size = 200
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [15, 16]

        def decode(self, token_ids, clean_up_tokenization_spaces=False):
            return "dummy text"

    brain.tokenizer = DummyTokenizer()
    trainer = SensorimotorTrainer(brain=brain)
    generator = ProceduralDatasetGenerator(seed=42)
    base_sample = generator.generate_curriculum_split(1, split_name="train", seed=42)[0]

    # 1. Recorded token IDs take priority over text
    sample_rec = GroundingSample(
        sample_id="rec_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_text="hello world",
        dialogue_token_ids=[20, 21, 22],
    )
    captured = {}
    orig_forward = brain.forward_prefix_and_text

    def mock_forward(*args, **kwargs):
        captured["text_ids"] = kwargs.get("text_ids")
        captured["text_mask"] = kwargs.get("text_mask")
        return orig_forward(*args, **kwargs)

    with patch.object(brain, "forward_prefix_and_text", side_effect=mock_forward):
        trainer.train_step([sample_rec])
    assert captured["text_ids"] is not None
    assert captured["text_ids"][0].tolist() == [20, 21, 22]
    assert captured["text_mask"][0].tolist() == [True, True, True]

    # 2. Explicit empty list overrides non-empty text
    sample_empty = GroundingSample(
        sample_id="empty_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_text="hello world",
        dialogue_token_ids=[],
    )
    with patch.object(brain, "forward_prefix_and_text", side_effect=mock_forward):
        trainer.train_step([sample_empty])
    assert captured["text_ids"] is None
    assert captured["text_mask"] is None

    # 3. Legacy row with missing dialogue_token_ids (None) falls back to text tokenization
    sample_legacy = GroundingSample(
        sample_id="legacy_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_text="hello world",
        dialogue_token_ids=None,
    )
    with patch.object(brain, "forward_prefix_and_text", side_effect=mock_forward):
        trainer.train_step([sample_legacy])
    assert captured["text_ids"] is not None
    assert captured["text_ids"][0].tolist() == [15, 16]
    assert captured["text_mask"][0].tolist() == [True, True]

    # 4. Left padding masks roundtrip
    sample_short = GroundingSample(
        sample_id="short_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_text=None,
        dialogue_token_ids=[101, 102],
    )
    sample_long = GroundingSample(
        sample_id="long_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_text=None,
        dialogue_token_ids=[101, 102, 103, 104],
    )
    with patch.object(brain, "forward_prefix_and_text", side_effect=mock_forward):
        trainer.train_step([sample_short, sample_long])
    assert captured["text_ids"].shape == (2, 4)
    assert captured["text_ids"][0].tolist() == [0, 0, 101, 102]
    assert captured["text_mask"][0].tolist() == [False, False, True, True]
    assert captured["text_ids"][1].tolist() == [101, 102, 103, 104]
    assert captured["text_mask"][1].tolist() == [True, True, True, True]

    # 5. Respects brain.context.max_tokens
    sample_capped = GroundingSample(
        sample_id="cap_1",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_token_ids=list(range(20)),
    )
    extracted = trainer._extract_token_ids(sample_capped)
    assert len(extracted) == 8
    assert extracted == list(range(12, 20))

    # 6. Rejects negative, non-integer, bool, out-of-vocab IDs and non-lists
    for bad_id in (-1, 1.5, True, 200, 999):
        bad_sample = GroundingSample(
            sample_id="bad_1",
            curriculum_family="test",
            world_seed=1,
            observation=base_sample.observation,
            retrieved_memories=[],
            target_verb=ActionVerb.WAIT,
            target_slot=0,
            target_id=None,
            teacher_reason="test",
            dialogue_token_ids=[bad_id],
        )
        with pytest.raises(ValueError):
            trainer._extract_token_ids(bad_sample)

    bad_sample_non_list = GroundingSample(
        sample_id="bad_non_list",
        curriculum_family="test",
        world_seed=1,
        observation=base_sample.observation,
        retrieved_memories=[],
        target_verb=ActionVerb.WAIT,
        target_slot=0,
        target_id=None,
        teacher_reason="test",
        dialogue_token_ids="invalid",
    )
    with pytest.raises(ValueError):
        trainer._extract_token_ids(bad_sample_non_list)

    # 7. Serialization roundtrip and backward compatibility
    d = sample_rec.to_dict()
    assert d["dialogue_token_ids"] == [20, 21, 22]
    loaded = GroundingSample.from_dict(d)
    assert loaded.dialogue_token_ids == [20, 21, 22]

    del d["dialogue_token_ids"]
    legacy_loaded = GroundingSample.from_dict(d)
    assert legacy_loaded.dialogue_token_ids is None

    # 8. Gradient step executes successfully
    metrics = trainer.train_step([sample_rec, sample_short])
    assert "loss" in metrics
    assert metrics["loss"] > 0


def test_preserve_speech_guard_motor_step():
    """Verify preserve-speech guard freezes unselected parameters and verifies voice parameters and buffers."""
    brain = get_tiny_test_brain(seed=42)
    trainer = SensorimotorTrainer(brain=brain, lr=1e-3)

    head_modules = ["verb_head", "target_query_proj", "target_entity_proj"]
    configure_motor_heads(brain, head_modules, action_query=False, preserve_speech=True)
    trainer.trainable_params = [p for p in brain.parameters() if p.requires_grad]
    trainer.optimizer.param_groups[0]["params"] = list(trainer.trainable_params)

    # Verify selected head parameters have requires_grad=True, ancestor/bridge rest False
    assert all(p.requires_grad for name in head_modules for p in getattr(brain, name).parameters())
    assert trainer.trainable_parameter_count() > 0

    unselected_snapshot, speech_snapshot = snapshot_unselected_and_speech(brain)

    # Execute one actual motor gradient step
    generator = ProceduralDatasetGenerator(seed=42)
    batch = generator.generate_curriculum_split(2, split_name="train", seed=42)
    step_metrics = trainer.train_step(batch)
    assert step_metrics["loss"] > 0

    # Verify all unselected parameters and all voice parameters/buffers remain bit-identical
    assert assert_preserved(brain, unselected_snapshot, speech_snapshot) is True

    # Verification fails if an unselected parameter is tampered with
    with torch.no_grad():
        any_unselected_name = next(iter(unselected_snapshot.keys()))
        dict(brain.named_parameters())[any_unselected_name].add_(1.0)
    with pytest.raises(AssertionError, match="Unselected parameter"):
        assert_preserved(brain, unselected_snapshot, speech_snapshot)

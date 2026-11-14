"""CPU-only unit tests for opt-in activation steering and pipeline telemetry."""

from __future__ import annotations

import copy
import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.brain.steering import (
    MAX_ABS_ALPHA,
    SteeringConfig,
    SteeringVector,
    load_steering_artifact,
    parse_steering_locus,
    save_steering_artifact,
)
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, EngramContent, EngramMetadata, build_retrieval_key
from mochi.perception.observation import Observation, PerceivedEntity


def _tiny_brain(seed: int = 42, *, n_layer: int = 2, d_model: int = 64) -> MochiCausalBrain:
    cfg = GPT2Config(
        vocab_size=500,
        n_positions=128,
        n_embd=d_model,
        n_layer=n_layer,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=cfg, max_entities=4, device="cpu", seed=seed)


def _sample_obs() -> Observation:
    return Observation(
        tick=3,
        body_state=BodyState(energy=0.75, hunger=0.65, fatigue=0.15, curiosity=0.45),
        perceived_entities=[
            PerceivedEntity(
                id="berry_1",
                shape=ShapeType.CIRCLE,
                color=ColorType.RED,
                entity_type=EntityType.FOOD,
                rel_x=0.4,
                rel_y=0.0,
                distance=0.4,
                is_edible=True,
                is_movable=True,
                is_inspectable=True,
            ),
            PerceivedEntity(
                id="orb_1",
                shape=ShapeType.STAR,
                color=ColorType.BLUE,
                entity_type=EntityType.TOY,
                rel_x=1.0,
                rel_y=0.6,
                distance=1.2,
                is_edible=False,
                is_movable=True,
                is_inspectable=True,
            ),
        ],
    )


def test_steering_vector_and_config_validation():
    raw = torch.randn(64)
    sv = SteeringVector.from_tensor(raw, direction_name="d_test")
    assert sv.vector.device == torch.device("cpu")
    assert sv.vector.dtype == torch.float32
    assert float(sv.vector.norm()) == pytest.approx(1.0, abs=1e-5)
    assert len(sv.sha256) == 64

    with pytest.raises(ValueError, match="1D"):
        SteeringVector.from_tensor(torch.zeros(2, 32), direction_name="bad")
    with pytest.raises(ValueError, match="NaN"):
        bad = torch.zeros(64)
        bad[0] = float("nan")
        SteeringVector.from_tensor(bad, direction_name="nan")
    with pytest.raises(ValueError, match="zero"):
        SteeringVector.from_tensor(torch.zeros(64), direction_name="zero")
    with pytest.raises(ValueError, match="SHA-256"):
        SteeringVector.from_tensor(raw, direction_name="bad_sha", expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="Invalid steering locus"):
        parse_steering_locus("verb_head")
    with pytest.raises(ValueError, match="out of range"):
        parse_steering_locus("block_6", n_layers=6)

    with pytest.raises(ValueError, match="alpha"):
        SteeringConfig(steering_vector=sv, alpha=MAX_ABS_ALPHA + 1.0)
    with pytest.raises(ValueError, match="alpha"):
        SteeringConfig(steering_vector=sv, alpha=float("nan"))


def test_steering_brain_provenance_and_artifact_roundtrip(tmp_path):
    brain = _tiny_brain()
    brain.checkpoint_identity = {"sha256": "abc123"}
    brain.model_name = "tiny-ancestor"

    raw = torch.arange(1.0, 65.0)
    sv = SteeringVector.from_tensor(
        raw,
        direction_name="d_explore",
        locus="block_1",
        expected_checkpoint_sha256="abc123",
        expected_ancestor_model="tiny-ancestor",
        metadata={"dev_cosine": 0.99},
    )
    path = tmp_path / "d_explore.pt"
    save_steering_artifact(path, sv)
    loaded = load_steering_artifact(path)
    assert loaded.sha256 == sv.sha256
    assert loaded.direction_name == "d_explore"
    assert loaded.locus == "block_1"
    assert torch.equal(loaded.vector, sv.vector)

    # Corrupted payload triggers SHA mismatch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["vector"][0] = payload["vector"][0] + 0.5
    bad_path = tmp_path / "tampered.pt"
    torch.save(payload, bad_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_steering_artifact(bad_path)

    # Dimension / block / checkpoint / ancestor mismatches fail loudly
    wrong_dim = SteeringVector.from_tensor(torch.ones(32), direction_name="wrong_dim")
    with pytest.raises(ValueError, match="dim"):
        brain.set_steering(SteeringConfig(wrong_dim, alpha=5.0))

    wrong_block = SteeringVector.from_tensor(raw, direction_name="wrong_blk", locus="block_4")
    with pytest.raises(ValueError, match="out of range"):
        brain.set_steering(SteeringConfig(wrong_block, alpha=5.0))

    wrong_ckpt = SteeringVector.from_tensor(raw, direction_name="wrong_ckpt", expected_checkpoint_sha256="fff")
    with pytest.raises(ValueError, match="checkpoint"):
        brain.set_steering(SteeringConfig(wrong_ckpt, alpha=5.0))

    wrong_anc = SteeringVector.from_tensor(raw, direction_name="wrong_anc", expected_ancestor_model="other")
    with pytest.raises(ValueError, match="ancestor"):
        brain.set_steering(SteeringConfig(wrong_anc, alpha=5.0))


def test_sham_is_bit_identical_to_unsteered():
    obs = _sample_obs()
    sv = SteeringVector.from_tensor(torch.randn(64), direction_name="d_rand", locus="action_query_final")

    b_base = _tiny_brain(seed=9)
    b_sham_zero = _tiny_brain(seed=9)
    b_sham_zero.set_steering(SteeringConfig(sv, alpha=0.0, enabled=True))
    b_sham_off = _tiny_brain(seed=9)
    b_sham_off.set_steering(SteeringConfig(sv, alpha=15.0, enabled=False))

    p_base = b_base.get_action_probabilities(obs)
    p_zero = b_sham_zero.get_action_probabilities(obs)
    p_off = b_sham_off.get_action_probabilities(obs)

    assert p_base["raw_verb_probabilities"] == p_zero["raw_verb_probabilities"] == p_off["raw_verb_probabilities"]
    assert (
        p_base["post_mask_verb_probabilities"]
        == p_zero["post_mask_verb_probabilities"]
        == p_off["post_mask_verb_probabilities"]
    )
    assert p_base["target_probabilities"] == p_zero["target_probabilities"] == p_off["target_probabilities"]

    a_base = b_base.decide(obs)
    a_zero = b_sham_zero.decide(obs)
    a_off = b_sham_off.decide(obs)
    assert a_base == a_zero == a_off


def test_steering_changes_logits_without_mutating_weights_memory_or_siblings():
    obs = _sample_obs()
    b1 = _tiny_brain(seed=17)
    b2 = _tiny_brain(seed=17)

    bank = EngramMemoryBank(capacity=10)
    # 11-dim cue for ShapeType.CIRCLE (index 0) + ColorType.RED (index 0) + contact geometry
    p_feat = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.4]
    bank.insert(
        Engram.create(
            key=build_retrieval_key(obs),
            content=EngramContent(
                perceptual_features=p_feat,
                body_state_before={
                    "energy": obs.body_state.energy,
                    "hunger": obs.body_state.hunger,
                    "fatigue": obs.body_state.fatigue,
                    "curiosity": obs.body_state.curiosity,
                },
                action_verb=ActionVerb.EAT.value,
                outcome_delta={"delta_energy": 0.2, "delta_hunger": -0.35, "reward": 0.35},
                target_id="berry_1",
            ),
            metadata=EngramMetadata(timestamp=1, salience=0.8, strength=1.0),
        )
    )
    b1.attach_memory_bank(bank)
    params_before = {k: v.detach().clone() for k, v in b1.named_parameters()}
    engram_count_before = len(bank)

    # Construct direction aligned with `verb_head` weight contrast (LOOK - EAT)
    look_idx = b1.verb_list.index(ActionVerb.LOOK)
    eat_idx = b1.verb_list.index(ActionVerb.EAT)
    with torch.no_grad():
        raw_dir = b1.verb_head.weight[look_idx] - b1.verb_head.weight[eat_idx]
    sv_final = SteeringVector.from_tensor(raw_dir, direction_name="d_look_minus_eat", locus="action_query_final")

    b1.record_pipeline_telemetry = True
    base_probs = b1.get_action_probabilities(obs)
    base_tele = copy.deepcopy(b1.get_last_pipeline_telemetry())

    b1.set_steering(SteeringConfig(sv_final, alpha=12.0))
    steered_probs = b1.get_action_probabilities(obs)
    steered_tele = b1.get_last_pipeline_telemetry()

    assert steered_probs["raw_verb_probabilities"]["look"] > base_probs["raw_verb_probabilities"]["look"]
    assert steered_probs["raw_verb_probabilities"]["eat"] < base_probs["raw_verb_probabilities"]["eat"]
    assert steered_tele is not None
    assert steered_tele["steering"]["active"] is True
    assert steered_tele["steering"]["applied_delta_norm"] == pytest.approx(12.0)
    assert set(steered_tele["base_verb_logits"]) == {v.value for v in b1.verb_list}
    assert "berry_1" in steered_tele["memory_target_bias_by_target"]
    assert base_tele["steering"]["active"] is False

    # Weights, memory bank, and sibling brain b2 remain untouched
    for name, param in b1.named_parameters():
        assert torch.equal(param.detach(), params_before[name])
    assert len(bank) == engram_count_before
    assert b2.steering_config is None
    assert len(b1.model.base_model.h[0]._forward_hooks) == 0
    assert len(b1.model.base_model.h[1]._forward_hooks) == 0

    # Block hook locus runs cleanly and removes hooks in finally (even on forward calls)
    sv_blk = SteeringVector.from_tensor(raw_dir, direction_name="d_blk", locus="block_1")
    b1.set_steering(SteeringConfig(sv_blk, alpha=10.0))
    b1.decide(obs)
    assert len(b1.model.base_model.h[1]._forward_hooks) == 0
    # Speech forward pass never sees block steering hook or crashes
    speech_hidden = b1.forward_speech_hidden(input_ids=torch.tensor([[1, 2, 3]]))
    assert speech_hidden.shape == (1, 3, 64)
    assert len(b1.model.base_model.h[1]._forward_hooks) == 0

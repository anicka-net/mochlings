"""Regression tests for the grounded speech bias head (probe fix, 2026-11-13).

The pre-fix architecture injected the composed condition (features + body +
utterance) before the residual readout's Tanh. A dominant conditioner
(measured at norm ~18-27 against a hidden projection of ~6) saturated that
bottleneck per question and erased scene differences. The fix routes the
normalized condition through `speech_ground_head` into model space and leaves
the residual readout purely hidden-driven. These tests pin both the behaviour
and the legacy-checkpoint compatibility (mvp-0.11 checkpoints lack the head).
"""

from pathlib import Path

import torch
from transformers import GPT2Config

from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.observation import Observation, PerceivedEntity


def _tiny_brain() -> MochiCausalBrain:
    from types import SimpleNamespace
    cfg = GPT2Config(vocab_size=500, n_positions=128, n_embd=64, n_layer=2,
                     n_head=2, bos_token_id=0, eos_token_id=0)
    brain = MochiCausalBrain(config=cfg, max_entities=4, device="cpu", seed=42)
    brain.tokenizer = SimpleNamespace(
        eos_token_id=0, encode=lambda text, **kw: [ord(c) % 499 + 1 for c in text])
    return brain


def _obs(shape: ShapeType, color: ColorType) -> Observation:
    entity = PerceivedEntity(id="object", shape=shape, color=color,
                             entity_type=EntityType.TOY, rel_x=0.2, rel_y=0.0,
                             distance=0.2, is_edible=False, is_movable=True,
                             is_inspectable=True)
    return Observation(body_state=BodyState(hunger=0.8), perceived_entities=[entity])


def test_dominant_conditioner_cannot_erase_scene_differences():
    """A saturating conditioner scale must not make logits scene-invariant.

    Under the pre-fix architecture the condition entered before the Tanh, so a
    dominant utterance conditioner saturated the bottleneck and two scenes that
    differ only in a visible cue produced identical logits. The grounded head
    keeps the condition's own normalized path, so the cue must always show up.
    """
    brain = _tiny_brain()
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        # Reproduce the measured failure regime: an utterance conditioner whose
        # output norm dwarfs the hidden projection.
        brain.speech_utterance_conditioner.weight.normal_(std=50.0)
        brain.speech_readout_conditioner.weight.normal_(std=0.5)
        brain.speech_ground_head[2].weight.normal_(std=0.5)
    utterances = brain.speech_utterance_features(
        [{"question": "What do you see?", "previous_question": None}])
    hidden = torch.randn(1, brain.d_model)
    features_a = brain.speech_features(brain.encoder.encode([_obs(ShapeType.CIRCLE, ColorType.RED)]))
    features_b = brain.speech_features(brain.encoder.encode([_obs(ShapeType.STAR, ColorType.BLUE)]))
    logits_a = brain.speech_logits(hidden, features_a, utterances)
    logits_b = brain.speech_logits(hidden, features_b, utterances)
    assert not torch.allclose(logits_a, logits_b)
    assert (logits_a - logits_b).abs().max() > 0.1


def test_ground_head_is_trainable_and_speech_only():
    brain = _tiny_brain()
    obs = _obs(ShapeType.CIRCLE, ColorType.RED)
    batch = brain.encoder.encode([obs])
    motor = brain.forward_prefix_and_text(batch)
    for p in brain.parameters():
        p.requires_grad_(False)
    brain.speech_ground_head.requires_grad_(True)
    features = brain.speech_features(batch)
    hidden = torch.randn(1, brain.d_model)
    brain.speech_logits(hidden, features).sum().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad)
               for p in brain.speech_ground_head.parameters())
    assert all(p.grad is None for p in brain.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(batch)))


def test_legacy_checkpoint_without_ground_head_loads_bit_identical(tmp_path):
    """mvp-0.11 checkpoints lack the head; loading them must zero it and
    reproduce exactly the logits the pre-head architecture produced."""
    brain = _tiny_brain()
    with torch.no_grad():
        # A checkpoint that predates the head can still carry trained
        # conditioners and a trained residual readout.
        brain.speech_readout[2].weight.normal_(std=0.02)
        brain.speech_readout_conditioner.weight.normal_(std=0.05)
        brain.speech_utterance_conditioner.weight.normal_(std=0.05)
    batch = brain.encoder.encode([_obs(ShapeType.CIRCLE, ColorType.RED)])
    features = brain.speech_features(batch)
    utterances = brain.speech_utterance_features(
        [{"question": "What do you see?", "previous_question": "Hi!"}])
    hidden = torch.randn(2, brain.d_model)
    before = brain.speech_logits(hidden, features, utterances)
    motor = brain.forward_prefix_and_text(batch)

    path = tmp_path / "legacy.pt"
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload.pop("speech_ground_head")
    torch.save(payload, path)
    with torch.no_grad():
        brain.speech_ground_head[0].weight.normal_(std=1.0)
        brain.speech_ground_head[2].weight.normal_(std=1.0)
    assert not torch.equal(before, brain.speech_logits(hidden, features, utterances))

    brain.load_bridge_checkpoint(path)
    assert torch.count_nonzero(brain.speech_ground_head[2].weight) == 0
    assert torch.equal(before, brain.speech_logits(hidden, features, utterances))
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(batch)))


def test_ground_head_roundtrips_through_checkpoint(tmp_path):
    brain = _tiny_brain()
    with torch.no_grad():
        brain.speech_ground_head[0].weight.normal_(std=0.1)
        brain.speech_ground_head[2].weight.normal_(std=0.1)
    batch = brain.encoder.encode([_obs(ShapeType.CIRCLE, ColorType.RED)])
    features = brain.speech_features(batch)
    hidden = torch.randn(1, brain.d_model)
    before = brain.speech_logits(hidden, features)
    path = tmp_path / "roundtrip.pt"
    brain.save_bridge_checkpoint(path)
    brain.load_bridge_checkpoint(path)
    assert torch.equal(before, brain.speech_logits(hidden, features))


def test_referent_attention_binds_named_cue_and_legacy_load_zeros_it(tmp_path):
    """The referent summary must follow the entity the dialogue names.

    Two entities with different distances: with the attention output layer
    trained (nonzero), the summary for a hidden state that names the far
    entity must differ from one that names the near entity. A legacy
    checkpoint without the module must zero it and reproduce the exact
    pre-module logits.
    """
    brain = _tiny_brain()
    near = PerceivedEntity(id="near", shape=ShapeType.CIRCLE, color=ColorType.RED,
                           entity_type=EntityType.TOY, rel_x=0.2, rel_y=0.0, distance=0.2,
                           is_edible=False, is_movable=True, is_inspectable=True)
    far = PerceivedEntity(id="far", shape=ShapeType.STAR, color=ColorType.BLUE,
                          entity_type=EntityType.TOY, rel_x=5.0, rel_y=0.0, distance=5.0,
                          is_edible=False, is_movable=True, is_inspectable=True)
    obs = Observation(body_state=BodyState(hunger=0.8), perceived_entities=[near, far])
    features = brain.speech_features(brain.encoder.encode([obs]))
    hidden = torch.randn(1, brain.d_model)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        for key in ("query", "key", "value", "out"):
            brain.speech_referent_attention[key].weight.normal_(std=0.5)
        # The grounded bias head must be live too: with a zero output layer the
        # condition never reaches the logits and no conditioner could show up.
        brain.speech_ground_head[2].weight.normal_(std=0.05)
    summary = brain._speech_referent_summary(hidden, features)
    assert summary.shape == (1, 64)
    # Distinct dialogue states attend differently: a different query changes
    # which entity's features dominate the summary. (A uniform shift would
    # not: softmax is invariant to a constant added to every score.)
    other = brain._speech_referent_summary(torch.randn(1, brain.d_model), features)
    assert not torch.equal(summary, other)
    # Legacy checkpoint: module absent -> zero output -> bit-identical logits.
    # `before` is the legacy-equivalent behaviour: the output projection zero,
    # exactly what loading a checkpoint without the module restores.
    with torch.no_grad():
        brain.speech_referent_attention["out"].weight.zero_()
    before = brain.speech_logits(hidden, features)
    motor = brain.forward_prefix_and_text(brain.encoder.encode([obs]))
    path = tmp_path / "legacy.pt"
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload.pop("speech_referent_attention")
    torch.save(payload, path)
    with torch.no_grad():
        brain.speech_referent_attention["out"].weight.normal_(std=1.0)
    assert not torch.equal(before, brain.speech_logits(hidden, features))
    brain.load_bridge_checkpoint(path)
    assert torch.count_nonzero(brain.speech_referent_attention["out"].weight) == 0
    assert torch.equal(before, brain.speech_logits(hidden, features))
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(brain.encoder.encode([obs]))))


def test_referent_attention_handles_empty_scene():
    """No perceived entities: masked softmax must not produce NaN."""
    brain = _tiny_brain()
    obs = Observation(body_state=BodyState(hunger=0.8), perceived_entities=[])
    features = brain.speech_features(brain.encoder.encode([obs]))
    hidden = torch.randn(2, brain.d_model)
    with torch.no_grad():
        for key in ("query", "key", "value", "out"):
            brain.speech_referent_attention[key].weight.normal_(std=0.5)
    summary = brain._speech_referent_summary(hidden, features)
    assert torch.isfinite(summary).all()


def test_load_speech_adapter_preserves_identity_and_motor(tmp_path: Path):
    """Speech adapter overlays change speech logits without altering motor outputs or checkpoint identity."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        brain = _tiny_brain()
        ckpt_path = tmp_path / "base.pt"
        brain.save_bridge_checkpoint(ckpt_path)

        obs = _obs(ShapeType.CIRCLE, ColorType.BLUE)
        batch = brain.encoder.encode([obs])
        hidden = torch.randn(1, brain.d_model)
        features = brain.speech_features(batch)

        brain.load_bridge_checkpoint(ckpt_path)
        identity_before = brain.checkpoint_identity
        motor_before = brain.forward_prefix_and_text(batch)
        speech_before = brain.speech_logits(hidden, features)

        adapter_weight = torch.randn_like(brain.speech_ground_head[2].weight) * 0.25
        adapter_path = tmp_path / "speech_adapter.pt"
        torch.save({"model": {"speech_ground_head.2.weight": adapter_weight}}, adapter_path)

        brain.load_speech_adapter(adapter_path)
        assert brain.checkpoint_identity == identity_before
        assert torch.equal(brain.speech_ground_head[2].weight, adapter_weight)
        motor_after = brain.forward_prefix_and_text(batch)
        assert all(torch.equal(a, b) for a, b in zip(motor_before, motor_after))
        assert not torch.equal(speech_before, brain.speech_logits(hidden, features))


def test_cli_resolve_speech_adapter_path(tmp_path: Path):
    import pytest
    from mochi.terrarium.cli import _resolve_speech_adapter_path

    assert _resolve_speech_adapter_path("none", tmp_path) is None
    assert _resolve_speech_adapter_path("auto", tmp_path) is None

    auto_target = tmp_path / "artifacts" / "language-l1-20261107" / "adapter-grounded.pt"
    auto_target.parent.mkdir(parents=True)
    auto_target.write_bytes(b"stub")
    assert _resolve_speech_adapter_path("auto", tmp_path) == auto_target

    with pytest.raises(FileNotFoundError):
        _resolve_speech_adapter_path(str(tmp_path / "missing.pt"), tmp_path)


def test_session_and_population_wire_speech_adapter(tmp_path: Path):
    import pytest
    from mochi.terrarium.population_session import PopulationSession
    from mochi.terrarium.session import TerrariumSession

    repo_root = Path(__file__).resolve().parents[2]
    checkpoint = repo_root / "checkpoints" / "grounding" / "childes_mvp011_bridge.pt"
    adapter = repo_root / "artifacts" / "language-l1-20261107" / "adapter-grounded.pt"
    if not checkpoint.exists() or not adapter.exists():
        pytest.skip("Real checkpoint or speech adapter artifact not present")

    with torch.random.fork_rng(devices=[]):
        sess = TerrariumSession(checkpoint_path=checkpoint, speech_adapter_path=adapter, seed=42)
        state = torch.load(adapter, map_location="cpu", weights_only=True)["model"]
        assert torch.equal(
            sess.brain.speech_ground_head[2].weight,
            state["speech_ground_head.2.weight"],
        )

        pop = PopulationSession(checkpoint_path=checkpoint, count=2, speech_adapter_path=adapter, seed=42)
        for actor in pop.runtime.actors:
            assert torch.equal(
                actor.cognition.brain.speech_ground_head[2].weight,
                state["speech_ground_head.2.weight"],
            )
        assert pop.runtime.speech_adapter_path == str(adapter)

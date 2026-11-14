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

    v2_target = tmp_path / "mochi" / "adapters" / "speech_grounded_v2.pt"
    v2_target.parent.mkdir(parents=True)
    v2_target.write_bytes(b"stub-v2")
    assert _resolve_speech_adapter_path("auto", tmp_path) == v2_target

    v3_target = tmp_path / "mochi" / "adapters" / "speech_grounded_v3.pt"
    v3_target.write_bytes(b"stub-v3")
    assert _resolve_speech_adapter_path("auto", tmp_path) == v3_target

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


def test_channel_gate_and_memory_attention_preserve_legacy_and_motor(tmp_path: Path):
    """Legacy checkpoints keep gate disabled; enabled gate + memory attention leaves motor identical."""
    from mochi.actions import ActionVerb
    from mochi.memory.engram import Engram, EngramContent, EngramMetadata

    brain = _tiny_brain()
    obs = _obs(ShapeType.CIRCLE, ColorType.RED)
    batch = brain.encoder.encode([obs])
    features = brain.speech_features(batch)
    hidden = torch.randn(1, brain.d_model)
    engram = Engram.create(
        key=[0.2] * 15,
        content=EngramContent(
            perceptual_features=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.2],
            body_state_before={"energy": 0.4, "hunger": 0.85, "fatigue": 0.1, "curiosity": 0.5},
            action_verb=ActionVerb.EAT.value,
            outcome_delta={"delta_energy": 0.1, "delta_hunger": -0.35, "reward": 1.0},
        ),
        metadata=EngramMetadata(timestamp=5),
    )
    mem_c, mem_m = brain.speech_memory_tensors([[engram]])
    empty_c, empty_m = brain.speech_memory_tensors([[]])
    assert torch.isfinite(brain._speech_memory_summary(hidden, empty_c, empty_m)).all()
    assert torch.count_nonzero(brain._speech_memory_summary(hidden, empty_c, empty_m)) == 0

    # Default / legacy disabled state: memory attention and channel gate are silent.
    legacy_logits = brain.speech_logits(hidden, features, memory_contents=mem_c, memory_mask=mem_m)
    legacy_no_mem = brain.speech_logits(hidden, features)
    assert torch.equal(legacy_logits, legacy_no_mem)

    motor_before = brain.forward_prefix_and_text(batch)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_channel_gate.enabled.fill_(True)
        brain.speech_ground_head[2].weight.normal_(std=0.1)
        brain.speech_memory_attention["query"].weight.normal_(std=0.2)
        brain.speech_memory_attention["key"].weight.normal_(std=0.2)
        brain.speech_memory_attention["value"].weight.normal_(std=0.2)
        brain.speech_memory_attention["out"].weight.normal_(std=0.2)
        brain.speech_channel_gate[2].weight.normal_(std=0.2)

    gated_with_mem = brain.speech_logits(hidden, features, memory_contents=mem_c, memory_mask=mem_m)
    gated_empty_mem = brain.speech_logits(hidden, features, memory_contents=empty_c, memory_mask=empty_m)
    assert not torch.equal(gated_with_mem, gated_empty_mem)
    assert torch.isfinite(gated_empty_mem).all()

    motor_after = brain.forward_prefix_and_text(batch)
    assert all(torch.equal(a, b) for a, b in zip(motor_before, motor_after))


def test_kv_cached_speech_hidden_matches_uncached_prefix_step():
    """Incremental past_key_values decoding must match uncached full-sequence hidden states."""
    brain = _tiny_brain()
    brain.eval()
    obs = _obs(ShapeType.STAR, ColorType.GREEN)
    batch = brain.encoder.encode([obs])
    brain.context.append_text("Caretaker: What do you see?\nMochling:", brain.tokenizer)
    inputs_embeds, attn_mask, positions = brain.build_prefix_inputs(
        batch, brain.context.to_tensor(brain.device), query_type="speech"
    )
    wte = brain.model.get_input_embeddings()
    next_tok = torch.tensor([[7]], dtype=torch.long)
    tok_emb = wte(next_tok)

    with torch.no_grad():
        h_pref, past = brain.forward_speech_hidden(
            inputs_embeds=inputs_embeds, attention_mask=attn_mask, position_ids=positions, return_past=True
        )
        assert past is not None
        pos_1 = positions[:, -1:] + 1
        mask_1 = torch.cat([attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype)], dim=1)
        h_cached, _ = brain.forward_speech_hidden(
            inputs_embeds=tok_emb, attention_mask=mask_1, position_ids=pos_1, past_key_values=past, return_past=True
        )

        full_embeds = torch.cat([inputs_embeds, tok_emb], dim=1)
        full_mask = mask_1
        full_pos = torch.cat([positions, pos_1], dim=1)
        h_uncached = brain.forward_speech_hidden(
            inputs_embeds=full_embeds, attention_mask=full_mask, position_ids=full_pos, return_past=False
        )
    assert torch.allclose(h_cached, h_uncached[:, -1:, :], atol=1e-4, rtol=1e-4)


def test_ground_fusion_uses_working_vector_and_preserves_legacy_and_motor():
    """speech_ground_fusion conditions on working_vector & sensory channels when enabled, without altering motor."""
    from mochi.actions import ActionStatus, ActionVerb
    from mochi.perception.working_state import WorkingInteractionState

    brain = _tiny_brain()
    obs_ok = Observation(
        body_state=BodyState(hunger=0.5),
        perceived_entities=[_obs(ShapeType.CIRCLE, ColorType.RED).perceived_entities[0]],
        working_state=WorkingInteractionState(
            last_action=ActionVerb.EAT,
            last_outcome_status=ActionStatus.SUCCESS,
            ticks_since_action=1,
        ),
    )
    obs_fail = Observation(
        body_state=BodyState(hunger=0.5),
        perceived_entities=[_obs(ShapeType.CIRCLE, ColorType.RED).perceived_entities[0]],
        working_state=WorkingInteractionState(
            last_action=ActionVerb.APPROACH,
            last_outcome_status=ActionStatus.REJECTED_OUT_OF_RANGE,
            ticks_since_action=1,
        ),
    )
    b_ok = brain.encoder.encode([obs_ok])
    b_fail = brain.encoder.encode([obs_fail])
    f_ok = brain.speech_features(b_ok)
    f_fail = brain.speech_features(b_fail)
    hidden = torch.randn(1, brain.d_model)

    # Legacy mode (speech_ground_fusion_enabled == False): identical output even with differing working vectors
    motor_before = brain.forward_prefix_and_text(b_ok)
    assert torch.equal(
        brain.speech_logits(hidden, f_ok, working_vector=b_ok.working_vector),
        brain.speech_logits(hidden, f_ok),
    )

    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_channel_gate.enabled.fill_(True)
        brain.speech_ground_fusion_enabled.fill_(True)
        brain.speech_ground_fusion["out"].weight.normal_(std=0.25)

    logits_ok = brain.speech_logits(hidden, f_ok, working_vector=b_ok.working_vector)
    logits_fail = brain.speech_logits(hidden, f_fail, working_vector=b_fail.working_vector)
    assert not torch.allclose(logits_ok, logits_fail)
    assert torch.isfinite(logits_ok).all() and torch.isfinite(logits_fail).all()

    motor_after = brain.forward_prefix_and_text(b_ok)
    assert all(torch.equal(a, b) for a, b in zip(motor_before, motor_after))


def test_speech_grounded_v2_adapter_preserves_motor_and_grounds_body():
    import pytest
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint

    repo_root = Path(__file__).resolve().parents[2]
    v2_path = repo_root / "mochi" / "adapters" / "speech_grounded_v2.pt"
    if not v2_path.exists():
        pytest.skip("speech_grounded_v2.pt not present")
    try:
        ckpt = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    except Exception:
        pytest.skip("Base mvp-0.11 checkpoint not present locally")

    brain_base = MochiCausalBrain(device="cpu", seed=123)
    brain_base.load_bridge_checkpoint(ckpt)
    brain_base.eval()

    brain_v2 = MochiCausalBrain(device="cpu", seed=123)
    brain_v2.load_bridge_checkpoint(ckpt)
    brain_v2.load_speech_adapter(v2_path)
    brain_v2.eval()

    obs_hungry = Observation(
        tick=5,
        body_state=BodyState(energy=0.55, hunger=0.80, fatigue=0.15, curiosity=0.55),
        perceived_entities=[],
    )
    obs_full = Observation(
        tick=5,
        body_state=BodyState(energy=0.85, hunger=0.12, fatigue=0.15, curiosity=0.55),
        perceived_entities=[],
    )
    batch = brain_base.encoder.encode([obs_hungry])
    with torch.no_grad():
        m_base = brain_base.forward_prefix_and_text(batch)
        m_v2 = brain_v2.forward_prefix_and_text(batch)
    for a, b in zip(m_base, m_v2):
        assert float((a - b).abs().max().item()) == 0.0

    for ob, expect in ((obs_hungry, "yes"), (obs_full, "no")):
        brain_v2.context.clear()
        brain_v2.context.append_text("Caretaker: Are you hungry?\nMochi:", brain_v2.tokenizer)
        reply = brain_v2.generate_grounded_speech(
            ob, max_new_tokens=16, temperature=0.0, current_question="Are you hungry?"
        )
        assert expect in reply.lower(), f"Expected {expect!r} in {reply!r}"
    assert not bool(brain_v2.speech_shift_gate.enabled)


def test_speech_shift_gate_modulates_sensory_without_motor_drift():
    brain = _tiny_brain()
    obs = _obs(ShapeType.SQUARE, ColorType.BLUE)
    batch = brain.encoder.encode([obs])
    feats = brain.speech_features(batch)
    hidden = torch.randn(1, brain.d_model)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_channel_gate.enabled.fill_(True)
        brain.speech_ground_fusion_enabled.fill_(True)
        brain.speech_ground_head[2].weight.normal_(std=0.2)
        brain.speech_ground_fusion["out"].weight.normal_(std=0.2)

        assert not bool(brain.speech_shift_gate.enabled)
        ungated = brain.speech_logits(hidden, feats, working_vector=batch.working_vector)
        motor_before = brain.forward_prefix_and_text(batch)

        # Force gate -> ~0 via negative output bias: removes (grounded + fusion_delta) shift
        brain.speech_shift_gate.enabled.fill_(True)
        brain.speech_shift_gate[2].weight.zero_()
        brain.speech_shift_gate[2].bias.fill_(-20.0)
        closed_logits = brain.speech_logits(hidden, feats, working_vector=batch.working_vector)
        delta_only = brain.model.get_output_embeddings()(
            hidden + brain.speech_readout[2](brain.speech_readout[1](brain.speech_readout[0](hidden)))
        )
        assert torch.allclose(closed_logits, delta_only, atol=1e-4)
        assert not torch.allclose(closed_logits, ungated)

        # Force gate -> ~1 via positive output bias: reproduces ungated logits
        brain.speech_shift_gate[2].bias.fill_(20.0)
        open_logits = brain.speech_logits(hidden, feats, working_vector=batch.working_vector)
        assert torch.allclose(open_logits, ungated, atol=1e-4)

        # Explicit turn-level shift_scale override zeroes sensory shift even when gate bias is open
        override_closed = brain.speech_logits(
            hidden, feats, working_vector=batch.working_vector, shift_scale=torch.zeros((1, 1))
        )
        assert torch.allclose(override_closed, delta_only, atol=1e-4)

        motor_after = brain.forward_prefix_and_text(batch)
        assert all(torch.equal(a, b) for a, b in zip(motor_before, motor_after))


def test_speech_grounded_v3_adapter_preserves_motor_and_uncertainty():
    import pytest
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint

    repo_root = Path(__file__).resolve().parents[2]
    v3_path = repo_root / "mochi" / "adapters" / "speech_grounded_v3.pt"
    if not v3_path.exists():
        pytest.skip("speech_grounded_v3.pt not present")
    try:
        ckpt = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    except Exception:
        pytest.skip("Base mvp-0.11 checkpoint not present locally")

    brain_base = MochiCausalBrain(device="cpu", seed=123)
    brain_base.load_bridge_checkpoint(ckpt)
    brain_base.eval()

    brain_v3 = MochiCausalBrain(device="cpu", seed=123)
    brain_v3.load_bridge_checkpoint(ckpt)
    brain_v3.load_speech_adapter(v3_path)
    brain_v3.eval()

    obs_hungry = Observation(
        tick=5,
        body_state=BodyState(energy=0.55, hunger=0.80, fatigue=0.15, curiosity=0.55),
        perceived_entities=[],
    )
    obs_full = Observation(
        tick=5,
        body_state=BodyState(energy=0.85, hunger=0.12, fatigue=0.15, curiosity=0.55),
        perceived_entities=[],
    )
    batch = brain_base.encoder.encode([obs_hungry])
    with torch.no_grad():
        m_base = brain_base.forward_prefix_and_text(batch)
        m_v3 = brain_v3.forward_prefix_and_text(batch)
    for a, b in zip(m_base, m_v3):
        assert float((a - b).abs().max().item()) == 0.0

    assert bool(brain_v3.speech_shift_gate.enabled)
    for ob, expect in ((obs_hungry, "yes"), (obs_full, "no")):
        brain_v3.context.clear()
        brain_v3.context.append_text("Caretaker: Are you hungry?\nMochi:", brain_v3.tokenizer)
        reply = brain_v3.generate_grounded_speech(
            ob, max_new_tokens=16, temperature=0.0, current_question="Are you hungry?"
        )
        assert expect in reply.lower(), f"Expected {expect!r} in {reply!r}"

    brain_v3.context.clear()
    brain_v3.context.append_text("Caretaker: Who invented the telescope?\nMochi:", brain_v3.tokenizer)
    oot_reply = brain_v3.generate_grounded_speech(
        obs_hungry, max_new_tokens=16, temperature=0.0, current_question="Who invented the telescope?"
    ).lower()
    assert ("not sure" in oot_reply) or ("do not know" in oot_reply), f"Unexpected OOD reply: {oot_reply!r}"





"""Tests for MochiCausalBrain, non-linguistic structured prefixes, and action safety."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.causal import MochiCausalBrain, RollingInteractionContext
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.perception.encoder import SensoryEncoder
from mochi.perception.observation import Observation, PerceivedEntity


def get_tiny_test_causal_brain() -> MochiCausalBrain:
    """Helper creating a lightweight 2-layer causal brain for instant CPU unit tests."""
    tiny_cfg = GPT2Config(
        vocab_size=500,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return MochiCausalBrain(config=tiny_cfg, max_entities=4, device="cpu", seed=42)


def test_causal_brain_instantiation_and_device():
    """Verify clean instantiation on CPU with parameter counts."""
    brain = get_tiny_test_causal_brain()
    assert brain.device == torch.device("cpu")
    assert brain.parameter_count() > 10000

    for param in brain.parameters():
        assert param.device == torch.device("cpu")


def test_dialogue_padding_keeps_single_example_query_positions():
    """A short utterance must have the same logits alone and in a longer-text batch."""
    brain = get_tiny_test_causal_brain()
    obs = Observation(body_state=BodyState(energy=0.4, hunger=0.8), perceived_entities=[])
    with torch.no_grad():
        alone = brain.forward_prefix_and_text(
            brain.encoder.encode([obs]), text_ids=torch.tensor([[1, 2]]),
        )
        batched = brain.forward_prefix_and_text(
            brain.encoder.encode([obs, obs]),
            text_ids=torch.tensor([[0, 0, 1, 2], [3, 4, 5, 6]]),
            text_mask=torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]),
        )
    assert torch.allclose(alone[0][0], batched[0][0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(alone[1][0], batched[1][0], atol=1e-5, rtol=1e-5)
    batch = brain.encoder.encode([obs])
    prefix, mask, positions = brain.build_prefix_inputs(batch, torch.tensor([[1, 2]]))
    with torch.no_grad():
        reference = brain.model(inputs_embeds=prefix, attention_mask=mask,
                                position_ids=positions, output_hidden_states=True)
    assert torch.equal(alone[2], reference.hidden_states[-1])


def test_approach_can_leave_an_unrelated_contact_for_preferred_target():
    from mochi.brain.selection import OrganismActionSelector
    from mochi.perception.observation import CaretakerGesture, CaretakerPercept
    contact = PerceivedEntity(
        id="contact", shape=ShapeType.STAR, color=ColorType.BLUE, entity_type=EntityType.TOY,
        rel_x=.1, rel_y=0., distance=.1,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    farther = PerceivedEntity(
        id="preferred", shape=ShapeType.CIRCLE, color=ColorType.RED, entity_type=EntityType.TOY,
        rel_x=.6, rel_y=0., distance=.6,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    observation = Observation(body_state=BodyState(hunger=.8), perceived_entities=[contact, farther],
                              caretaker=CaretakerPercept(present=True, gesture_type=CaretakerGesture.POINT,
                                                         pointed_entity_id="preferred"))
    verbs = list(ActionVerb)
    logits = torch.zeros(1, len(verbs))
    logits[0, verbs.index(ActionVerb.APPROACH)] = 20.
    selector = OrganismActionSelector(verbs, p_base=0., w_curiosity=0., w_hunger=0.)
    action, telemetry = selector.select_action(logits, torch.tensor([[-20., 0., 20.]]),
                                              observation, ["contact", "preferred"])
    assert action == Action(ActionVerb.APPROACH, "preferred")
    assert telemetry.valid_verb_mask["approach"] is True
    unpointed = Observation(body_state=observation.body_state, perceived_entities=[contact, farther])
    _, control = selector.select_action(logits, torch.tensor([[-20., 0., 20.]]),
                                        unpointed, ["contact", "preferred"])
    assert control.valid_verb_mask["approach"] is False


def test_pointed_visible_cue_drives_memory_retrieval_before_nearest():
    from dataclasses import replace
    from mochi.memory.engram import build_retrieval_key
    from mochi.perception.observation import CaretakerGesture, CaretakerPercept
    near = PerceivedEntity(id="near", shape=ShapeType.STAR, color=ColorType.BLUE,
                           entity_type=EntityType.TOY, rel_x=.1, rel_y=0., distance=.1,
                           is_edible=False, is_movable=True, is_inspectable=True)
    far = PerceivedEntity(id="pointed", shape=ShapeType.CIRCLE, color=ColorType.RED,
                          entity_type=EntityType.TOY, rel_x=.6, rel_y=0., distance=.6,
                          is_edible=False, is_movable=True, is_inspectable=True)
    observation = Observation(body_state=BodyState(hunger=.8), perceived_entities=[near, far],
                              caretaker=CaretakerPercept(present=True, gesture_type=CaretakerGesture.POINT,
                                                         pointed_entity_id="pointed"))
    assert build_retrieval_key(observation) == build_retrieval_key(observation, target_entity=far)
    observation = replace(observation, caretaker=replace(observation.caretaker, pointed_entity_id=None,
                                                        pointed_entity_slot=1))
    assert build_retrieval_key(observation) == build_retrieval_key(observation, target_entity=far)
    observation = replace(observation, caretaker=replace(observation.caretaker, pointed_entity_slot=-1))
    assert build_retrieval_key(observation) == build_retrieval_key(observation, target_entity=near)
    observation = replace(observation, attended_target_id="near",
                          caretaker=replace(observation.caretaker, pointed_entity_id="pointed"))
    assert build_retrieval_key(observation) == build_retrieval_key(observation, target_entity=near)


def test_inspection_cooldown_preserves_new_distant_targets_and_neural_next_choice(monkeypatch):
    from dataclasses import replace
    from mochi.brain.selection import OrganismActionSelector, compute_valid_action_mask
    from mochi.perception.working_state import WorkingInteractionState
    entity = PerceivedEntity(id='visible', shape=ShapeType.STAR, color=ColorType.BLUE,
                             entity_type=EntityType.TOY, rel_x=.1, rel_y=0., distance=.1,
                             is_edible=False, is_movable=True, is_inspectable=True)
    working = WorkingInteractionState(last_action=ActionVerb.LOOK, recently_inspected=True,
                                      last_target_shape=ShapeType.STAR, last_target_color=ColorType.BLUE)
    obs = Observation(body_state=BodyState(hunger=.8), perceived_entities=[entity], working_state=working)
    verbs = list(ActionVerb)
    assert not compute_valid_action_mask(obs, verbs, preferred_target_id='visible')[verbs.index(ActionVerb.LOOK)]
    for control in (
        replace(obs, perceived_entities=[replace(entity, shape=ShapeType.CIRCLE)]),
        replace(obs, perceived_entities=[replace(entity, distance=2., rel_x=2.)]),
        replace(obs, working_state=replace(working, recently_inspected=False)),
        replace(obs, working_state=replace(working, ticks_since_action=2)),
        replace(obs, working_state=replace(working, last_action=ActionVerb.EAT)),
    ):
        assert compute_valid_action_mask(control, verbs, preferred_target_id='visible')[verbs.index(ActionVerb.LOOK)]
    selector = OrganismActionSelector(verbs, p_base=0., w_curiosity=0., w_hunger=0.)
    for preferred in (ActionVerb.EAT, ActionVerb.PUSH):
        logits = torch.zeros(1, len(verbs))
        logits[0, verbs.index(ActionVerb.LOOK)] = 20.
        logits[0, verbs.index(preferred)] = 15.
        action, telemetry = selector.select_action(logits, torch.tensor([[-20., 20.]]), obs, ['visible'])
        assert action.verb == preferred
        assert telemetry.raw_verb_probs['look'] > telemetry.raw_verb_probs[preferred.value]
    brain = get_tiny_test_causal_brain()
    brain.action_selector = selector
    targets = torch.tensor([[200., 20., -1e9, -1e9, -1e9]])
    monkeypatch.setattr(brain, 'forward_prefix_and_text', lambda *args, **kwargs: (logits, targets, None))
    action = brain.decide(obs)
    rng_before = selector.rng.getstate()
    replay = brain.get_action_probabilities(obs)
    assert replay['selected_verb'] == action.verb.value == 'push'
    assert replay['selected_target_id'] == action.target_id == 'visible'
    assert replay['valid_verb_mask']['look'] is False
    assert selector.rng.getstate() == rng_before


def test_invariant_visually_identical_entities_produce_identical_prefix_embeddings():
    """CRITICAL INVARIANT TEST:
    Two visually identical entities with different hidden simulator meanings
    must produce identical sensory prefix embeddings before interaction/history
    provides evidence distinguishing them.
    """
    brain = get_tiny_test_causal_brain()
    encoder = SensoryEncoder(max_entities=2)

    # Identical observable traits (shape, color, relative geometry)
    observable_kwargs = dict(
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        rel_x=2.0,
        rel_y=1.0,
        distance=2.236,
    )

    # Entity A: Food with high nutrition
    food_entity = PerceivedEntity(
        id="sweet_berry",
        entity_type=EntityType.FOOD,
        is_edible=True,
        is_movable=True,
        is_inspectable=True,
        **observable_kwargs,
    )

    # Entity B: Inedible Toy block
    toy_entity = PerceivedEntity(
        id="painted_rock",
        entity_type=EntityType.TOY,
        is_edible=False,
        is_movable=False,
        is_inspectable=False,
        **observable_kwargs,
    )

    body = BodyState(energy=0.8, hunger=0.2)
    obs_food = Observation(body_state=body, perceived_entities=[food_entity])
    obs_toy = Observation(body_state=body, perceived_entities=[toy_entity])

    batch_food = encoder.encode([obs_food])
    batch_toy = encoder.encode([obs_toy])

    # Project through EntityPrefixProjector
    with torch.no_grad():
        emb_food = brain.entity_projector(
            batch_food.shape_ids, batch_food.color_ids, batch_food.spatial_features
        )
        emb_toy = brain.entity_projector(
            batch_toy.shape_ids, batch_toy.color_ids, batch_toy.spatial_features
        )

    # MUST be bit-exact equal!
    assert torch.allclose(emb_food, emb_toy, atol=1e-7), (
        "Invariant violated: EntityPrefixProjector leaked hidden simulator semantics!"
    )


def test_structured_prefix_forward_and_action_pointer_bounds():
    """Verify multimodal causal forward pass with text and entity pointer masking."""
    brain = get_tiny_test_causal_brain()

    obs = Observation(
        body_state=BodyState(energy=0.7, hunger=0.3),
        perceived_entities=[
            PerceivedEntity(
                id="target_alpha",
                shape=ShapeType.STAR,
                color=ColorType.BLUE,
                entity_type=EntityType.TOY,
                rel_x=1.5,
                rel_y=0.5,
                distance=1.58,
                is_edible=False,
                is_movable=True,
                is_inspectable=True,
            )
        ],
    )

    batch = brain.encoder.encode([obs])
    dummy_text_ids = torch.tensor([[10, 25, 42]], dtype=torch.long)

    verb_logits, target_logits, last_hidden = brain.forward_prefix_and_text(batch, dummy_text_ids)

    # Verb logits: [B, 5]
    assert verb_logits.shape == (1, len(ActionVerb))
    # Target logits: [B, 1 + max_entities] = [1, 5]
    assert target_logits.shape == (1, 5)

    # Inactive slots (indices 2, 3, 4 -> slot 1, 2, 3) must be masked to -1e9
    assert target_logits[0, 2].item() < -1e8
    assert target_logits[0, 3].item() < -1e8
    assert target_logits[0, 4].item() < -1e8

    # decide() returns typed Action
    action = brain.decide(obs)
    assert isinstance(action, Action)
    assert isinstance(action.verb, ActionVerb)
    if action.target_id is not None:
        assert action.target_id == "target_alpha"


def test_rolling_interaction_context():
    """Verify bounded rolling context window management."""
    ctx = RollingInteractionContext(max_tokens=6)
    ctx.append_tokens([1, 2, 3])
    assert len(ctx) == 3

    ctx.append_tokens([4, 5, 6, 7, 8])
    assert len(ctx) == 6
    assert ctx.token_ids == [3, 4, 5, 6, 7, 8]  # Oldest dropped

    ctx.clear()
    assert len(ctx) == 0


def test_causal_brain_save_load_weights_cpu(tmp_path: Path):
    """Verify safe CPU persistence of causal brain parameters."""
    brain = get_tiny_test_causal_brain()
    ckpt_path = tmp_path / "causal_weights.pt"
    brain.save_weights(ckpt_path)

    assert ckpt_path.exists()

    brain_loaded = get_tiny_test_causal_brain()
    brain_loaded.load_weights(ckpt_path, map_location="cpu")

    for p1, p2 in zip(brain.parameters(), brain_loaded.parameters()):
        assert torch.allclose(p1, p2)
        assert p2.device == torch.device("cpu")


def test_vocal_head_changes_first_token_only_and_leaves_motor_unchanged(monkeypatch):
    brain = get_tiny_test_causal_brain()
    obs = Observation(body_state=BodyState(hunger=.8), perceived_entities=[])
    batch = brain.encoder.encode([obs])
    before = brain.forward_prefix_and_text(batch)
    with torch.no_grad():
        brain.speech_start_head.token_ids.copy_(torch.tensor([1, 2, 3]))
        brain.speech_start_head[2].bias.copy_(torch.tensor([10000., 0., 0.]))
    after = brain.forward_prefix_and_text(batch)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    calls = []

    def forward(**kwargs):
        calls.append(kwargs)
        logits = torch.zeros(1, kwargs['inputs_embeds'].size(1), 500)
        logits[:, -1, 0] = 20.  # The frozen LM supplies EOS after the first token.
        return SimpleNamespace(logits=logits)

    brain.tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda ids, **kwargs: 'word' if ids == [1] else '')
    monkeypatch.setattr(brain.model, 'forward', forward)
    assert brain.generate_grounded_speech(obs, temperature=0, max_new_tokens=3) == 'word'
    assert len(calls) == 2
    calls.clear()
    with torch.no_grad():
        brain.speech_start_head.vocabulary_only.fill_(True)
        brain.speech_start_head[2].bias.copy_(torch.tensor([1., 0., 0.]))
    # Even a larger ancestral EOS score cannot change the classified first word;
    # the second token still uses the untouched ancestral EOS score.
    assert brain.generate_grounded_speech(obs, temperature=0, max_new_tokens=3) == 'word'
    assert len(calls) == 2


@pytest.mark.parametrize('historical', [False, True])
def test_vocal_head_invalid_token_ids_fail_atomically_and_legacy_load_disables_it(tmp_path, historical):
    from mochi.brain.causal import load_historical_bridge_checkpoint
    brain = get_tiny_test_causal_brain()
    path = tmp_path/'voice.pt'
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload['speech_start_head'].pop('vocabulary_only')  # Older first-token bias checkpoints.
    payload['speech_start_head']['token_ids'] = torch.tensor([1, 1, 501])
    payload['verb_head']['weight'] += 1.  # A late voice failure must not apply this.
    torch.save(payload, path)
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    load = (lambda: load_historical_bridge_checkpoint(brain, path)) if historical else (lambda: brain.load_bridge_checkpoint(path))
    with pytest.raises(ValueError, match='speech_start_head.token_ids'):
        load()
    assert all(torch.equal(v, brain.state_dict()[k]) for k, v in before.items())
    payload.pop('speech_start_head')
    torch.save(payload, path)
    with torch.no_grad():
        brain.speech_start_head.token_ids.copy_(torch.tensor([1, 2, 3]))
        brain.speech_start_head[2].bias.fill_(1000.)
    load()
    assert (brain.speech_start_head.token_ids == -1).all()
    assert not brain.speech_start_head[2].bias.any()


def test_speech_readout_changes_words_but_not_motor_or_ancestor():
    brain = get_tiny_test_causal_brain()
    obs = Observation(body_state=BodyState(hunger=.8), perceived_entities=[])
    batch = brain.encoder.encode([obs])
    with torch.no_grad():
        motor = brain.forward_prefix_and_text(batch)
        language = brain.model(torch.tensor([[1, 2, 3]])).logits.clone()
        embedding = brain.model.get_output_embeddings().weight
        target = int(embedding.norm(dim=1).argmax())
        brain.speech_readout[2].bias.copy_(embedding[target] * 100000)
        brain.speech_readout.enabled.fill_(True)
    brain.tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda ids, **kw: str(ids))
    assert brain.generate_grounded_speech(obs, temperature=0, max_new_tokens=1) == ('' if target == 0 else str([target]))
    after = brain.forward_prefix_and_text(batch)
    assert all(torch.equal(a, b) for a, b in zip(motor, after))
    assert torch.equal(language, brain.model(torch.tensor([[1, 2, 3]])).logits)


def test_speech_readout_loader_is_atomic_and_legacy_disables_it(tmp_path):
    brain = get_tiny_test_causal_brain()
    path = tmp_path / 'bridge.pt'
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload['speech_readout']['2.weight'][0, 0] = float('nan')
    bad = tmp_path / 'bad.pt'
    torch.save(payload, bad)
    before = {n: p.detach().clone() for n, p in brain.named_parameters()}
    with pytest.raises(ValueError, match='speech_readout'):
        brain.load_bridge_checkpoint(bad)
    assert all(torch.equal(p, before[n]) for n, p in brain.named_parameters())
    payload = torch.load(path, weights_only=True)
    payload.pop('speech_readout')
    old = tmp_path / 'old.pt'
    torch.save(payload, old)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout[2].bias.fill_(5)
    brain.load_bridge_checkpoint(old)
    assert not bool(brain.speech_readout.enabled)
    assert torch.count_nonzero(brain.speech_readout[2].bias) == 0


def test_cached_speech_readout_loss_and_gradients_match_full_prefix():
    from mochi.experiments.terrarium_speech_query import hidden_targets, loss
    import torch.nn.functional as F

    brain = get_tiny_test_causal_brain()
    brain.tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **kw: [ord(c) % 499 + 1 for c in text])
    for p in brain.parameters():
        p.requires_grad_(False)
    brain.speech_readout.requires_grad_(True)
    brain.speech_readout_conditioner.requires_grad_(True)
    brain.speech_body_conditioner.requires_grad_(True)
    brain.speech_utterance_conditioner.requires_grad_(True)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout[2].weight.normal_(std=.01)
        brain.speech_readout_conditioner.weight.normal_(std=.01)
        brain.speech_body_conditioner[2].weight.normal_(std=.01)
        brain.speech_utterance_conditioner.weight.normal_(std=.01)
    samples = [{'observation':Observation(body_state=BodyState(hunger=h)),
                'text':text,'question':text,'previous_question':'Hi','target':target} for h, text, target in
               [(.2,'Hi','Hi!'),(.8,'Hungry?','Yes.')]]
    full = loss(brain, samples)
    full.backward()
    parameters = (list(brain.speech_readout.parameters()) + list(brain.speech_readout_conditioner.parameters())
                  + list(brain.speech_body_conditioner.parameters()) + list(brain.speech_utterance_conditioner.parameters()))
    gradients = [p.grad.clone() for p in parameters]
    brain.zero_grad(set_to_none=True)
    with torch.no_grad():
        hidden, labels = hidden_targets(brain, samples)
        sensory = brain.speech_features(brain.encoder.encode([s['observation'] for s in samples]))
        keep = labels != -100
        sensory = sensory[:, None, :].expand(-1, hidden.size(1), -1)[keep]
        utterances = brain.speech_utterance_features(samples)
        utterances = utterances[:, None, :].expand(-1, hidden.size(1), -1)[keep]
        hidden, labels = hidden[keep], labels[keep]
    cached = F.cross_entropy(brain.speech_logits(hidden, sensory, utterances), labels)
    cached.backward()
    assert torch.allclose(full, cached, atol=1e-6, rtol=1e-6)
    for p, expected in zip(parameters, gradients):
        assert torch.allclose(p.grad, expected, atol=1e-5, rtol=1e-5)
    assert all(p.grad is None for p in brain.model.parameters())


def test_speech_conditioner_uses_observables_and_masks_empty_slots():
    from dataclasses import replace

    brain = get_tiny_test_causal_brain()
    entity = PerceivedEntity(id='object', shape=ShapeType.STAR, color=ColorType.BLUE,
        entity_type=EntityType.TOY, rel_x=.2, rel_y=0, distance=.2,
        is_edible=False, is_movable=True, is_inspectable=True)
    hidden_changed = replace(entity, entity_type=EntityType.FOOD,
        is_edible=True, is_movable=False, is_inspectable=False)
    a = brain.speech_features(brain.encoder.encode([Observation(body_state=BodyState(), perceived_entities=[entity])]))
    b = brain.speech_features(brain.encoder.encode([Observation(body_state=BodyState(), perceived_entities=[hidden_changed])]))
    assert torch.equal(a, b)
    assert torch.count_nonzero(a[:, 4+11:4+4*11]) == 0
    visible_changed = replace(entity, shape=ShapeType.CIRCLE)
    c = brain.speech_features(brain.encoder.encode([Observation(body_state=BodyState(), perceived_entities=[visible_changed])]))
    assert not torch.equal(a, c)


def test_native_text_query_changes_speech_prefix_only_and_legacy_defaults_false(tmp_path):
    brain = get_tiny_test_causal_brain()
    obs = Observation(body_state=BodyState(hunger=.8))
    batch = brain.encoder.encode([obs])
    text = torch.tensor([[10, 11, 12]])
    motor = brain.forward_prefix_and_text(batch, text_ids=text)
    old = brain.build_prefix_inputs(batch, text_ids=text, query_type='speech')
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout.use_text_query.fill_(True)
    native = brain.build_prefix_inputs(batch, text_ids=text, query_type='speech')
    assert all(torch.equal(a[:, :-1], b) for a, b in zip(old, native))
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(batch, text_ids=text)))
    # Without dialogue, the fallback speech query remains present.
    empty = brain.build_prefix_inputs(batch, query_type='speech')
    assert empty[0].shape[1] == native[0].shape[1] - text.shape[1] + 1
    path = tmp_path / 'bridge.pt'
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload['speech_readout'].pop('use_text_query')
    torch.save(payload, path)
    brain.load_bridge_checkpoint(path)
    assert not bool(brain.speech_readout.use_text_query)


def test_nonlinear_body_conditioner_affects_speech_only_and_old_load_zeros_it(tmp_path):
    brain = get_tiny_test_causal_brain()
    with torch.no_grad():
        brain.speech_readout[2].weight.normal_()
        # Conditioners reach the logits through the grounded bias head; its
        # zero-initialized output layer must be nonzero to observe their effect.
        brain.speech_ground_head[2].weight.normal_(std=.05)
    batch = brain.encoder.encode([Observation(body_state=BodyState(hunger=.8))])
    hidden = torch.randn(1, brain.d_model)
    features = brain.speech_features(batch)
    motor = brain.forward_prefix_and_text(batch)
    before = brain.speech_logits(hidden, features)
    path = tmp_path / 'older.pt'
    brain.save_bridge_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    payload.pop('speech_body_conditioner')
    torch.save(payload, path)
    with torch.no_grad():
        brain.speech_body_conditioner[2].weight.normal_()
    assert not torch.equal(before, brain.speech_logits(hidden, features))
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(batch)))
    brain.load_bridge_checkpoint(path)
    assert torch.count_nonzero(brain.speech_body_conditioner[2].weight) == 0
    assert torch.count_nonzero(brain.speech_body_conditioner[2].bias) == 0
    assert torch.equal(before, brain.speech_logits(hidden, features))


def test_attention_adapters_are_speech_only_differentiable_and_hooks_restore(tmp_path):
    brain = get_tiny_test_causal_brain()
    ids = torch.tensor([[10, 11, 12]])
    kwargs = {'input_ids': ids}
    batch = brain.encoder.encode([Observation(body_state=BodyState(hunger=.8))])
    motor = brain.forward_prefix_and_text(batch)
    raw = brain.model(ids).logits.detach().clone()
    before = brain.forward_speech_hidden(**kwargs).detach().clone()
    for p in brain.parameters():
        p.requires_grad_(False)
    brain.speech_attention_adapters.requires_grad_(True)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_attention_adapters.enabled.fill_(True)
    assert torch.equal(before, brain.forward_speech_hidden(**kwargs))
    older = tmp_path / 'older.pt'
    brain.save_bridge_checkpoint(older)
    payload = torch.load(older, weights_only=True)
    payload.pop('speech_attention_adapters')
    torch.save(payload, older)
    with torch.no_grad():
        for adapter in brain.speech_attention_adapters:
            adapter[1].weight.normal_(std=.02)
    speech = brain.forward_speech_hidden(**kwargs)
    assert not torch.equal(before, speech)
    speech[..., 0].sum().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in brain.speech_attention_adapters.parameters())
    assert all(p.grad is None for p in brain.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(motor, brain.forward_prefix_and_text(batch)))
    assert torch.equal(raw, brain.model(ids).logits)
    layers = brain.model.base_model.h[-len(brain.speech_attention_adapters):]
    assert all(not layer.attn.c_attn._forward_hooks for layer in layers)
    from unittest.mock import patch
    with patch.object(brain.model.base_model, 'forward', side_effect=RuntimeError('test failure')):
        with pytest.raises(RuntimeError, match='test failure'):
            brain.forward_speech_hidden(**kwargs)
    assert all(not layer.attn.c_attn._forward_hooks for layer in layers)
    current = tmp_path / 'current.pt'
    brain.save_bridge_checkpoint(current)
    brain.load_bridge_checkpoint(current)
    assert torch.equal(speech.detach(), brain.forward_speech_hidden(**kwargs))
    brain.load_bridge_checkpoint(older)
    assert not bool(brain.speech_attention_adapters.enabled)
    assert torch.equal(before, brain.forward_speech_hidden(**kwargs))


def test_attention_adapter_context_does_not_leak_to_concurrent_raw_forward():
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    brain = get_tiny_test_causal_brain()
    ids = torch.tensor([[10, 11, 12]])
    original = brain.model.base_model.forward
    raw = original(input_ids=ids).last_hidden_state.detach().clone()
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_attention_adapters.enabled.fill_(True)
        for adapter in brain.speech_attention_adapters:
            adapter[1].weight.normal_(std=.02)
    with ThreadPoolExecutor(max_workers=1) as pool:
        def checked_forward(**kwargs):
            concurrent = pool.submit(lambda: original(input_ids=ids).last_hidden_state).result()
            assert torch.equal(raw, concurrent)
            return original(**kwargs)
        with patch.object(brain.model.base_model, 'forward', side_effect=checked_forward):
            speech = brain.forward_speech_hidden(input_ids=ids)
    assert not torch.equal(raw, speech)
    assert torch.equal(raw, original(input_ids=ids).last_hidden_state)


def test_actual_utterance_features_are_ordered_speech_only_and_old_load_zeros(tmp_path):
    brain = get_tiny_test_causal_brain()
    brain.tokenizer = SimpleNamespace(encode=lambda text, **kw: [ord(c)%499+1 for c in text])
    with torch.no_grad():
        brain.speech_readout[2].weight.normal_(std=.01)
        brain.speech_ground_head[2].weight.normal_(std=.05)
    spoken = brain.speech_utterance_features([
        {'question':'Hi!', 'previous_question':'Hungry?'},
        {'question':'Hungry?', 'previous_question':'Hi!'}])
    d=brain.d_model
    assert torch.equal(spoken[0,:d],spoken[1,d:])
    assert torch.equal(spoken[0,d:],spoken[1,:d])
    assert not torch.equal(spoken[0],spoken[1])
    assert torch.count_nonzero(brain.speech_utterance_features([{}]))==0
    batch=brain.encoder.encode([Observation(body_state=BodyState(hunger=.8))])
    sensory=brain.speech_features(batch);h=torch.randn(1,d)
    motor=brain.forward_prefix_and_text(batch)
    before=brain.speech_logits(h,sensory,spoken[:1])
    old=tmp_path/'old.pt';brain.save_bridge_checkpoint(old)
    payload=torch.load(old,weights_only=True);payload.pop('speech_utterance_conditioner');torch.save(payload,old)
    with torch.no_grad():brain.speech_utterance_conditioner.weight.normal_(std=.05)
    assert not torch.equal(before,brain.speech_logits(h,sensory,spoken[:1]))
    assert all(torch.equal(a,b) for a,b in zip(motor,brain.forward_prefix_and_text(batch)))
    brain.load_bridge_checkpoint(old)
    assert torch.count_nonzero(brain.speech_utterance_conditioner.weight)==0
    assert torch.equal(before,brain.speech_logits(h,sensory,spoken[:1]))


def test_care_body_features_are_optional_speech_only_and_checkpointed(tmp_path):
    import pytest
    brain=get_tiny_test_causal_brain()
    batch=brain.encoder.encode([Observation(body_state=BodyState(hunger=.65,fatigue=.84))])
    features=brain.speech_features(batch);hidden=torch.randn(1,brain.d_model)
    with torch.no_grad():
        brain.speech_readout.enabled.fill_(True)
        brain.speech_readout[2].weight.normal_(std=.01)
        brain.speech_ground_head[2].weight.normal_(std=.05)
        brain.speech_body_conditioner[2].weight.normal_(std=.02)
    motor=brain.forward_prefix_and_text(batch)
    original=brain.speech_logits(hidden,features)
    with torch.no_grad(): brain.speech_start_head[0].bias.add_(2)
    assert torch.equal(original,brain.speech_logits(hidden,features))
    legacy=tmp_path/'legacy.pt';brain.save_bridge_checkpoint(legacy)
    payload=torch.load(legacy,weights_only=True)
    payload['speech_readout'].pop('use_care_body_features')
    payload['speech_readout'].pop('use_care_body_categories');torch.save(payload,legacy)
    brain.speech_readout.use_care_body_features.fill_(True)
    spoken=brain.speech_logits(hidden,features)
    assert not torch.equal(original,spoken)
    assert all(torch.equal(a,b) for a,b in zip(motor,brain.forward_prefix_and_text(batch)))
    modern=tmp_path/'modern.pt';brain.save_bridge_checkpoint(modern)
    brain.load_bridge_checkpoint(legacy)
    assert not bool(brain.speech_readout.use_care_body_features)
    assert torch.equal(original,brain.speech_logits(hidden,features))
    brain.load_bridge_checkpoint(modern)
    assert bool(brain.speech_readout.use_care_body_features)
    assert torch.equal(spoken,brain.speech_logits(hidden,features))
    bad=torch.load(modern,weights_only=True);bad.pop('speech_start_head')
    path=tmp_path/'bad.pt';torch.save(bad,path)
    before={k:v.clone() for k,v in brain.state_dict().items()}
    with pytest.raises(ValueError,match='require the body classifier'):
        brain.load_bridge_checkpoint(path)
    assert all(torch.equal(v,brain.state_dict()[k]) for k,v in before.items())


def test_body_categories_come_from_learned_classifier_and_retain_raw_drives(tmp_path):
    brain=get_tiny_test_causal_brain()
    bodies=torch.tensor([[.5,.8,.15,.25],[.5,.15,.9,.75]])
    with torch.no_grad():
        brain.speech_start_head[2].weight.zero_()
        brain.speech_start_head[2].bias.copy_(torch.tensor([-2.,5.,-2.]))
        brain.speech_readout.use_care_body_categories.fill_(True)
    features=brain.speech_body_features(bodies)
    assert features.shape==(2,16)
    # Even the low-fatigue example follows the model's output, not an oracle
    # threshold in the fixture builder or simulator.
    assert torch.equal(features[:,:3],torch.tensor([[0.,1.,0.],[0.,1.,0.]]))
    assert torch.equal(features[:,3:7],bodies)
    assert torch.count_nonzero(features[:,7:])==0
    path=tmp_path/'categories.pt';brain.save_bridge_checkpoint(path)
    brain.speech_readout.use_care_body_categories.fill_(False)
    brain.load_bridge_checkpoint(path)
    assert bool(brain.speech_readout.use_care_body_categories)
    assert torch.equal(features,brain.speech_body_features(bodies))
    with torch.no_grad():brain.speech_start_head[2].bias.copy_(torch.tensor([5.,-2.,-2.]))
    assert torch.equal(brain.speech_body_features(bodies)[:,:3],torch.tensor([[1.,0.,0.],[1.,0.,0.]]))

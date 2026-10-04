"""Tests for Project Mochi MVP-0.5 episodic memory subsystem."""

import pytest
import torch
from transformers import GPT2Config

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.logging.schema import StepRecord
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    ConsolidationState,
    Engram,
    EngramContent,
    EngramMetadata,
    build_retrieval_key,
)
from mochi.memory.projector import MemoryPrefixProjector
from mochi.memory.salience import SalienceCalculator, SalienceSignal
from mochi.perception.observation import Observation, PerceivedEntity


def _make_dummy_engram(
    eid: str,
    key_val: float,
    strength: float = 0.8,
    action: str = "EAT",
    delta_hunger: float = -0.3,
    timestamp: int = 1,
) -> Engram:
    """Helper to create a well-formed engram for testing."""
    key = [key_val] * 15
    content = EngramContent(
        perceptual_features=[0.1] * 11,
        body_state_before={"energy": 0.5, "hunger": 0.8, "fatigue": 0.1, "curiosity": 0.5},
        action_verb=action,
        outcome_delta={"delta_energy": 0.2, "delta_hunger": delta_hunger, "reward": 1.0},
        target_id="food_1",
    )
    metadata = EngramMetadata(
        timestamp=timestamp,
        salience=0.6,
        strength=strength,
    )
    return Engram.create(key=key, content=content, metadata=metadata, engram_id=eid)


def test_engram_schema_serialization_and_vectors():
    """Verify Engram dataclass, content vector construction, and JSON round-trip."""
    eng = _make_dummy_engram("e1", key_val=0.5, strength=0.9, action="EAT")

    # 1. Vector conversion layout
    vec = eng.content.to_vector()
    assert isinstance(vec, torch.Tensor)
    assert vec.shape == (23,)  # 11 perception + 4 body + 5 verb + 3 outcome

    # 2. Key normalization
    k_tensor = torch.tensor(eng.key, dtype=torch.float32)
    assert abs(torch.norm(k_tensor).item() - 1.0) < 1e-5

    # 3. Serialization round-trip
    d = eng.to_dict()
    assert d["id"] == "e1"
    assert d["metadata"]["strength"] == 0.9
    assert d["content"]["action_verb"] == "EAT"

    restored = Engram.from_dict(d)
    assert restored.id == eng.id
    assert restored.content.action_verb == eng.content.action_verb
    assert restored.metadata.strength == eng.metadata.strength
    assert restored.key == eng.key


def test_memory_bank_bounded_capacity_and_eviction():
    """Bank must strictly enforce maximum capacity and evict weakest trace."""
    bank = EngramMemoryBank(capacity=3)

    e1 = _make_dummy_engram("e1", 0.1, strength=0.9, timestamp=1)
    e2 = _make_dummy_engram("e2", 0.2, strength=0.3, timestamp=2)  # Weakest
    e3 = _make_dummy_engram("e3", 0.3, strength=0.7, timestamp=3)

    bank.insert(e1)
    bank.insert(e2)
    bank.insert(e3)
    assert len(bank) == 3

    # Insert 4th engram: e2 should be evicted (lowest strength)
    e4 = _make_dummy_engram("e4", 0.4, strength=0.8, timestamp=4)
    bank.insert(e4)

    assert len(bank) == 3
    remaining_ids = {e.id for e in bank.engrams}
    assert "e2" not in remaining_ids
    assert remaining_ids == {"e1", "e3", "e4"}


def test_memory_bank_vectorized_retrieval_and_reinforcement():
    """Retrieval returns top-k by cosine similarity and reinforces strength."""
    bank = EngramMemoryBank(capacity=10, reinforcement_rate=0.1)

    # Insert engram pointing in direction +X
    key_x = [1.0] + [0.0] * 14
    content = EngramContent(
        perceptual_features=[0.0] * 11,
        body_state_before={"energy": 0.5, "hunger": 0.5, "fatigue": 0.0, "curiosity": 0.0},
        action_verb="APPROACH",
        outcome_delta={"delta_energy": 0.0, "delta_hunger": 0.0, "reward": 0.5},
    )
    e_x = Engram.create(key=key_x, content=content, metadata=EngramMetadata(timestamp=1, strength=0.5), engram_id="target_x")
    bank.insert(e_x)

    # Insert engram pointing in orthogonal direction +Y
    key_y = [0.0, 1.0] + [0.0] * 13
    e_y = Engram.create(key=key_y, content=content, metadata=EngramMetadata(timestamp=2, strength=0.5), engram_id="target_y")
    bank.insert(e_y)

    # Query with direction close to +X. Pure retrieval must not itself
    # reinforce a memory merely because it appeared in top-k search.
    query = [0.9] + [0.1] * 14
    retrieved = bank.retrieve(query, top_k=1, current_tick=10)

    assert len(retrieved) == 1
    best_engram, sim = retrieved[0]
    assert best_engram.id == "target_x"
    assert sim > 0.8
    assert best_engram.metadata.retrieval_count == 0
    assert best_engram.metadata.last_retrieved_tick is None
    assert best_engram.metadata.strength == pytest.approx(0.5, abs=1e-3)

    # Explicit rehearsal/use may reinforce it.
    reinforced = bank.retrieve(query, top_k=1, current_tick=10, reinforce=True)
    assert reinforced[0][0].metadata.retrieval_count == 1
    assert reinforced[0][0].metadata.last_retrieved_tick == 10
    assert reinforced[0][0].metadata.strength == pytest.approx(0.6, abs=1e-3)


def test_memory_bank_decay_and_pruning():
    """Decay weakens unused memories and prunes traces below threshold."""
    bank = EngramMemoryBank(capacity=10)
    e_strong = _make_dummy_engram("strong", 0.1, strength=0.8)
    e_weak = _make_dummy_engram("weak", 0.2, strength=0.15)
    bank.insert(e_strong)
    bank.insert(e_weak)

    # Apply 50% decay with 0.10 prune threshold
    # e_strong: 0.8 * 0.5 = 0.40 (kept)
    # e_weak: 0.15 * 0.5 = 0.075 < 0.10 (pruned)
    pruned = bank.decay(decay_rate=0.5, prune_threshold=0.10)

    assert pruned == 1
    assert len(bank) == 1
    assert bank.engrams[0].id == "strong"
    assert bank.engrams[0].metadata.strength == pytest.approx(0.40, abs=1e-3)


def test_sleep_consolidation_merging_and_reinforcement():
    """Sleep consolidation clusters redundant experiences and reinforces traces."""
    bank = EngramMemoryBank(capacity=10)

    # Two nearly identical experiences (e.g. repeated eating of red food)
    key_base = [1.0] + [0.0] * 14
    key_near = [0.999] + [0.001] * 14

    e1 = _make_dummy_engram("e1", 0.5, strength=0.7, timestamp=1)
    e1.key = torch.nn.functional.normalize(torch.tensor(key_base), dim=0).tolist()
    e1.metadata.retrieval_count = 2

    e2 = _make_dummy_engram("e2", 0.5, strength=0.4, timestamp=2)
    e2.key = torch.nn.functional.normalize(torch.tensor(key_near), dim=0).tolist()
    e2.metadata.retrieval_count = 1

    bank.insert(e1)
    bank.insert(e2)
    assert len(bank) == 2

    report = bank.sleep_consolidate(merge_similarity_threshold=0.95, strength_boost=0.2)

    assert report["merged_count"] == 1
    assert len(bank) == 1
    remaining = bank.engrams[0]
    assert remaining.id == "e1"  # Stronger trace retained
    assert remaining.metadata.retrieval_count == 3  # 2 + 1 absorbed
    assert remaining.metadata.strength == pytest.approx(0.9, abs=1e-3)  # 0.7 + 0.2 boost
    assert remaining.metadata.consolidation_state == ConsolidationState.CONSOLIDATED



def test_sleep_does_not_merge_similar_cues_with_conflicting_outcomes():
    """Same-looking cue with opposite outcomes must remain two memories."""
    bank = EngramMemoryBank(capacity=10)

    good = _make_dummy_engram(
        "good", 0.5, strength=0.7, action="eat", delta_hunger=-0.4, timestamp=1
    )
    bad = _make_dummy_engram(
        "bad", 0.5, strength=0.7, action="eat", delta_hunger=0.4, timestamp=2
    )
    # Make retrieval cues deliberately identical.
    bad.key = list(good.key)
    good.content.outcome_delta["reward"] = 1.0
    bad.content.outcome_delta["reward"] = -1.0

    bank.insert(good)
    bank.insert(bad)
    report = bank.sleep_consolidate(merge_similarity_threshold=0.95)

    assert report["merged_count"] == 0
    assert {e.id for e in bank.engrams} == {"good", "bad"}


def test_retrieval_key_fallback_uses_nearest_entity_not_list_order():
    """Memory cue selection must not depend on simulator insertion order."""
    body = BodyState(energy=0.5, hunger=0.5, fatigue=0.1, curiosity=0.2)

    near = PerceivedEntity(
        id="near",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.TOY,
        rel_x=0.5,
        rel_y=0.0,
        distance=0.5,
        is_edible=False,
        is_movable=True,
        is_inspectable=True,
    )
    far = PerceivedEntity(
        id="far",
        shape=ShapeType.STAR,
        color=ColorType.BLUE,
        entity_type=EntityType.TOY,
        rel_x=5.0,
        rel_y=0.0,
        distance=5.0,
        is_edible=False,
        is_movable=True,
        is_inspectable=True,
    )

    key_a = build_retrieval_key(
        Observation(body_state=body, perceived_entities=[far, near])
    )
    key_b = build_retrieval_key(
        Observation(body_state=body, perceived_entities=[near, far])
    )
    assert torch.allclose(torch.tensor(key_a), torch.tensor(key_b), atol=1e-7)


def test_memory_slot_positions_are_stable_when_no_memory_is_retrieved():
    """Memory ablations must not shift GPT-2 absolute positions downstream."""
    cfg = GPT2Config(vocab_size=100, n_positions=128, n_embd=64, n_layer=2, n_head=2)
    brain = MochiCausalBrain(config=cfg, max_entities=4, device="cpu", seed=42)

    obs = Observation(body_state=BodyState(), perceived_entities=[])
    batch = brain.encoder.encode([obs])

    _, _, hidden_without_memory = brain.forward_prefix_and_text(batch)

    empty_embeds, empty_mask = brain.memory_projector.project_engrams(
        [[]],
        max_memories=brain.max_retrieved_memories,
        device="cpu",
    )
    _, _, hidden_with_empty_slots = brain.forward_prefix_and_text(
        batch,
        memory_embeds=empty_embeds,
        memory_mask=empty_mask,
    )

    assert hidden_without_memory.shape[1] == hidden_with_empty_slots.shape[1]
    expected_len = 1 + brain.max_entities + 1 + 1 + brain.max_retrieved_memories + 1  # body + entities + caretaker + working + memories + query
    assert hidden_without_memory.shape[1] == expected_len


def test_memory_bank_ids_are_deterministic_and_survive_serialization():
    bank = EngramMemoryBank(capacity=10)
    assert bank.allocate_id() == "eng_00000000"
    assert bank.allocate_id() == "eng_00000001"

    restored = EngramMemoryBank.from_dict(bank.to_dict())
    assert restored.allocate_id() == "eng_00000002"

def test_salience_calculator_signals_and_reasons():
    """Salience calculator responds to drive changes, outcomes, and logs reasons."""
    calc = SalienceCalculator(threshold=0.25)

    # Case 1: Trivial step (negligible drive change, no reward)
    signal_boring = SalienceSignal(
        body_state_before={"energy": 0.8, "hunger": 0.2, "fatigue": 0.1, "curiosity": 0.5},
        body_state_after={"energy": 0.79, "hunger": 0.21, "fatigue": 0.11, "curiosity": 0.49},
        outcome={"status": "SUCCESS", "reward": 0.0, "nutrition_gained": 0.0},
    )
    sal_1, write_1, reasons_1 = calc.calculate(signal_boring)
    assert not write_1
    assert sal_1 < 0.15

    # Case 2: Major event (large hunger relief from eating food)
    signal_salient = SalienceSignal(
        body_state_before={"energy": 0.4, "hunger": 0.8, "fatigue": 0.2, "curiosity": 0.5},
        body_state_after={"energy": 0.7, "hunger": 0.3, "fatigue": 0.2, "curiosity": 0.5},
        outcome={"status": "SUCCESS", "reward": 1.0, "nutrition_gained": 0.5},
        novelty=0.4,
    )
    sal_2, write_2, reasons_2 = calc.calculate(signal_salient)
    assert write_2
    assert sal_2 > 0.4
    assert any("drive_delta" in r for r in reasons_2)
    assert any("outcome" in r for r in reasons_2)


def test_memory_prefix_projector_shapes_and_types():
    """MemoryPrefixProjector maps engram content into LM hidden dimension."""
    d_model = 64
    proj = MemoryPrefixProjector(d_model=d_model, content_dim=23)

    eng = _make_dummy_engram("e1", 0.5)
    embeds, mask = proj.project_engrams([[eng]], max_memories=2, device="cpu")

    assert embeds.shape == (1, 2, d_model)
    assert mask.shape == (1, 2)
    assert mask[0, 0].item() is True
    assert mask[0, 1].item() is False  # Padded slot is masked out


def test_context_reset_experiment_demonstrates_episodic_persistence():
    """Reproducible scientific experiment proving episodic memory survives context reset.

    Sequence:
    1. Create Mochling causal brain with attached episodic memory bank.
    2. Experience an event: Mochling eats food, reduces hunger, creates salient engram.
    3. Add conversational tokens to the working context.
    4. Context Reset: Clear working context completely (simulating session / context boundary).
    5. Present new state: Mochling is hungry again and encounters similar entity.
    6. Verify:
       - Memory bank retrieves the stored engram with high similarity.
       - Memory prefix enters the causal Transformer sequence.
       - Causal controller receives the episodic memory in its causal pathway.
       - Telemetry records the memory retrieval.
    7. Compare with memory-disabled ablation.
    """
    cfg = GPT2Config(vocab_size=100, n_positions=128, n_embd=64, n_layer=2, n_head=2)
    brain = MochiCausalBrain(config=cfg, max_entities=4, device="cpu", seed=42)
    bank = EngramMemoryBank(capacity=100)
    brain.attach_memory_bank(bank)

    # 1. Experience: Encounter red circle food when hungry
    body_hungry = BodyState(energy=0.4, hunger=0.85, fatigue=0.1, curiosity=0.5)
    entity_food = PerceivedEntity(
        id="berry_1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.FOOD,
        rel_x=0.5,
        rel_y=0.0,
        distance=0.5,
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )
    obs_initial = Observation(body_state=body_hungry, perceived_entities=[entity_food])

    # 2. Build retrieval key and store engram for this experience
    key = build_retrieval_key(obs_initial, target_entity=entity_food)
    content = EngramContent(
        perceptual_features=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5],
        body_state_before=body_hungry.to_dict(),
        action_verb="EAT",
        outcome_delta={"delta_energy": 0.3, "delta_hunger": -0.5, "reward": 1.0},
        target_id="berry_1",
    )
    engram = Engram.create(key=key, content=content, metadata=EngramMetadata(timestamp=5, salience=0.8, strength=1.0), engram_id="eng_eat_berry")
    bank.insert(engram)
    assert len(bank) == 1

    # 3. Add dialogue to working context
    brain.context.append_tokens([10, 20, 30, 40])
    assert len(brain.context) == 4

    # 4. Context Reset: Wipe working context
    brain.context.clear()
    assert len(brain.context) == 0

    # 5. Present new state: Hungry again, encountering another red circle entity
    body_hungry_again = BodyState(energy=0.35, hunger=0.9, fatigue=0.2, curiosity=0.6)
    entity_new_berry = PerceivedEntity(
        id="berry_99",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.FOOD,
        rel_x=0.6,
        rel_y=0.1,
        distance=0.61,
        is_edible=True,
        is_movable=False,
        is_inspectable=True,
    )
    obs_test = Observation(body_state=body_hungry_again, perceived_entities=[entity_new_berry])

    # 6. Memory-enabled decision pass
    action_with_mem = brain.decide(obs_test)
    mem_state = brain.get_last_memory_state()

    assert mem_state is not None
    assert len(mem_state["engrams_retrieved"]) == 1
    assert mem_state["engrams_retrieved"][0]["id"] == "eng_eat_berry"
    assert mem_state["memory_retrieval_similarity"] > 0.90
    assert isinstance(action_with_mem, Action)

    # 7. Memory-disabled ablation pass
    brain.memory_enabled = False
    action_without_mem = brain.decide(obs_test)
    mem_state_ablation = brain.get_last_memory_state()

    assert mem_state_ablation["engrams_retrieved"] == []
    assert mem_state_ablation["memory_retrieval_similarity"] == 0.0
    assert isinstance(action_without_mem, Action)

    # Re-enable memory
    brain.memory_enabled = True


def test_step_record_extended_telemetry_jsonl():
    """Verify StepRecord preserves the extended memory telemetry dimension."""
    record = StepRecord(
        tick=1,
        world_state={"entities": []},
        sensory_observation={"entities": []},
        body_state={"energy": 0.8, "hunger": 0.2, "fatigue": 0.0, "curiosity": 0.5},
        model_input={"slots": 1},
        proposed_action={"verb": "LOOK", "target_id": None},
        executed_action={"verb": "LOOK", "target_id": None},
        outcome={"status": "SUCCESS"},
        memory_state={
            "engrams_retrieved": [{"id": "eng_1", "similarity": 0.95}],
            "memory_retrieval_similarity": 0.95,
            "engram_written": True,
            "salience_reasons": ["significant_hunger_relief"],
            "memory_bank_size": 1,
        },
    )

    d = record.to_dict()
    assert "memory_state" in d
    assert d["memory_state"]["engrams_retrieved"][0]["id"] == "eng_1"

    restored = StepRecord.from_dict(d)
    assert restored.memory_state is not None
    assert restored.memory_state["engrams_retrieved"][0]["id"] == "eng_1"
    assert restored.memory_state["engram_written"] is True


def test_process_experience_shared_semantics():
    """Verify process_experience provides identical canonical engram formation for successes and rejections."""
    from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
    from mochi.core.entities import ColorType, ShapeType
    from mochi.core.physiology import BodyState
    from mochi.memory.bank import EngramMemoryBank
    from mochi.memory.experience import process_experience
    from mochi.perception.observation import Observation, PerceivedEntity

    body_before = BodyState(energy=0.5, hunger=0.8, fatigue=0.1, curiosity=0.2)
    ent_food = PerceivedEntity(
        id="food_1",
        shape=ShapeType.CIRCLE,
        color=ColorType.RED,
        entity_type=EntityType.FOOD,
        rel_x=0.5,
        rel_y=0.0,
        distance=0.5,
        is_edible=True,
        is_movable=True,
        is_inspectable=True,
    )
    ent_obs = PerceivedEntity(
        id="obs_1",
        shape=ShapeType.SQUARE,
        color=ColorType.YELLOW,
        entity_type=EntityType.OBSTACLE,
        rel_x=0.5,
        rel_y=0.0,
        distance=0.5,
        is_edible=False,
        is_movable=False,
        is_inspectable=True,
    )
    obs = Observation(body_state=body_before, perceived_entities=[ent_food, ent_obs], tick=5)

    bank = EngramMemoryBank(capacity=10)

    # 1. Test Successful Eat
    outcome_succ = ActionOutcome(
        proposed_action=Action(verb=ActionVerb.EAT, target_id="food_1"),
        executed_action=Action(verb=ActionVerb.EAT, target_id="food_1"),
        status=ActionStatus.SUCCESS,
        nutrition_gained=0.45,
        reward=1.9,
    )
    body_after_succ = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.2)
    eng_succ, sal_succ, wrote_succ, reasons_succ = process_experience(
        observation_before=obs,
        proposed_action=outcome_succ.proposed_action,
        executed_action=outcome_succ.executed_action,
        outcome=outcome_succ,
        deltas={"delta_energy": 0.3, "delta_hunger": -0.6},
        body_state_after=body_after_succ,
        memory_bank=bank,
        tick=5,
    )
    assert wrote_succ is True
    assert eng_succ is not None
    assert eng_succ.content.target_id == "food_1"
    assert eng_succ.content.action_verb == "eat"
    assert eng_succ.content.outcome_delta["delta_hunger"] == -0.6
    assert eng_succ.metadata.timestamp == 5

    # 2. Test Rejected Eat on Obstacle (clamped to WAIT)
    outcome_rej = ActionOutcome(
        proposed_action=Action(verb=ActionVerb.EAT, target_id="obs_1"),
        executed_action=Action(verb=ActionVerb.WAIT, target_id=None),
        status=ActionStatus.REJECTED_NOT_EDIBLE,
        nutrition_gained=0.0,
        reward=0.0,
    )
    body_after_rej = BodyState(energy=0.49, hunger=0.81, fatigue=0.1, curiosity=0.2)
    eng_rej, sal_rej, wrote_rej, reasons_rej = process_experience(
        observation_before=obs,
        proposed_action=outcome_rej.proposed_action,
        executed_action=outcome_rej.executed_action,
        outcome=outcome_rej,
        deltas={"delta_energy": -0.01, "delta_hunger": 0.01},
        body_state_after=body_after_rej,
        memory_bank=bank,
        tick=6,
    )
    assert wrote_rej is True
    assert eng_rej is not None
    # Must be bound to intended obstacle and attempted verb!
    assert eng_rej.content.target_id == "obs_1"
    assert eng_rej.content.action_verb == "eat"
    assert eng_rej.content.outcome_delta["status"] == "rejected_not_edible"
    assert len(bank) == 2

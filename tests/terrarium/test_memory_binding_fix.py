"""M-B1 memory binding: deduplicating retention and the slot-aligned pointer bias.

Two fixes, both specified by ``docs/MEMORY-BINDING-M-B1-20261109.md``:

* the write path deduplicates on ``(target_id, action_verb, outcome_bucket)``
  and refreshes the surviving trace, so one genuine success is not evicted by
  repetitive writes about other targets (G6), and consolidation never merges
  two distinct targets' traces (§5);
* the pointer head receives a slot-aligned memory->target bias built only
  from what the memory itself stores — ``target_id``, ``outcome_delta``,
  ``action_verb`` — so a remembered success points at its own slot and a
  remembered failure points away from its own slot, without any privileged
  world truth and without touching the verb head (§3b).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mochi.brain.causal import MochiCausalBrain
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.terrarium.habitat import TerrariumHabitat

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/grounding/childes_mvp011_bridge.pt"

FEATURES = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0, 0.4]
BODY = {"energy": 0.5, "hunger": 0.8, "fatigue": 0.2, "curiosity": 0.6}


def _engram(target, verb="eat", outcome=None, tick=1, key=None, features=None):
    content = EngramContent(
        perceptual_features=list(features or FEATURES),
        body_state_before=dict(BODY),
        action_verb=verb,
        outcome_delta=dict(outcome or {}),
        target_id=target,
    )
    return Engram.create(
        key=list(key or FEATURES + list(BODY.values())),
        content=content,
        metadata=EngramMetadata(timestamp=tick, salience=0.7, strength=0.5),
    )


POSITIVE = {"status": "success", "reward": 1.9, "delta_hunger": -0.66, "delta_energy": 0.44}
REJECTED = {"status": "rejected_not_edible", "reward": 0.0, "delta_hunger": 0.007,
            "delta_energy": -0.007}


# ---------------------------------------------------------------- dedup writes

def test_dedup_refreshes_the_matching_trace_instead_of_appending():
    bank = EngramMemoryBank(capacity=10)
    first = _engram("plant_a", outcome=POSITIVE, tick=1)
    bank.insert_dedup(first)
    # The repeat happens under a different cue/body state, so its retrieval
    # key differs from the original write's key.
    repeat_key = [0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.0, 0.2,
                  0.3, 0.1, 0.2, 0.0]
    repeat = _engram("plant_a", outcome=POSITIVE, tick=50, key=repeat_key)
    survivor = bank.insert_dedup(repeat)
    assert len(bank) == 1
    assert survivor.id == first.id, "the experience lives under the original trace"
    assert survivor.metadata.timestamp == 50
    assert survivor.metadata.retrieval_count == 1
    assert survivor.metadata.strength == pytest.approx(0.5 + bank.reinforcement_rate)
    assert survivor.content is first.content, "the trace keeps its original content"
    import math as _math
    _norm = _math.sqrt(sum(v * v for v in repeat_key))
    assert survivor.key == pytest.approx([v / _norm for v in repeat_key]), \
        "the retrieval cue is refreshed to the latest episode (M-B1 G6: a stale key " \
        "falls below the retrieval gate as the body state drifts, measured 0.4476 at " \
        "120 s vs the refreshed key's 0.607); Engram.create stores keys normalized"


def test_dedup_keeps_outcome_buckets_and_targets_distinct():
    bank = EngramMemoryBank(capacity=10)
    bank.insert_dedup(_engram("plant_a", outcome=POSITIVE))
    bank.insert_dedup(_engram("plant_a", outcome=REJECTED))
    bank.insert_dedup(_engram("plant_a", outcome={}))
    bank.insert_dedup(_engram("plant_b", outcome=POSITIVE))
    bank.insert_dedup(_engram("plant_b", verb="approach", outcome={}))
    assert len(bank) == 5, "success, rejection and neutrality about a target are distinct facts"


def test_dedup_survives_capacity_pressure_from_other_targets():
    bank = EngramMemoryBank(capacity=4)
    harvest = _engram("plant_a", outcome=POSITIVE, tick=1)
    bank.insert_dedup(harvest)
    for tick in range(2, 40):
        bank.insert_dedup(_engram(f"rock_{tick % 3}", outcome=REJECTED, tick=tick))
    assert len(bank) <= 4
    assert any(e.content.target_id == "plant_a" for e in bank.engrams), \
        "the harvest trace must survive repetitive rejections about other targets"


def test_plain_insert_stays_raw_for_training_pipelines():
    bank = EngramMemoryBank(capacity=10)
    bank.insert(_engram("plant_a", outcome=POSITIVE))
    bank.insert(_engram("plant_a", outcome=POSITIVE))
    assert len(bank) == 2, "the historical raw write path must not deduplicate"


def test_merge_compatible_never_merges_distinct_targets():
    a = _engram("plant_a", outcome=POSITIVE)
    b = _engram("plant_b", outcome=POSITIVE)
    assert not EngramMemoryBank._merge_compatible(a, b)
    unnamed = _engram(None, outcome=POSITIVE)
    assert not EngramMemoryBank._merge_compatible(a, unnamed)
    assert EngramMemoryBank._merge_compatible(unnamed, _engram(None, outcome=POSITIVE))
    assert EngramMemoryBank._merge_compatible(a, _engram("plant_a", outcome=POSITIVE))


# ------------------------------------------------------------- pointer bias

def _brain(trained: bool = False):
    brain = MochiCausalBrain(device="cpu", seed=7)
    if trained:
        brain.load_bridge_checkpoint(CHECKPOINT)
    brain.attach_memory_bank(EngramMemoryBank(capacity=10))
    return brain


def test_pointer_bias_is_slot_aligned_and_outcome_signed():
    brain = _brain()
    slots = ["plant_a", "plant_b", "nest"]
    positive = _engram("plant_a", outcome=POSITIVE)
    failed = _engram("plant_b", outcome=REJECTED)
    bias = brain._memory_target_pointer_bias([(positive, 0.9), (failed, 0.8)], slots)
    assert bias is not None
    assert bias.shape == (1 + len(slots),)
    assert bias[0].item() == 0.0, "the null target is never biased"
    assert bias[1].item() == pytest.approx(brain.memory_target_bias)
    assert bias[2].item() == pytest.approx(-brain.memory_target_bias)
    assert bias[3].item() == 0.0, "an untouched slot stays untouched"


def test_pointer_bias_accepts_plain_engrams_and_ignores_absent_targets():
    brain = _brain()
    slots = ["plant_a"]
    positive = _engram("plant_a", outcome=POSITIVE)
    from_tuples = brain._memory_target_pointer_bias([(positive, 0.9)], slots)
    from_plain = brain._memory_target_pointer_bias([positive], slots)
    assert from_tuples is not None and from_plain is not None
    assert torch.equal(from_tuples, from_plain)
    assert brain._memory_target_pointer_bias([_engram(None, outcome=POSITIVE)], slots) is None
    assert brain._memory_target_pointer_bias([_engram("ghost", outcome=POSITIVE)], slots) is None
    assert brain._memory_target_pointer_bias(
        [_engram("plant_a", verb="approach", outcome={})], slots) is None, \
        "a neutral non-eat trace carries no directional evidence"
    # An EAT that gained nothing (reward 0, hunger unchanged) is a recorded
    # failure: the spec signs it negative.
    failed_eat = brain._memory_target_pointer_bias([_engram("plant_a", outcome={})], slots)
    assert failed_eat is not None and failed_eat[1].item() == pytest.approx(-brain.memory_target_bias)


def test_pointer_bias_follows_recorded_outcomes_not_world_affordances():
    """A recorded success biases its slot even for a rock; no affordance is read."""
    brain = _brain()
    slots = ["rock_x", "plant_a"]
    recorded_success_about_a_rock = _engram("rock_x", outcome=POSITIVE)
    bias = brain._memory_target_pointer_bias([recorded_success_about_a_rock], slots)
    assert bias[1].item() == pytest.approx(brain.memory_target_bias)
    assert bias[2].item() == 0.0


def test_pointer_bias_never_touches_the_verb_head():
    """The bias is a target-slot vector only: one object's failure is not a
    global brake on EAT (§3b)."""
    brain = _brain()
    slots = ["plant_a", "plant_b"]
    failed = _engram("plant_a", outcome=REJECTED)
    bias = brain._memory_target_pointer_bias([failed], slots)
    assert bias is not None
    assert bias.numel() == 1 + len(slots), "the bias has no verb dimension"
    assert bias[1].item() < 0 and bias[2].item() == 0.0


# --------------------------------------------------------- G1-style end to end

def _obs_with_food_at_reach(seed=42):
    habitat = TerrariumHabitat(seed=seed)
    pos = habitat.creature_pos
    entity_id = habitat.spawn_entity(kind="food", shape="circle", color="red",
                                     x=pos.x + 0.3, y=pos.y)
    observation = habitat.get_observation()
    assert any(e.id == entity_id for e in observation.perceived_entities)
    return habitat, observation, entity_id


def test_remembered_success_wins_the_pointer_g1_style():
    habitat, observation, entity_id = _obs_with_food_at_reach()
    brain = _brain(trained=True)
    features = build_perceptual_features(
        next(e for e in observation.perceived_entities if e.id == entity_id))
    engram = _engram(entity_id, outcome=POSITIVE, tick=observation.tick,
                     key=build_retrieval_key(observation), features=features)
    brain.memory_bank.insert(engram)
    action = brain.decide(observation)
    assert action.target_id == entity_id, \
        "a remembered success about the perceived target must win the pointer"


def test_remembered_failure_points_away_from_its_own_target_only():
    habitat, observation, entity_id = _obs_with_food_at_reach()
    brain = _brain(trained=True)
    features = build_perceptual_features(
        next(e for e in observation.perceived_entities if e.id == entity_id))
    engram = _engram(entity_id, outcome=REJECTED, tick=observation.tick,
                     key=build_retrieval_key(observation), features=features)
    brain.memory_bank.insert(engram)
    action = brain.decide(observation)
    assert action.target_id != entity_id, \
        "a remembered failed EAT must repoint away from the failed target"


def test_memory_disabled_ablates_the_pointer_bias_live():
    habitat, observation, entity_id = _obs_with_food_at_reach()
    brain = _brain(trained=True)
    features = build_perceptual_features(
        next(e for e in observation.perceived_entities if e.id == entity_id))
    engram = _engram(entity_id, outcome=POSITIVE, tick=observation.tick,
                     key=build_retrieval_key(observation), features=features)
    brain.memory_bank.insert(engram)
    with_memory = brain.decide(observation)
    assert with_memory.target_id == entity_id
    assert brain.last_memory_state["engrams_retrieved"], "the trace was retrieved"
    # The live H2 ablation: retrieval itself is gated on memory_enabled, so
    # the pointer channel disappears while the bank keeps its trace.
    brain.memory_enabled = False
    without_memory = brain.decide(observation)
    assert brain.last_memory_state["engrams_retrieved"] == []
    assert brain.last_memory_state["memory_bank_size"] == 1
    assert len(brain.memory_bank) == 1, "ablation reads nothing out"
    # Measurable ablation: the remembered slot's target probability loses the
    # bias when memory is off (the raw network may still point there, but the
    # memory->target channel no longer adds its evidence).
    brain.memory_enabled = True
    full = brain.get_action_probabilities(observation)
    ablated = brain.get_action_probabilities(observation, force_disable_memory=True)
    slots = brain.encoder.encode([observation]).slot_to_entity_id[0]
    slot_index = 1 + slots.index(entity_id)
    assert full["target_probabilities"][slot_index] > ablated["target_probabilities"][slot_index]

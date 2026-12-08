"""Integration tests for playable default runtime, MotorForagingAdapter, memory criteria, and guide_to_nest."""

import json
import pytest
import torch

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    ConsolidationState,
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState, update_working_state
from mochi.terrarium.cli import _resolve_motor_adapter_path
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import GuideToNestCommand, parse_player_command


def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]


def _make_perceived(eid: str, shape: ShapeType, color: ColorType, dist: float,
                    angle: float = 0.0, is_edible: bool = False, is_movable: bool = False) -> PerceivedEntity:
    import math
    return PerceivedEntity(
        id=eid,
        shape=shape,
        color=color,
        entity_type=EntityType.FOOD if is_edible else EntityType.OBSTACLE,
        rel_x=round(dist * math.cos(angle), 3),
        rel_y=round(dist * math.sin(angle), 3),
        distance=round(dist, 3),
        is_edible=is_edible,
        is_movable=is_movable,
        is_inspectable=True,
    )


def _make_memory(ent: PerceivedEntity, verb: str, status: str, reward: float,
                 delta_hunger: float, delta_energy: float, mid: str) -> Engram:
    obs = Observation(body_state=BodyState(energy=0.5, hunger=0.7, fatigue=0.1, curiosity=0.5), perceived_entities=[ent])
    key = build_retrieval_key(obs, target_entity=ent)
    content = EngramContent(
        perceptual_features=build_perceptual_features(ent),
        body_state_before={"energy": 0.5, "hunger": 0.7, "fatigue": 0.1, "curiosity": 0.5},
        action_verb=verb,
        outcome_delta={"delta_energy": delta_energy, "delta_hunger": delta_hunger, "reward": reward, "status": status},
        target_id=ent.id,
    )
    meta = EngramMetadata(timestamp=1, salience=0.8, strength=0.95, consolidation_state=ConsolidationState.CONSOLIDATED)
    return Engram.create(key=key, content=content, metadata=meta, engram_id=mid)


def test_guide_to_nest_command_validation():
    cmd = parse_player_command(json.dumps({"command": "guide_to_nest", "player_seq": 5}))
    assert cmd == GuideToNestCommand(mochling_id=None, player_seq=5)
    cmd_actor = parse_player_command({"command": "guide_to_nest", "mochling_id": "mochi-1", "player_seq": 6})
    assert cmd_actor == GuideToNestCommand(mochling_id="mochi-1", player_seq=6)
    for bad in (
        {"command": "guide_to_nest", "mochling_id": ""},
        {"command": "guide_to_nest", "mochling_id": " mochi-1"},
        {"command": "guide_to_nest", "extra": 1},
        {"command": "guide_to_nest", "player_seq": -1},
    ):
        with pytest.raises(ValueError):
            parse_player_command(bad)


def test_default_motor_adapter_resolution():
    repo = _repo_root()
    resolved = _resolve_motor_adapter_path("auto", repo)
    assert resolved is not None and resolved.name == "motor_foraging_v1.pt" and resolved.is_file()
    assert _resolve_motor_adapter_path("none", repo) is None


def test_guide_to_nest_walks_adults_to_nest_honestly_without_fake_memories(tmp_path):
    repo = _repo_root()
    ckpt = resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, repo_root=repo, allow_download=False)
    ma = _resolve_motor_adapter_path("auto", repo)
    session = PopulationSession(
        checkpoint_path=ckpt, seed=42, count=2, habitat_profile="layered_habitat",
        family_demo=True, motor_adapter_path=ma,
    )
    rt = session.runtime
    # Place founders well outside nest (> view_distance for mochi-2) with healthy physiology
    rt.actors[0].state.position = Vec2D(10.0, 12.5)
    rt.actors[1].state.position = Vec2D(16.0, 12.5)
    for a in rt.actors:
        a.state.body_state = BodyState(energy=0.95, hunger=0.25, fatigue=0.10, curiosity=0.50)

    assert not rt.family_view()["pairs"][0]["ready"]
    ack = session.dispatch_command({"command": "guide_to_nest", "player_seq": 1})
    assert ack["status"] == "ok"
    assert set(ack["guided_actor_ids"]) == {"mochi-1", "mochi-2"}
    assert rt.family_view()["guiding_actor_ids"] == ["mochi-1", "mochi-2"]

    mem_counts_before = {a.id: len(a.cognition.memory_bank) for a in rt.actors}
    guided_ticks = 0
    saw_caretaker = False
    for _ in range(140):
        session.step()
        audits = rt.last_step_audits
        for aid in ("mochi-1", "mochi-2"):
            src = audits[aid]["executed_action"]["source"]
            # Physiology (fatigue rest / exhaustion) legitimately takes precedence over caretaker guide
            assert src in ("caretaker", "physiology")
            if src == "caretaker":
                saw_caretaker = True
                assert audits[aid]["executed_action"]["status"] == ActionStatus.CARETAKER_INTERVENTION.value
            assert audits[aid]["outcome"]["memory_written"] is None
        guided_ticks += 1
        if rt.family_view()["pairs"][0]["ready"]:
            break

    assert saw_caretaker
    assert guided_ticks < 140
    assert rt.family_view()["pairs"][0]["ready"]
    assert {a.id: len(a.cognition.memory_bank) for a in rt.actors} == mem_counts_before

    # Pairing clears guidance and leads cleanly to newborn with zero fabricated memories
    pair_ack = session.dispatch_command({
        "command": "pair_mochlings", "parent_a": "mochi-1", "parent_b": "mochi-2", "player_seq": 2,
    })
    assert pair_ack["status"] == "ok"
    assert rt.family_view()["guiding_actor_ids"] == []
    for _ in range(25):
        session.step()
        if len(rt.actors) == 3:
            break
    assert len(rt.actors) == 3
    child = rt.actors[-1]
    assert len(child.cognition.memory_bank) == 0
    assert child.cognition.brain.motor_adapter.enabled.item() is True

    # Save/load preserves motor adapter enabled state and resets any transient guidance
    save_path = tmp_path / "guided_birth.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_path)})
    restored = PopulationSession(
        checkpoint_path=ckpt, seed=99, count=2, habitat_profile="layered_habitat",
        family_demo=True, motor_adapter_path=ma,
    )
    restored.dispatch_command({"command": "load_world", "filepath": str(save_path)})
    assert len(restored.actors) == 3
    assert all(a.cognition.brain.motor_adapter.enabled.item() for a in restored.actors)
    assert restored.runtime.family_view()["guiding_actor_ids"] == []


def test_guide_to_nest_converges_opposite_sides_within_pair_separation():
    """Founders approaching the nest from opposite sides must settle close enough
    to the nest centre to satisfy PAIR_MAX_SEPARATION rather than freezing at
    the outer nest_radius edges."""
    repo = _repo_root()
    ckpt = resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, repo_root=repo, allow_download=False)
    session = PopulationSession(
        checkpoint_path=ckpt, seed=42, count=2, habitat_profile="multi_biome",
        family_demo=True,
    )
    rt = session.runtime
    # Place founders on opposite sides of the multi_biome nest (x=4.0, r=2.0).
    rt.actors[0].state.position = Vec2D(10.0, 12.2)
    rt.actors[1].state.position = Vec2D(1.0, 12.2)
    for a in rt.actors:
        a.state.body_state = BodyState(energy=0.95, hunger=0.20, fatigue=0.10, curiosity=0.50)

    ack = session.dispatch_command({"command": "guide_to_nest", "player_seq": 1})
    assert ack["status"] == "ok"
    for _ in range(80):
        session.step()
        if rt.family_view()["pairs"][0]["ready"]:
            break

    pair = rt.family_view()["pairs"][0]
    assert pair["ready"], f"Founders failed to converge to pair-ready: {pair}"
    sep = rt.actors[0].state.position.distance_to(rt.actors[1].state.position)
    assert sep <= 2.5, f"Expected separation <= 2.5, got {sep:.2f}"


def test_motor_adapter_unprivileged_memory_causality_and_invariance():
    from mochi.memory.bank import EngramMemoryBank

    repo = _repo_root()
    ckpt = resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, repo_root=repo, allow_download=False)
    ma = _resolve_motor_adapter_path("auto", repo)
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=123)
    brain.load_bridge_checkpoint(ckpt)
    brain.load_motor_adapter(ma)
    brain.memory_target_bias_enabled = True

    # Counterfactual cue swap: food is BLUE STAR (not red berry!), obstacle is RED CIRCLE
    alt_food = _make_perceived("obj_a", ShapeType.STAR, ColorType.BLUE, dist=0.20, angle=0.2, is_edible=True)
    alt_rock = _make_perceived("obj_b", ShapeType.CIRCLE, ColorType.RED, dist=0.15, angle=-0.5, is_edible=False)
    obs = Observation(
        body_state=BodyState(energy=0.5, hunger=0.85, fatigue=0.1, curiosity=0.4),
        perceived_entities=[alt_rock, alt_food],
        working_state=update_working_state(
            WorkingInteractionState(), Action(ActionVerb.LOOK, "obj_a"),
            Action(ActionVerb.LOOK, "obj_a"), ActionStatus.SUCCESS, alt_food, True,
        ),
    )
    pos_food_mem = _make_memory(alt_food, "eat", "success", 1.0, -0.5, 0.3, "m_pos")
    neg_rock_mem = _make_memory(alt_rock, "eat", "rejected_not_edible", 0.0, 0.0, -0.01, "m_neg_eat")
    neg_push_mem = _make_memory(alt_rock, "push", "rejected_not_movable", 0.0, 0.0, -0.02, "m_neg_push")

    # 1. Failed push/eat on obj_b must NOT suppress eating experienced alt_food (obj_a)
    probs_with_mem = brain.get_action_probabilities(obs, explicit_memories=[pos_food_mem, neg_rock_mem, neg_push_mem])
    assert probs_with_mem["post_mask_verb_probabilities"]["eat"] > 0.6
    # Slot 0 is "no target", slots 1..N correspond to sorted entity order
    slots_with_mem = brain.encoder.encode([obs]).slot_to_entity_id[0]
    idx_a = slots_with_mem.index("obj_a") + 1
    idx_b = slots_with_mem.index("obj_b") + 1
    assert probs_with_mem["target_probabilities"][idx_a] > probs_with_mem["target_probabilities"][idx_b]

    # Privileged label invariance: flipping hidden entity_type / is_edible changes nothing
    alt_food_flipped = _make_perceived("obj_a", ShapeType.STAR, ColorType.BLUE, dist=0.20, angle=0.2, is_edible=False)
    alt_rock_flipped = _make_perceived("obj_b", ShapeType.CIRCLE, ColorType.RED, dist=0.15, angle=-0.5, is_edible=True)
    obs_flipped = Observation(
        body_state=obs.body_state,
        perceived_entities=[alt_rock_flipped, alt_food_flipped],
        working_state=obs.working_state,
    )
    probs_flipped = brain.get_action_probabilities(obs_flipped, explicit_memories=[pos_food_mem, neg_rock_mem, neg_push_mem])
    assert probs_flipped["post_mask_verb_probabilities"] == pytest.approx(probs_with_mem["post_mask_verb_probabilities"], abs=1e-5)
    assert probs_flipped["target_probabilities"] == pytest.approx(probs_with_mem["target_probabilities"], abs=1e-5)

    # 2. Disabling/swapping memory removes the experienced food advantage cleanly
    probs_no_mem = brain.get_action_probabilities(obs, explicit_memories=[])
    swapped_pos = _make_memory(alt_rock, "eat", "success", 1.0, -0.5, 0.3, "m_swap")
    probs_swapped = brain.get_action_probabilities(obs, explicit_memories=[swapped_pos])
    assert probs_swapped["target_probabilities"][idx_b] > probs_with_mem["target_probabilities"][idx_b]
    assert (
        probs_with_mem["target_probabilities"][idx_a] >= probs_no_mem["target_probabilities"][idx_a]
        or probs_with_mem["post_mask_verb_probabilities"]["eat"] > probs_no_mem["post_mask_verb_probabilities"]["eat"]
    )

    # 3. Unrelated third cue does not inherit failure of obj_b
    novel_cue = _make_perceived("obj_c", ShapeType.TRIANGLE, ColorType.GREEN, dist=0.18, angle=1.0, is_edible=True)
    obs_novel = Observation(
        body_state=BodyState(energy=0.5, hunger=0.85, fatigue=0.1, curiosity=0.4),
        perceived_entities=[alt_rock, novel_cue],
        working_state=update_working_state(
            WorkingInteractionState(), Action(ActionVerb.LOOK, "obj_c"),
            Action(ActionVerb.LOOK, "obj_c"), ActionStatus.SUCCESS, novel_cue, True,
        ),
    )
    probs_novel = brain.get_action_probabilities(obs_novel, explicit_memories=[neg_rock_mem, neg_push_mem])
    slots_novel = brain.encoder.encode([obs_novel]).slot_to_entity_id[0]
    assert probs_novel["post_mask_verb_probabilities"]["eat"] > 0.5
    assert probs_novel["target_probabilities"][slots_novel.index("obj_c") + 1] > probs_novel["target_probabilities"][slots_novel.index("obj_b") + 1]

    # 4. Persistence: positive meal survives >= 45 unrelated writes when dedup=True (default playable mode)
    bank = EngramMemoryBank(capacity=50)
    bank.merge_requires_target_match = True
    bank.insert(pos_food_mem, dedup=True)
    for k in range(45):
        spam = _make_memory(alt_rock, "look", "success", 0.0, 0.0, 0.0, f"spam_{k}")
        bank.insert(spam, dedup=True)
    assert any(e.content.action_verb == "eat" and e.content.outcome_delta.get("reward", 0.0) > 0 for e in bank.engrams)

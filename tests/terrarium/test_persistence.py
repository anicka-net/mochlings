"""Unit tests for terrarium session save and restore persistence."""

import numpy as np
import pytest

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import ConsolidationState, Engram, EngramContent, EngramMetadata
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.session import TerrariumSession


def test_persistence_roundtrip(tmp_path):
    """Save terrarium state to JSON file, restore in new instances, and verify fidelity."""
    save_file = tmp_path / "test_save.json"

    hab = TerrariumHabitat(seed=101)
    hab.reset()
    hab.creature_pos = Vec2D(6.2, 4.8)
    hab.creature_heading = 1.2
    hab.body_state = BodyState(energy=0.72, hunger=0.28, fatigue=0.45, curiosity=0.88)
    hab.working_state = WorkingInteractionState(
        last_action=ActionVerb.EAT,
        last_target_shape=ShapeType.CIRCLE,
        last_target_color=ColorType.RED,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=1,
        recently_inspected=True,
        contact_state=True,
    )

    # Populate memory bank with an engram
    mem_bank = EngramMemoryBank(capacity=50)
    key = [1.5] + [0.0] * 63
    feat = [0.5] * 32
    engram = Engram(
        id="eng_test_001",
        key=key,
        content=EngramContent(
            perceptual_features=feat,
            body_state_before={"hunger": 0.9},
            action_verb=ActionVerb.EAT.value,
            outcome_delta={"delta_hunger": -0.45, "status": "success"},
            target_id="red_berry",
        ),
        metadata=EngramMetadata(
            timestamp=12,
            salience=0.85,
            strength=1.0,
            retrieval_count=2,
            consolidation_state=ConsolidationState.UNCONSOLIDATED,
        ),
    )
    mem_bank.insert(engram)

    appearance = MochlingAppearance(
        head_scale=1.3,
        body_scale=0.9,
        ear_shape="floppy",
        base_color="#FFFFFF",
    )

    # Save to file
    saved_path = TerrariumSaveManager.save_to_file(
        filepath=save_file,
        habitat=hab,
        memory_bank=mem_bank,
        appearance=appearance,
        checkpoint_id="checkpoints/test.pt",
        seed=101,
    )
    assert saved_path.exists()

    # Create fresh target instances
    new_hab = TerrariumHabitat(seed=999)
    new_hab.reset()
    new_mem = EngramMemoryBank(capacity=50)

    # Restore from file
    res = TerrariumSaveManager.load_from_file(save_file, habitat=new_hab, memory_bank=new_mem)

    assert res["seed"] == 101
    assert res["appearance"].head_scale == 1.3
    assert res["appearance"].ear_shape == "floppy"

    # Verify restored habitat
    assert new_hab.creature_pos.x == pytest.approx(6.2)
    assert new_hab.creature_pos.y == pytest.approx(4.8)
    assert new_hab.body_state.hunger == pytest.approx(0.28)
    assert new_hab.body_state.energy == pytest.approx(0.72)
    assert new_hab.working_state.last_action == ActionVerb.EAT
    assert new_hab.working_state.last_target_shape == ShapeType.CIRCLE
    assert new_hab.working_state.last_target_color == ColorType.RED
    assert new_hab.working_state.contact_state is True

    # Verify restored memory bank
    assert len(new_mem) == 1
    restored_eng = new_mem.engrams[0]
    assert restored_eng.id == "eng_test_001"
    assert restored_eng.content.action_verb == "eat"
    assert restored_eng.content.outcome_delta["delta_hunger"] == -0.45
    assert restored_eng.metadata.salience == pytest.approx(0.85)
    assert restored_eng.metadata.retrieval_count == 2
    assert np.allclose(restored_eng.key, key)
    assert np.allclose(restored_eng.content.perceptual_features, feat)


def test_exact_entity_fidelity_save_load(tmp_path):
    """Verify that non-default entity attributes (nutrition, radius, affordances) survive save/load exactly."""
    save_file = tmp_path / "entity_fidelity.json"
    hab = TerrariumHabitat(seed=77)
    hab.reset()

    # Add custom entity with specific non-default properties
    custom_entity = Entity(
        id="golden_berry",
        name="Golden Berry",
        entity_type=EntityType.FOOD,
        shape=ShapeType.CIRCLE,
        color=ColorType.YELLOW,
        position=Vec2D(5.5, 3.2),
        radius=0.35,
        affordances=Affordance(
            is_edible=True,
            nutrition=0.45,  # Note: distinct from default 0.40
            is_movable=False,
            is_inspectable=True,
        ),
    )
    hab.entities["golden_berry"] = custom_entity

    mem_bank = EngramMemoryBank()
    TerrariumSaveManager.save_to_file(
        filepath=save_file,
        habitat=hab,
        memory_bank=mem_bank,
        appearance=MochlingAppearance(),
        checkpoint_id="checkpoints/test.pt",
        simulation_time=12.5,
        is_paused=True,
        speed_multiplier=2.0,
    )

    new_hab = TerrariumHabitat(seed=999)
    new_hab.reset()
    res = TerrariumSaveManager.load_from_file(save_file, habitat=new_hab)

    assert res["simulation_time"] == pytest.approx(12.5)
    assert res["is_paused"] is True
    assert res["speed_multiplier"] == pytest.approx(2.0)

    # Verify golden_berry was restored with exact properties
    assert "golden_berry" in new_hab.entities
    restored = new_hab.entities["golden_berry"]
    assert restored.name == "Golden Berry"
    assert restored.shape == ShapeType.CIRCLE
    assert restored.color == ColorType.YELLOW
    assert restored.position.x == pytest.approx(5.5)
    assert restored.position.y == pytest.approx(3.2)
    assert restored.radius == pytest.approx(0.35)
    assert restored.affordances.is_edible is True
    assert restored.affordances.nutrition == pytest.approx(0.45)
    assert restored.affordances.is_movable is False
    assert restored.affordances.is_inspectable is True


def test_exact_rng_continuation_persistence(tmp_path):
    """Verify Option A exact continuation: loaded session matches uninterrupted run bit-for-bit."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    save_file = tmp_path / "rng_continuation.json"

    # Branch 1: Control run (uninterrupted)
    sess_control = TerrariumSession(
        checkpoint_path=ckpt,
        seed=42,
        device="cpu",
    )
    # Step 2 ticks to advance RNG and habitat state
    sess_control.step()
    sess_control.step()

    # Save state at tick 2 via session command dispatch
    save_res = sess_control.dispatch_command({"command": "save_world", "filepath": str(save_file)})
    assert save_res and save_res["status"] == "ok"

    # Continue uninterrupted run for 3 more steps
    control_actions = []
    control_positions = []
    for _ in range(3):
        st = sess_control.step()
        control_actions.append((st.mochling.action["verb"], st.mochling.action["target_id"]))
        control_positions.append((st.mochling.position["x"], st.mochling.position["y"]))

    # Branch 2: Restored run in a new session
    sess_restored = TerrariumSession(
        checkpoint_path=ckpt,
        seed=999,  # Deliberately different initial seed
        device="cpu",
    )
    load_res = sess_restored.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    assert load_res and load_res["status"] == "ok"

    # Step restored session for 3 steps
    restored_actions = []
    restored_positions = []
    for _ in range(3):
        st = sess_restored.step()
        restored_actions.append((st.mochling.action["verb"], st.mochling.action["target_id"]))
        restored_positions.append((st.mochling.position["x"], st.mochling.position["y"]))

    # Verify bit-for-bit equivalence across actions and positions
    assert restored_actions == control_actions, (
        f"Restored actions {restored_actions} did not match control actions {control_actions}"
    )
    assert len(restored_positions) == len(control_positions)
    for rp, cp in zip(restored_positions, control_positions):
        assert rp == pytest.approx(cp), (
            f"Restored positions {restored_positions} did not match control positions {control_positions}"
        )


def test_causal_brain_memory_persistence(tmp_path):
    """Verify authentic learned engram persistence and subsequent retrieval in a reloaded session."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    save_file = tmp_path / "engram_persistence.json"

    sess = TerrariumSession(
        checkpoint_path=ckpt,
        seed=42,
        device="cpu",
    )

    # Place yellow_rock at contact distance to evoke authentic contact experience
    sess.habitat.creature_pos = Vec2D(6.5, 4.3)
    sess.habitat.entities["yellow_rock"].position = Vec2D(6.5, 4.5)

    # Step to generate contact interaction and engram
    sess.step()
    sess.step()

    assert len(sess.memory_bank) >= 1, "Expected at least one engram to form"
    original_eng = sess.memory_bank.engrams[-1]
    assert original_eng.content.action_verb in ("eat", "push")

    # Save session
    sess.dispatch_command({"command": "save_world", "filepath": str(save_file)})

    # Create fresh session and restore
    fresh_sess = TerrariumSession(
        checkpoint_path=ckpt,
        seed=1001,
        device="cpu",
    )
    assert len(fresh_sess.memory_bank) == 0

    fresh_sess.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    assert len(fresh_sess.memory_bank) >= 1

    restored_eng = fresh_sess.memory_bank.engrams[-1]
    assert restored_eng.id == original_eng.id
    assert restored_eng.content.action_verb == original_eng.content.action_verb
    assert np.allclose(restored_eng.key, original_eng.key)

    # Step restored session and verify memory retrieval occurs
    st = fresh_sess.step()
    mem_state = fresh_sess.brain.get_last_memory_state() or {}
    retrieved = mem_state.get("engrams_retrieved", [])
    assert len(retrieved) >= 1
    assert retrieved[0]["id"] == restored_eng.id
    assert retrieved[0]["action"] == original_eng.content.action_verb
    assert retrieved[0]["similarity"] > 0.90


def test_exact_continuation_midflight_physics(tmp_path):
    """Verify that an in-flight trajectory with intermediate timers and velocities resumes identically."""
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    save_file = tmp_path / "midflight_save.json"

    sess1 = TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")

    # Advance 3 cognitive cycles and then 3 intermediate 0.05s physics steps
    for _ in range(3):
        sess1.step()
    for _ in range(3):
        sess1.step_physics(0.05)

    assert sess1.time_since_last_cognition > 0.0
    saved_accumulator = sess1.time_since_last_cognition

    # Save state mid-flight
    sess1.dispatch_command({"command": "save_world", "filepath": str(save_file)})

    # Advance original session 10 physics steps
    traj1 = []
    for _ in range(10):
        st = sess1.step_physics(0.05)
        traj1.append((
            st.mochling.position["x"],
            st.mochling.position["y"],
            st.mochling.velocity["x"],
            st.mochling.velocity["y"],
            st.mochling.body["energy"],
            st.mochling.body["hunger"],
            st.mochling.body["fatigue"],
            st.mochling.action["verb"],
        ))

    # Create fresh session with different seed and restore
    sess2 = TerrariumSession(checkpoint_path=ckpt, seed=999, device="cpu")
    load_res = sess2.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    assert load_res["status"] == "ok"
    assert sess2.time_since_last_cognition == pytest.approx(saved_accumulator)

    # Advance restored session 10 physics steps
    traj2 = []
    for _ in range(10):
        st = sess2.step_physics(0.05)
        traj2.append((
            st.mochling.position["x"],
            st.mochling.position["y"],
            st.mochling.velocity["x"],
            st.mochling.velocity["y"],
            st.mochling.body["energy"],
            st.mochling.body["hunger"],
            st.mochling.body["fatigue"],
            st.mochling.action["verb"],
        ))

    assert len(traj1) == len(traj2)
    for t1, t2 in zip(traj1, traj2):
        assert t1[:7] == pytest.approx(t2[:7])
        assert t1[7] == t2[7]



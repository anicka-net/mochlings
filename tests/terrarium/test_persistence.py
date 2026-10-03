"""Unit tests for terrarium session save and restore persistence."""

import numpy as np
import pytest

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import ConsolidationState, Engram, EngramContent, EngramMetadata
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager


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

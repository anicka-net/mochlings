"""Regression tests for review finding 1: historical-load identity invalidation.

The reviewer's reproduction: save a session, tamper a copy of its checkpoint,
historical-load the tampered copy into the live brain, then restore the
original save. Before the fix, the stale verified identity allowed the
restore to succeed against a changed bridge. After the fix, a historical
load invalidates the identity and the restore must refuse.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mochi.brain.causal import load_historical_bridge_checkpoint
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.session import TerrariumSession


@pytest.fixture
def session():
    ckpt = "checkpoints/grounding/childes_mvp07b_bridge.pt"
    return TerrariumSession(checkpoint_path=ckpt, seed=42, device="cpu")


def test_cross_weight_restore_is_refused(tmp_path, session):
    # 1. Save the verified session.
    save_path = tmp_path / "save.json"
    TerrariumSaveManager.save_to_file(save_path, session.habitat, session.memory_bank,
                                      session.appearance, str(session.checkpoint_path),
                                      seed=session.seed, brain=session.brain)

    # Sanity: restoring into the untouched brain succeeds.
    TerrariumSaveManager.load_from_file(save_path, habitat=session.habitat,
                                        memory_bank=session.memory_bank, brain=session.brain)

    # 2. Copy the checkpoint and tamper with a bridge weight.
    tampered = tmp_path / "tampered.pt"
    state = torch.load(session.checkpoint_path, map_location="cpu", weights_only=True)
    state["body_projector"]["proj.bias"] = state["body_projector"]["proj.bias"] + 1.0
    torch.save(state, tampered)

    assert session.brain.checkpoint_identity is not None

    # 3. Apply the tampered file through the historical loader.
    load_historical_bridge_checkpoint(session.brain, tampered)

    # The layout port must not inherit the strict load's identity.
    assert session.brain.checkpoint_identity is None
    prov = session.brain.historical_checkpoint_provenance
    assert prov["source_sha256"] != session.brain.get_ancestor_hash()

    # 4. Restoring the original save into the changed brain must now fail.
    with pytest.raises(ValueError, match="identity/configuration mismatch"):
        TerrariumSaveManager.load_from_file(save_path, habitat=session.habitat,
                                            memory_bank=session.memory_bank, brain=session.brain)


def test_failed_historical_load_preserves_identity_and_restore(tmp_path, session):
    """Re-review finding 1: a historical load that FAILS (malformed
    capabilities) must change nothing - weights, identity, provenance - so
    restoring the original save remains legitimate and succeeds."""
    save_path = tmp_path / "save.json"
    TerrariumSaveManager.save_to_file(save_path, session.habitat, session.memory_bank,
                                      session.appearance, str(session.checkpoint_path),
                                      seed=session.seed, brain=session.brain)

    # A payload with a valid bridge but malformed capabilities.
    bad = tmp_path / "bad_capabilities.pt"
    state = torch.load(session.checkpoint_path, map_location="cpu", weights_only=True)
    state["supported_verbs"] = ["look", "not-an-action"]
    torch.save(state, bad)

    identity_before = dict(session.brain.checkpoint_identity)
    body_before = {k: v.clone() for k, v in session.brain.body_projector.state_dict().items()}

    with pytest.raises(ValueError, match="Invalid historical action capabilities"):
        load_historical_bridge_checkpoint(session.brain, bad)

    # The failed load must not have mutated anything.
    assert session.brain.checkpoint_identity == identity_before
    for key, tensor in body_before.items():
        assert torch.equal(session.brain.body_projector.state_dict()[key], tensor)

    # Because the brain is genuinely unchanged, the original save restores.
    TerrariumSaveManager.load_from_file(save_path, habitat=session.habitat,
                                        memory_bank=session.memory_bank, brain=session.brain)

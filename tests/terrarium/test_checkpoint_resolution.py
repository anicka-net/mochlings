from pathlib import Path
import pytest
import torch
from transformers import GPT2Config

from mochi.actions import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import (
    CHECKPOINT_CATALOG,
    CheckpointSpec,
    resolve_checkpoint,
    sha256_file,
)
from mochi.terrarium.cli import parse_args


def test_cli_defaults_to_20hz_physics_and_latest_checkpoint():
    args = parse_args([])
    assert args.tick_rate == 20.0
    assert args.checkpoint is None
    assert args.checkpoint_id == "mvp-0.11"


def test_cli_port_and_host_configurable_via_args_and_env(monkeypatch):
    monkeypatch.delenv("MOCHI_PORT", raising=False)
    monkeypatch.delenv("MOCHI_HOST", raising=False)
    args = parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8765

    monkeypatch.setenv("MOCHI_HOST", "0.0.0.0")
    monkeypatch.setenv("MOCHI_PORT", "8777")
    args_env = parse_args([])
    assert args_env.host == "0.0.0.0"
    assert args_env.port == 8777

    args_override = parse_args(["--host", "127.0.0.1", "--port", "8788"])
    assert args_override.host == "127.0.0.1"
    assert args_override.port == 8788


def test_default_checkpoint_resolves_from_empty_checkout(tmp_path):
    """The distributed default must be obtainable from a fresh installation.

    The default id must point at a catalogued checkpoint with a real pinned
    Hub revision (an unpublished "pending-publication" artifact would break
    the ordinary launch path), and resolving it from an empty root must
    request exactly that pinned revision and install the downloaded bytes.
    """
    import hashlib

    from mochi.checkpoints import LATEST_CHECKPOINT_ID

    spec = CHECKPOINT_CATALOG[LATEST_CHECKPOINT_ID]
    assert spec.hf_commit != "pending-publication"
    assert len(spec.hf_commit) == 40 and all(c in "0123456789abcdef" for c in spec.hf_commit)

    payload = b"published-default-checkpoint-bytes"
    payload_digest = hashlib.sha256(payload).hexdigest()
    requests: list[dict] = []

    def fake_download(**kwargs):
        requests.append(dict(kwargs))
        source = tmp_path / "hub_source.pt"
        source.write_bytes(payload)
        return str(source)

    orig_spec = CHECKPOINT_CATALOG[LATEST_CHECKPOINT_ID]
    patched = CheckpointSpec(
        checkpoint_id=orig_spec.checkpoint_id,
        hf_repo=orig_spec.hf_repo,
        hf_commit=orig_spec.hf_commit,
        filename=orig_spec.filename,
        expected_sha256=payload_digest,
        expected_ancestor_repo=orig_spec.expected_ancestor_repo,
        expected_ancestor_revision=orig_spec.expected_ancestor_revision,
        expected_ancestor_hash=orig_spec.expected_ancestor_hash,
        schema_version=orig_spec.schema_version,
        action_vocabulary=orig_spec.action_vocabulary,
        local_path=orig_spec.local_path,
        description=orig_spec.description,
    )
    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as mp:
        mp.setitem(CHECKPOINT_CATALOG, LATEST_CHECKPOINT_ID, patched)
        resolved = resolve_checkpoint(
            checkpoint_id=LATEST_CHECKPOINT_ID,
            repo_root=tmp_path,
            allow_download=True,
            download_fn=fake_download,
        )

    assert resolved == tmp_path / spec.local_path
    assert resolved.read_bytes() == payload
    assert requests == [
        {
            "repo_id": spec.hf_repo,
            "filename": spec.filename,
            "revision": spec.hf_commit,
        }
    ]


def test_explicit_missing_checkpoint_never_falls_back(tmp_path):
    with pytest.raises(FileNotFoundError, match="No fallback checkpoint"):
        resolve_checkpoint(
            explicit_path=tmp_path / "missing.pt",
            repo_root=tmp_path,
            allow_download=True,
            download_fn=lambda **_: (_ for _ in ()).throw(AssertionError("must not download")),
        )


def test_catalog_checkpoint_downloads_when_missing_and_records_provenance(tmp_path, monkeypatch):
    source = tmp_path / "source.pt"
    source.write_bytes(b"mochi-checkpoint")
    expected_digest = sha256_file(source)

    orig_spec = CHECKPOINT_CATALOG["mvp-0.10"]
    test_spec = CheckpointSpec(
        checkpoint_id=orig_spec.checkpoint_id,
        hf_repo=orig_spec.hf_repo,
        hf_commit=orig_spec.hf_commit,
        filename=orig_spec.filename,
        expected_sha256=expected_digest,
        expected_ancestor_repo=orig_spec.expected_ancestor_repo,
        expected_ancestor_revision=orig_spec.expected_ancestor_revision,
        expected_ancestor_hash=orig_spec.expected_ancestor_hash,
        schema_version=orig_spec.schema_version,
        action_vocabulary=orig_spec.action_vocabulary,
        local_path=orig_spec.local_path,
        description=orig_spec.description,
    )
    monkeypatch.setitem(CHECKPOINT_CATALOG, "mvp-0.10", test_spec)

    resolved = resolve_checkpoint(
        checkpoint_id="mvp-0.10",
        repo_id="example/mochlings",
        revision="test-revision",
        repo_root=tmp_path,
        download_fn=lambda **_: str(source),
    )

    assert resolved == tmp_path / "checkpoints/grounding/childes_mvp010_bridge.pt"
    assert resolved.read_bytes() == b"mochi-checkpoint"
    assert sha256_file(resolved) == expected_digest
    provenance = resolved.with_suffix(".pt.provenance.json")
    assert provenance.exists()
    text = provenance.read_text(encoding="utf-8")
    assert '"repo_id": "example/mochlings"' in text
    assert '"requested_revision": "test-revision"' in text
    assert '"resolved_commit": null' in text  # Custom downloader supplied no Hub commit.
    assert expected_digest in text


def test_local_substituted_checkpoint_fails_verification(tmp_path):
    target = tmp_path / "checkpoints/grounding/childes_mvp010_bridge.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"corrupted-or-substituted-bytes")

    with pytest.raises(ValueError, match="does not match expected SHA-256"):
        resolve_checkpoint(
            checkpoint_id="mvp-0.10",
            repo_root=tmp_path,
            allow_download=False,
        )


def test_download_corrupted_artifact_fails_and_does_not_install(tmp_path):
    source = tmp_path / "bad_source.pt"
    source.write_bytes(b"wrong-checksum-payload")
    target = tmp_path / "checkpoints/grounding/childes_mvp010_bridge.pt"

    with pytest.raises(ValueError, match="failed SHA-256 verification"):
        resolve_checkpoint(
            checkpoint_id="mvp-0.10",
            repo_root=tmp_path,
            allow_download=True,
            download_fn=lambda **_: str(source),
        )

    assert not target.exists()


def test_offline_missing_catalog_checkpoint_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Offline mode forbids"):
        resolve_checkpoint(
            checkpoint_id="mvp-0.10",
            repo_root=tmp_path,
            allow_download=False,
        )


def test_unknown_checkpoint_id_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="Unknown checkpoint id"):
        resolve_checkpoint(
            checkpoint_id="mvp-nonexistent",
            repo_root=tmp_path,
        )


def test_safe_bridge_checkpoint_loading(tmp_path):
    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)
    ckpt_path = tmp_path / "test_bridge.pt"
    brain.save_bridge_checkpoint(ckpt_path)

    # Load should work cleanly with weights_only=True
    brain_target = MochiCausalBrain(config=config)
    brain_target.load_bridge_checkpoint(ckpt_path)


def test_empty_and_incomplete_checkpoints_rejected(tmp_path):
    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)

    empty_path = tmp_path / "empty.pt"
    torch.save({}, empty_path)
    with pytest.raises(ValueError, match="empty"):
        brain.load_bridge_checkpoint(empty_path)

    partial_path = tmp_path / "partial.pt"
    torch.save({"body_projector": {}}, partial_path)
    with pytest.raises(ValueError, match="missing"):
        brain.load_bridge_checkpoint(partial_path)


def test_legacy_5verb_checkpoint_masks_push(tmp_path):
    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)

    # Save a valid checkpoint then modify verb_head to have 5 rows
    ckpt_path = tmp_path / "test_5verb.pt"
    brain.save_bridge_checkpoint(ckpt_path)
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    w = data["verb_head"]["weight"]
    b = data["verb_head"]["bias"]
    data["verb_head"]["weight"] = w[[0, 1, 2, 3, 5]]
    data["verb_head"]["bias"] = b[[0, 1, 2, 3, 5]]
    del data["supported_verbs"]
    # Also adjust memory_projector to 23 dims to test memory migration
    mp_w = data["memory_projector"]["proj.weight"]
    data["memory_projector"]["proj.weight"] = torch.cat((mp_w[:, :19], mp_w[:, 20:]), dim=1)
    del data["speech_query_embed"]
    torch.save(data, ckpt_path)

    new_brain = MochiCausalBrain(config=config)
    new_brain.load_bridge_checkpoint(ckpt_path)

    assert ActionVerb.PUSH not in new_brain.supported_verbs
    assert len(new_brain.supported_verbs) == 5
    assert new_brain.verb_head.weight.data[4].abs().sum() == 0.0
    assert new_brain.verb_head.bias.data[4].item() == -10000.0
    assert not new_brain.has_speech_query


def test_ancestor_hash_mismatch_rejected(tmp_path):
    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)
    brain.model_name = "qyxu1994/instanton-childes-heavy"
    brain._cached_ancestor_hash = "real_ancestor_hash_123"

    ckpt_path = tmp_path / "bridge.pt"
    brain.save_bridge_checkpoint(ckpt_path)

    # Corrupt the ancestor hash in the checkpoint
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state["ancestor_hash"] = "tampered_hash_456"
    torch.save(state, ckpt_path)

    new_brain = MochiCausalBrain(config=config)
    new_brain.model_name = "qyxu1994/instanton-childes-heavy"
    new_brain._cached_ancestor_hash = "real_ancestor_hash_123"
    with pytest.raises(ValueError, match="CRITICAL ANCESTOR HASH MISMATCH"):
        new_brain.load_bridge_checkpoint(ckpt_path)


def test_custom_config_cross_loading_rejected(tmp_path):
    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)
    assert brain.model_name == "custom-config"
    ckpt_path = tmp_path / "mock_bridge.pt"
    brain.save_bridge_checkpoint(ckpt_path)

    # Attempt to load mock custom-config checkpoint onto production brain
    prod_brain = MochiCausalBrain(config=config)
    prod_brain.model_name = "qyxu1994/instanton-childes-heavy"
    with pytest.raises(ValueError, match="mock 'custom-config'"):
        prod_brain.load_bridge_checkpoint(ckpt_path)

    # Attempt to load production checkpoint onto custom-config brain
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state["ancestor_model_name"] = "qyxu1994/instanton-childes-heavy"
    torch.save(state, ckpt_path)
    custom_brain = MochiCausalBrain(config=config)
    with pytest.raises(ValueError, match="cannot be loaded on custom-config test brain"):
        custom_brain.load_bridge_checkpoint(ckpt_path)


def test_canonical_trainer_save_load_round_trip_preserves_all_modules(tmp_path):
    from mochi.grounding.trainer import SensorimotorTrainer

    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)
    trainer = SensorimotorTrainer(brain=brain)

    ckpt_path = tmp_path / "trainer_bridge.pt"
    trainer.save_bridge_checkpoint(ckpt_path)

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    expected_modules = [
        "body_projector",
        "entity_projector",
        "caretaker_projector",
        "working_projector",
        "memory_projector",
        "verb_head",
        "target_query_proj",
        "target_entity_proj",
        "action_query_embed",
        "null_target_logit",
    ]
    for mod in expected_modules:
        assert mod in state, f"Module {mod} missing from trainer checkpoint"

    new_brain = MochiCausalBrain(config=config)
    new_trainer = SensorimotorTrainer(brain=new_brain)
    new_trainer.load_bridge_checkpoint(ckpt_path)


def test_cli_and_named_checkpoint_revision_resolution(tmp_path):
    """Verify that named checkpoint resolution uses the catalogue spec's pinned hf_commit when no revision is given."""
    # 1. CLI defaults
    args_default = parse_args([])
    assert args_default.checkpoint_revision is None
    assert args_default.checkpoint_id == "mvp-0.11"

    args_010 = parse_args(["--checkpoint-id", "mvp-0.10"])
    assert args_010.checkpoint_revision is None
    assert args_010.checkpoint_id == "mvp-0.10"

    args_custom = parse_args(["--checkpoint-revision", "deadbeef1234"])
    assert args_custom.checkpoint_revision == "deadbeef1234"

    # 2. Hub resolution passes the spec's pinned commit when revision is None
    requested_revisions = []

    def mock_download(**kwargs):
        requested_revisions.append((kwargs.get("filename"), kwargs.get("revision")))
        src = tmp_path / "mock.pt"
        src.write_bytes(b"content")
        return str(src)

    # Test mvp-0.11 default resolution
    spec_011 = CHECKPOINT_CATALOG["mvp-0.11"]
    import pytest as _pytest
    from unittest.mock import patch

    with patch("mochi.checkpoints.sha256_file", return_value=spec_011.expected_sha256):
        res = resolve_checkpoint(
            checkpoint_id="mvp-0.11",
            revision=args_default.checkpoint_revision,  # None
            repo_root=tmp_path / "root1",
            allow_download=True,
            download_fn=mock_download,
        )
        assert requested_revisions[-1] == (spec_011.filename, spec_011.hf_commit)

    # Test mvp-0.10 resolution
    spec_010 = CHECKPOINT_CATALOG["mvp-0.10"]
    with patch("mochi.checkpoints.sha256_file", return_value=spec_010.expected_sha256):
        res = resolve_checkpoint(
            checkpoint_id="mvp-0.10",
            revision=args_010.checkpoint_revision,  # None
            repo_root=tmp_path / "root2",
            allow_download=True,
            download_fn=mock_download,
        )
        assert requested_revisions[-1] == (spec_010.filename, spec_010.hf_commit)

    # Test explicit override
    with patch("mochi.checkpoints.sha256_file", return_value=spec_011.expected_sha256):
        res = resolve_checkpoint(
            checkpoint_id="mvp-0.11",
            revision="explicit_override_rev",
            repo_root=tmp_path / "root3",
            allow_download=True,
            download_fn=mock_download,
        )
        assert requested_revisions[-1] == (spec_011.filename, "explicit_override_rev")



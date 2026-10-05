from pathlib import Path

import pytest

from mochi.checkpoints import resolve_checkpoint, sha256_file
from mochi.terrarium.cli import parse_args


def test_cli_defaults_to_20hz_physics_and_latest_checkpoint():
    args = parse_args([])
    assert args.tick_rate == 20.0
    assert args.checkpoint is None
    assert args.checkpoint_id == "mvp-0.10"


def test_explicit_missing_checkpoint_never_falls_back(tmp_path):
    with pytest.raises(FileNotFoundError, match="No fallback checkpoint"):
        resolve_checkpoint(
            explicit_path=tmp_path / "missing.pt",
            repo_root=tmp_path,
            allow_download=True,
            download_fn=lambda **_: (_ for _ in ()).throw(AssertionError("must not download")),
        )


def test_catalog_checkpoint_downloads_when_missing_and_records_provenance(tmp_path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"mochi-checkpoint")

    resolved = resolve_checkpoint(
        checkpoint_id="mvp-0.10",
        repo_id="example/mochlings",
        revision="test-revision",
        repo_root=tmp_path,
        download_fn=lambda **_: str(source),
    )

    assert resolved == tmp_path / "checkpoints/grounding/childes_mvp010_bridge.pt"
    assert resolved.read_bytes() == b"mochi-checkpoint"
    assert sha256_file(resolved) == sha256_file(source)
    provenance = resolved.with_suffix(".pt.provenance.json")
    assert provenance.exists()
    text = provenance.read_text(encoding="utf-8")
    assert '"repo_id": "example/mochlings"' in text
    assert '"revision": "test-revision"' in text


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
    from transformers import GPT2Config
    from mochi.brain.causal import MochiCausalBrain

    config = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    brain = MochiCausalBrain(config=config)
    ckpt_path = tmp_path / "test_bridge.pt"
    brain.save_bridge_checkpoint(ckpt_path)

    # Load should work cleanly with weights_only=True
    brain_target = MochiCausalBrain(config=config)
    brain_target.load_bridge_checkpoint(ckpt_path)


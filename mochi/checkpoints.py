"""Checkpoint catalogue, download, and provenance helpers for Project Mochi."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Callable, Optional


DEFAULT_HF_REPO = os.environ.get("MOCHI_HF_CHECKPOINT_REPO", "barbonara/mochlings")
DEFAULT_HF_REVISION = os.environ.get("MOCHI_HF_CHECKPOINT_REVISION", "main")
LATEST_CHECKPOINT_ID = "mvp-0.10"


@dataclass(frozen=True)
class CheckpointSpec:
    checkpoint_id: str
    filename: str
    local_path: str
    description: str


CHECKPOINT_CATALOG = {
    "mvp-0.7b": CheckpointSpec(
        checkpoint_id="mvp-0.7b",
        filename="childes_mvp07b_bridge.pt",
        local_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        description="MVP-0.7b working-state + episodic-memory sensorimotor bridge",
    ),
    "mvp-0.10": CheckpointSpec(
        checkpoint_id="mvp-0.10",
        filename="childes_mvp010_bridge.pt",
        local_path="checkpoints/grounding/childes_mvp010_bridge.pt",
        description="MVP-0.10 caretaker + PUSH + language-conditioned motor bridge",
    ),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_download(*, repo_id: str, filename: str, revision: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as err:
        raise RuntimeError(
            "huggingface_hub is required to fetch missing Mochi checkpoints. "
            "Install the project dependencies with 'pip install -e .'."
        ) from err

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="model",
    )


def resolve_checkpoint(
    *,
    explicit_path: str | Path | None = None,
    checkpoint_id: str = LATEST_CHECKPOINT_ID,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str = DEFAULT_HF_REVISION,
    repo_root: str | Path | None = None,
    allow_download: bool = True,
    download_fn: Optional[Callable[..., str]] = None,
) -> Path:
    """Resolve a bridge checkpoint without silently falling back to an older model.

    Explicit paths are strict: if the caller names a path and it does not exist,
    resolution fails rather than substituting another checkpoint.

    Named catalogue checkpoints are looked up in the repository-local checkpoints
    directory. If absent and downloads are allowed, the exact checkpoint filename
    is fetched from the configured Hugging Face model repo, copied into the
    expected local path, and accompanied by a SHA-256 provenance sidecar.
    """
    root = Path(repo_root) if repo_root is not None else Path.cwd()

    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            raise FileNotFoundError(
                f"Explicit checkpoint path does not exist: {path}. "
                "No fallback checkpoint will be substituted."
            )
        return path

    if checkpoint_id not in CHECKPOINT_CATALOG:
        known = ", ".join(sorted(CHECKPOINT_CATALOG))
        raise ValueError(f"Unknown checkpoint id '{checkpoint_id}'. Known ids: {known}")

    spec = CHECKPOINT_CATALOG[checkpoint_id]
    local_path = root / spec.local_path
    if local_path.exists():
        return local_path

    if not allow_download:
        raise FileNotFoundError(
            f"Required checkpoint '{checkpoint_id}' is missing at {local_path}. "
            "Offline mode forbids downloading it."
        )

    downloader = download_fn or _default_download
    try:
        cached_path = Path(
            downloader(
                repo_id=repo_id,
                filename=spec.filename,
                revision=revision,
            )
        )
    except Exception as err:
        raise FileNotFoundError(
            f"Required checkpoint '{checkpoint_id}' is missing locally and could not "
            f"be fetched from Hugging Face repo '{repo_id}' at revision '{revision}' "
            f"(expected file '{spec.filename}'). No older bridge will be used."
        ) from err

    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_path, local_path)

    provenance = {
        "checkpoint_id": checkpoint_id,
        "description": spec.description,
        "repo_id": repo_id,
        "revision": revision,
        "filename": spec.filename,
        "local_path": str(local_path),
        "sha256": sha256_file(local_path),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance_path = local_path.with_suffix(local_path.suffix + ".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return local_path

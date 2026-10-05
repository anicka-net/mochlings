#!/usr/bin/env python3
"""Publish a Project Mochi bridge checkpoint to the Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from huggingface_hub import HfApi

from mochi.checkpoints import CHECKPOINT_CATALOG, DEFAULT_HF_REPO, LATEST_CHECKPOINT_ID, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish a Project Mochi bridge checkpoint to Hugging Face")
    parser.add_argument("--checkpoint-id", default=LATEST_CHECKPOINT_ID, choices=sorted(CHECKPOINT_CATALOG))
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO)
    parser.add_argument("--path", default=None, help="Override local checkpoint path")
    parser.add_argument("--revision", default="main", help="Target HF revision/branch")
    parser.add_argument("--private", action="store_true", help="Create the HF model repo as private if it does not exist")
    parser.add_argument(
        "--model-card",
        default="huggingface/README.md",
        help="Project model card uploaded as README.md when present",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    spec = CHECKPOINT_CATALOG[args.checkpoint_id]
    path = Path(args.path or spec.local_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    digest = sha256_file(path)
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    card = Path(args.model_card)
    if card.exists():
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            revision=args.revision,
            commit_message="Update Project Mochi checkpoint model card",
        )

    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=spec.filename,
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        commit_message=f"Publish Project Mochi {args.checkpoint_id} bridge",
    )

    manifest = {
        "checkpoint_id": args.checkpoint_id,
        "filename": spec.filename,
        "description": spec.description,
        "sha256": digest,
        "ancestor_model": "qyxu1994/instanton-childes-heavy",
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        manifest_path = Path(handle.name)

    try:
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=f"{spec.filename}.manifest.json",
            repo_id=args.repo_id,
            repo_type="model",
            revision=args.revision,
            commit_message=f"Record provenance for Project Mochi {args.checkpoint_id}",
        )
    finally:
        manifest_path.unlink(missing_ok=True)

    print(f"Published {args.checkpoint_id}: {args.repo_id}/{spec.filename}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

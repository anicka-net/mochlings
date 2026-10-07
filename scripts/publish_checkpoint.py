#!/usr/bin/env python3
"""Publish Project Mochi bridge checkpoints atomically to the Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from huggingface_hub import CommitOperationAdd, HfApi
import torch

from mochi.checkpoints import (
    CHECKPOINT_CATALOG,
    DEFAULT_HF_REPO,
    LATEST_CHECKPOINT_ID,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish Project Mochi bridge checkpoints atomically to Hugging Face")
    parser.add_argument(
        "--checkpoint-id",
        default="all",
        choices=["all"] + sorted(CHECKPOINT_CATALOG),
        help="Checkpoint ID to publish, or 'all' to publish all catalogue checkpoints in one commit",
    )
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO)
    parser.add_argument("--path", default=None, help="Override local checkpoint path (only when a single checkpoint-id is specified)")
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

    if args.checkpoint_id == "all":
        target_specs = list(CHECKPOINT_CATALOG.values())
        if args.path is not None:
            raise ValueError("--path cannot be used with --checkpoint-id all")
    else:
        target_specs = [CHECKPOINT_CATALOG[args.checkpoint_id]]

    operations: List[CommitOperationAdd] = []

    # 1. Stage model card
    card_path = Path(args.model_card)
    if card_path.exists():
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_path)))

    # 2. Validate and stage each checkpoint + manifest
    for spec in target_specs:
        path = Path(args.path) if (args.path and len(target_specs) == 1) else Path(spec.local_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found for {spec.checkpoint_id}: {path}")

        # Compute digest and verify against catalogue expected SHA if set
        digest = sha256_file(path)
        if spec.expected_sha256 and digest != spec.expected_sha256:
            raise ValueError(f"Digest mismatch for {path}: expected {spec.expected_sha256}, got {digest}")

        # Validate checkpoint schema and deserialization
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid payload format in {path}: expected dict, got {type(payload)}")

        required_keys = {
            "ancestor_model_name",
            "ancestor_hash",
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
        }
        missing = required_keys - set(payload.keys())
        if missing:
            raise ValueError(f"Checkpoint {path} missing required schema keys: {sorted(missing)}")

        # Construct validated manifest from payload
        # supported_verbs: the payload's own top-level vocabulary is authoritative;
        # metadata is arbitrary extra context and must never override it.
        supported_verbs_payload = payload.get("supported_verbs")
        manifest = {
            "checkpoint_id": spec.checkpoint_id,
            "filename": spec.filename,
            "description": spec.description,
            "sha256": digest,
            "ancestor_model": payload.get("ancestor_model_name", "qyxu1994/instanton-childes-heavy"),
            "ancestor_hash": payload.get("ancestor_hash", ""),
            "format_version": payload.get("format_version", 1.0),
            "supported_verbs": [
                v.value if hasattr(v, "value") else str(v)
                for v in (
                    supported_verbs_payload
                    if supported_verbs_payload is not None
                    else spec.action_vocabulary
                )
            ],
        }

        # Stage checkpoint binary
        operations.append(CommitOperationAdd(path_in_repo=spec.filename, path_or_fileobj=str(path)))

        # Stage manifest JSON
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        operations.append(
            CommitOperationAdd(path_in_repo=f"{spec.filename}.manifest.json", path_or_fileobj=manifest_bytes)
        )
        print(f"Validated {spec.checkpoint_id}: {spec.filename} (sha256={digest})")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    commit_desc = "all checkpoints" if len(target_specs) > 1 else target_specs[0].checkpoint_id
    commit_info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=operations,
        commit_message=f"Atomic release of Project Mochi {commit_desc} and model card",
        revision=args.revision,
    )

    print("\n====================================================================")
    print(" ✅ ATOMIC RELEASE SUCCESSFUL")
    print(f"    Repository: {args.repo_id}")
    print(f"    Commit SHA: {commit_info.oid}")
    print(f"    Operations: {len(operations)} files staged and committed atomically")
    print("====================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

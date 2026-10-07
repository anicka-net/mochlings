#!/usr/bin/env python3
"""Fetch a named Project Mochi bridge checkpoint if it is not present locally."""

from __future__ import annotations

import argparse
from pathlib import Path

from mochi.checkpoints import (
    CHECKPOINT_CATALOG,
    DEFAULT_HF_REPO,
    DEFAULT_HF_REVISION,
    LATEST_CHECKPOINT_ID,
    resolve_checkpoint,
    sha256_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a published Project Mochi bridge checkpoint")
    parser.add_argument("--checkpoint-id", default=LATEST_CHECKPOINT_ID, choices=sorted(CHECKPOINT_CATALOG))
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO)
    parser.add_argument("--revision", default=None, help="Explicit revision override (defaults to catalogue spec)")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    path = resolve_checkpoint(
        checkpoint_id=args.checkpoint_id,
        repo_id=args.repo_id,
        revision=args.revision,
        repo_root=Path(args.repo_root),
        allow_download=True,
    )
    print(path)
    print(f"sha256={sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Concept generation helper for Project Mochi visual redesign.

Calls the Google Gemini API generateContent endpoint with image response modality,
saves generated concept images, enforces project provenance invariants, and refuses
prompts referencing legacy reference games.

Stdlib only: urllib, json, base64, hashlib, datetime.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

FORBIDDEN_TERMS = [
    "creatures",
    "norn",
    "albia",
    "grendel",
    "ettin",
    "creature labs",
]

TOOL_ID = "scripts/concept_gen.py"
RECORD_STATUS = "concept-reference-only"
LICENCE_NOTE = (
    "Generated via Google Gemini API; subject to Google Generative AI terms; "
    "reference only until reviewed — not a shipping asset"
)


def check_prompt(text: str) -> str | None:
    """Check text for forbidden reference-game terms.

    Returns the first matching forbidden term if found, or None if clean.
    Case-insensitive matching.
    """
    text_lower = text.lower()
    for term in FORBIDDEN_TERMS:
        if term in text_lower:
            return term
    return None


def build_record(
    file_path: str | Path,
    image_sha256: str | bytes,
    model: str,
    model_version: str | None,
    prompt_file: str | Path,
    prompt_sha256: str,
    prompt_text: str,
    refs: list[dict[str, str]],
    created_utc: str | None = None,
    seed_note: str | None = None,
    **kwargs,
) -> dict:
    """Build a compliant provenance dictionary record."""
    if isinstance(image_sha256, (bytes, bytearray)):
        sha256_hex = hashlib.sha256(image_sha256).hexdigest()
    else:
        sha256_hex = str(image_sha256)

    if created_utc is None:
        created_utc = datetime.now(timezone.utc).isoformat()

    record = {
        "file": str(file_path),
        "sha256": sha256_hex,
        "model": model,
        "model_version": model_version or model,
        "prompt_file": str(prompt_file),
        "prompt_sha256": prompt_sha256,
        "prompt_text": prompt_text,
        "refs": refs,
        "created_utc": created_utc,
        "tool": TOOL_ID,
        "status": RECORD_STATUS,
        "licence_note": LICENCE_NOTE,
    }
    if seed_note:
        record["seed_note"] = seed_note
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate concept images via Gemini API with provenance logging."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Gemini model identifier (e.g. gemini-2.5-flash-image)",
    )
    parser.add_argument(
        "--prompt-file",
        type=str,
        required=True,
        help="Path to prompt text file",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Target output image path (e.g. art/concepts/creature_side.png)",
    )
    parser.add_argument(
        "--ref",
        type=str,
        nargs="*",
        default=[],
        help="Optional reference image path(s)",
    )
    parser.add_argument(
        "--seed-note",
        type=str,
        default=None,
        help="Optional reproducibility or prompt variation note",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    # Read prompt text
    prompt_path = Path(args.prompt_file)
    try:
        prompt_bytes = prompt_path.read_bytes()
        prompt_text = prompt_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        print(f"Error reading prompt file {args.prompt_file}: {e}", file=sys.stderr)
        sys.exit(2)

    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()

    # Refuse forbidden terms
    forbidden = check_prompt(prompt_text)
    if forbidden:
        print(
            f"Error: Prompt contains forbidden term '{forbidden}'. "
            "Project rule: never prompt with reference game's names (AGENTS.md / visual redesign spec).",
            file=sys.stderr,
        )
        sys.exit(3)

    # API Key from environment
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(2)

    # Process reference images
    ref_records = []
    parts = []
    for ref_str in args.ref:
        ref_path = Path(ref_str)
        if not ref_path.exists():
            print(f"Error: Reference image {ref_str} does not exist.", file=sys.stderr)
            sys.exit(2)
        ref_bytes = ref_path.read_bytes()
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()
        ref_records.append({"path": str(ref_path), "sha256": ref_sha})

        ext = ref_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            mime_type = "image/jpeg"
        elif ext == ".webp":
            mime_type = "image/webp"
        else:
            mime_type = "image/png"

        b64_data = base64.b64encode(ref_bytes).decode("ascii")
        parts.append({
            "inline_data": {
                "mime_type": mime_type,
                "data": b64_data,
            }
        })

    # Append prompt text part
    parts.append({"text": prompt_text})

    # Prepare payload
    payload = {
        "contents": [
            {"parts": parts}
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"]
        }
    }
    payload_bytes = json.dumps(payload).encode("utf-8")

    endpoint_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent?key={api_key}"
    )

    req = urllib.request.Request(
        endpoint_url,
        data=payload_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            resp_body = resp.read().decode("utf-8")
            response_data = json.loads(resp_body)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(err_body, file=sys.stderr)
        sys.exit(2)
    except urllib.error.URLError as e:
        print(f"URLError: {e.reason}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"Request failed: {e}", file=sys.stderr)
        sys.exit(2)

    # Extract images from response
    model_version = response_data.get("modelVersion") or args.model
    images = []
    for candidate in response_data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and "data" in inline:
                b64_data = inline["data"]
                try:
                    img_bytes = base64.b64decode(b64_data)
                    images.append(img_bytes)
                except Exception as e:
                    print(f"Failed to decode base64 image data: {e}", file=sys.stderr)

    if not images:
        print("Error: No images returned in Gemini response.", file=sys.stderr)
        sys.exit(2)

    # Save images and record provenance
    base_out = Path(args.out)
    base_out.parent.mkdir(parents=True, exist_ok=True)

    provenance_path = Path("art/concepts/provenance.jsonl")
    provenance_path.parent.mkdir(parents=True, exist_ok=True)

    for i, img_bytes in enumerate(images):
        if i == 0:
            target_path = base_out
        else:
            target_path = base_out.with_name(f"{base_out.stem}_{i}{base_out.suffix}")

        target_path.write_bytes(img_bytes)
        img_sha = hashlib.sha256(img_bytes).hexdigest()

        record = build_record(
            file_path=str(target_path),
            image_sha256=img_sha,
            model=args.model,
            model_version=model_version,
            prompt_file=str(args.prompt_file),
            prompt_sha256=prompt_sha256,
            prompt_text=prompt_text,
            refs=ref_records,
            seed_note=args.seed_note,
        )

        with open(provenance_path, "a", encoding="utf-8") as pf:
            pf.write(json.dumps(record) + "\n")

        print(f"Generated concept {target_path} (recorded in {provenance_path})")


if __name__ == "__main__":
    main()

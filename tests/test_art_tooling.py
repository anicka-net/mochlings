"""Unit and integration tests for art layout guides and concept generation tooling."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from scripts.concept_gen import build_record, check_prompt
from scripts.make_layout_guides import generate_guides


def test_make_layout_guides_against_fake_manifest(tmp_path: Path) -> None:
    """Test make_layout_guides CLI against a fake manifest with custom --out."""
    manifest_data = {
        "frames": [
            {
                "name": "idle_follow",
                "scroll": [0.0, 418.0],
            },
            {
                "name": "zone_surf_main",
                "scroll": [720.0, 418.0],
            },
        ]
    }
    manifest_file = tmp_path / "fake_manifest.json"
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    out_dir = tmp_path / "guides_out"

    # Test via subprocess invocation to verify CLI argument handling (--manifest, --out)
    cmd = [
        sys.executable,
        "scripts/make_layout_guides.py",
        "--manifest",
        str(manifest_file),
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0

    # 1. Assert PNG files generated
    png_idle = out_dir / "guide_idle_follow.png"
    json_idle = out_dir / "guide_idle_follow.json"
    png_main = out_dir / "guide_zone_surf_main.png"
    json_main = out_dir / "guide_zone_surf_main.json"

    assert png_idle.exists()
    assert json_idle.exists()
    assert png_main.exists()
    assert json_main.exists()

    # 2. Assert PNG signature and 1280x772 size via IHDR parsing
    for png_path in [png_idle, png_main]:
        png_bytes = png_path.read_bytes()
        # PNG signature: 8 bytes
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature in {png_path}"
        # IHDR chunk: length (4 bytes), type "IHDR" (4 bytes), width (4 bytes), height (4 bytes)
        ihdr_len = struct.unpack(">I", png_bytes[8:12])[0]
        assert ihdr_len == 13, f"Unexpected IHDR chunk length in {png_path}"
        chunk_type = png_bytes[12:16]
        assert chunk_type == b"IHDR", f"Expected IHDR chunk in {png_path}"
        width, height = struct.unpack(">II", png_bytes[16:24])
        assert (width, height) == (1280, 772), f"Expected 1280x772, got {width}x{height} in {png_path}"

    # 3. Assert JSON lists surf_nest for idle_follow
    idle_info = json.loads(json_idle.read_text(encoding="utf-8"))
    assert "surfaces" in idle_info
    assert "visible_surface_ids" in idle_info
    assert "surf_nest" in idle_info["visible_surface_ids"]
    assert any(s["id"] == "surf_nest" for s in idle_info["surfaces"])


def test_concept_gen_forbidden_terms_check() -> None:
    """Import-level test of check_prompt for forbidden reference game terms."""
    # Clean prompts should return None
    assert check_prompt("A peaceful room with a mossy floor and wooden shelves.") is None
    assert check_prompt("A curious creature inspecting a round blue pod.") is None
    assert check_prompt("Natural history terrarium concept art, side-view cross section.") is None

    # Forbidden terms (case-insensitive) should return the detected term
    assert check_prompt("Concept inspired by Creatures series") == "creatures"
    assert check_prompt("A sleeping Norn in the nest") == "norn"
    assert check_prompt("Landscape of Albia") == "albia"
    assert check_prompt("A green GRENDEL standing near the water") == "grendel"
    assert check_prompt("An Ettin carrying a block") == "ettin"
    assert check_prompt("Style of Creature Labs 1996") == "creature labs"


def test_concept_gen_build_record() -> None:
    """Import-level test of provenance record builder ensuring all required fields."""
    sample_img_bytes = b"fake_png_image_data_12345"
    expected_sha256 = "fb3db0c40baf8c26c707177cbc3706a6267031456384aa8100fb424cfac45138"

    refs = [
        {"path": "art/guides/guide_idle_follow.png", "sha256": "abc123refhash"}
    ]

    record = build_record(
        file_path="art/concepts/test_concept.png",
        image_sha256=sample_img_bytes,
        model="gemini-2.5-flash-image",
        model_version="gemini-2.5-flash-image-001",
        prompt_file="art/concepts/prompts/creature_side.txt",
        prompt_sha256="def456prompthash",
        prompt_text="A quadruped artificial organism standing in side profile.",
        refs=refs,
        created_utc="2026-10-16T12:00:00+00:00",
        seed_note="phenotype-A profile variant",
    )

    required_fields = [
        "file",
        "sha256",
        "model",
        "model_version",
        "prompt_file",
        "prompt_sha256",
        "prompt_text",
        "refs",
        "created_utc",
        "tool",
        "status",
        "licence_note",
    ]

    for field in required_fields:
        assert field in record, f"Missing required field '{field}' in provenance record"

    assert record["file"] == "art/concepts/test_concept.png"
    assert record["sha256"] == expected_sha256
    assert record["model"] == "gemini-2.5-flash-image"
    assert record["model_version"] == "gemini-2.5-flash-image-001"
    assert record["prompt_file"] == "art/concepts/prompts/creature_side.txt"
    assert record["prompt_sha256"] == "def456prompthash"
    assert record["prompt_text"] == "A quadruped artificial organism standing in side profile."
    assert record["refs"] == refs
    assert record["created_utc"] == "2026-10-16T12:00:00+00:00"
    assert record["tool"] == "scripts/concept_gen.py"
    assert record["status"] == "concept-reference-only"
    assert record["licence_note"] == (
        "Generated via Google Gemini API; subject to Google Generative AI terms; "
        "reference only until reviewed — not a shipping asset"
    )
    assert record["seed_note"] == "phenotype-A profile variant"

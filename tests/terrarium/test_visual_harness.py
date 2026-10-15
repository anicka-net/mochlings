"""Test deterministic visual review screenshot harness."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

PNG_SIG = b"\x89PNG\r\n\x1a\n"


@pytest.mark.skipif(
    not (shutil.which("godot") and shutil.which("Xvfb")),
    reason="godot and Xvfb required for visual harness test",
)
def test_visual_harness(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    harness_script = repo_root / "scripts/visual_harness.py"

    cmd = [
        sys.executable,
        str(harness_script),
        "--out",
        str(tmp_path),
        "--seed",
        "42",
    ]
    res = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=300,
    )
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)

    assert res.returncode == 0, f"Harness exited with code {res.returncode}:\n{res.stdout}\n{res.stderr}"

    manifest_file = tmp_path / "manifest.json"
    assert manifest_file.exists(), f"manifest.json missing in {tmp_path}"

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest.get("seed") == 42
    assert "git_head" in manifest
    assert "frames" in manifest

    frames = manifest["frames"]
    frame_names = {f["name"] for f in frames}

    # Assert contains >= 5 zone_* frames
    zone_frames = [n for n in frame_names if n.startswith("zone_")]
    assert len(zone_frames) >= 5, f"Expected at least 5 zone_* frames, found {zone_frames}"

    # Assert contains idle_follow, walk_0..walk_3, overview_full
    for required in ("idle_follow", "walk_0", "walk_1", "walk_2", "walk_3", "overview_full"):
        assert required in frame_names, f"Expected frame '{required}' in manifest frames"

    # Assert every listed file is a non-empty PNG (check 8-byte PNG signature)
    for f in frames:
        fname = f["file"]
        fpath = tmp_path / fname
        assert fpath.exists(), f"Frame file {fname} does not exist in {tmp_path}"
        assert fpath.stat().st_size > 0, f"Frame file {fname} is empty"
        with fpath.open("rb") as fp:
            sig = fp.read(8)
            assert sig == PNG_SIG, f"File {fname} has invalid PNG signature: {sig!r}"

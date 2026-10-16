"""Static contract for the Phase 2 painted cut-out creature rig."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
VIEW = (ROOT / "terrarium/scripts/mochling_view.gd").read_text(encoding="utf-8")
SHADER = (ROOT / "terrarium/shaders/coat_rig.gdshader").read_text(encoding="utf-8")
SHADER_CODE = re.sub(r"//[^\n]*", "", SHADER)


def _func(name: str) -> str:
    start = VIEW.index(f"func {name}")
    end = VIEW.find("\nfunc ", start + 1)
    return VIEW[start:] if end == -1 else VIEW[start:end]


def test_rig_parts_present_with_provenance():
    for part in ("bodyhead", "leg", "ear", "tail"):
        assert (ROOT / f"terrarium/art/creature/part_{part}.png").exists()
    prov = (ROOT / "terrarium/art/provenance.jsonl").read_text(encoding="utf-8")
    for part in ("bodyhead", "leg", "ear", "tail"):
        assert f"terrarium/art/creature/part_{part}.png" in prov


def test_rig_falls_back_to_procedural_creature():
    for fn in ("_draw", "_on_draw_body", "_on_draw_face"):
        assert "if _rig_ready:" in _func(fn + "()")


def test_rig_motion_has_only_authoritative_drivers():
    rig_src = "".join(
        _func(f)
        for f in ("_rig_xf", "_rig_ear_params", "_rig_tail_params", "_rig_leg_rot", "_draw_rig_body", "_draw_rig_face")
    )
    # No free-running clocks, randomness or idle wiggle on the rig; _anim_time only inside the EAT window.
    assert "randf" not in rig_src
    assert "Time." not in rig_src
    for line in rig_src.splitlines():
        if "_anim_time" in line:
            assert "chew" in line, f"_anim_time drives a non-chew channel: {line.strip()}"
    # Limb swing only while moving, driven by distance-integrated gait phase.
    leg = _func("_rig_leg_rot")
    assert "if not _is_moving" in leg and "_gait_phase" in leg
    # Eyes follow neural gaze only; caretaker pointing must not reach the rig.
    assert "pointed_entity_id" not in VIEW
    assert "_gaze_offset" in _func("_draw_rig_face")


def test_coat_rig_shader_is_time_free_and_glow_free():
    assert "TIME" not in SHADER_CODE
    assert "glow" not in SHADER_CODE.lower()
    assert re.search(r"uniform vec4 base_color", SHADER)

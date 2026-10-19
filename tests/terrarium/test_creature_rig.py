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


def test_rig_anchors_are_normalized_within_the_part_image():
    """Anchors are fractions of part_bodyhead.png; a value outside [0, 1] silently clips a part."""
    anchors = re.findall(r"^const (RIG_[A-Z_]+_ANCHOR) := Vector2\(([-\d.]+), ([-\d.]+)\)$", VIEW, re.M)
    assert anchors, "no rig anchors found"
    for name, x, y in anchors:
        fx, fy = float(x), float(y)
        assert 0.0 <= fx <= 1.0, f"{name}.x out of image bounds: {fx}"
        assert 0.0 <= fy <= 1.0, f"{name}.y out of image bounds: {fy}"


def test_rig_mirrors_on_facing_without_swapping_in_a_second_body_pose():
    """The turn must stay a mirror of one painted body.

    A second authored 3/4 body pose was trialled and rejected: the concept-sheet 3/4 view is
    painted close-up, so swapping it in at body scale changed the creature's proportions
    mid-turn. The plain mirror is the accepted Phase 2/3 behaviour.
    """
    assert "bodyhead_turn" not in VIEW
    assert "TODO(phase3): authored three-quarter turn frames" in VIEW
    xf = _func("_rig_xf")
    # Foreshortening only: the width ease never collapses the rig to a sliver.
    ease = re.search(r"lerpf\(([\d.]+), 1\.0, absf\(facing\)\)", xf)
    assert ease, "_rig_xf must ease width by |facing|"
    assert float(ease.group(1)) >= 0.85, "turn ease narrows the body too aggressively"


def test_coat_rig_selects_part_role_without_touching_texture_alpha():
    """Part role is carried on modulate.a, so the painted cut-out alpha must survive intact."""
    fragment = SHADER.split("void fragment()", 1)[1]
    assert "modulate.a < 0.75" in fragment
    assert "modulate.a < 0.95" in fragment
    # The output alpha is the painted alpha, never the role marker.
    assert re.search(r"COLOR = vec4\([^)]*paint\.a\)", fragment), "output alpha must come from the paint"
    # The ear branch must not apply the torso coat blotches.
    ear_branch = fragment.split("modulate.a < 0.75", 1)[1].split("else if", 1)[0]
    assert "spot_mask" not in ear_branch, "ear plumes must not receive body blotches"

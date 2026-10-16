# Phase 2 work-in-progress handoff (2026-10-16)

Branch `wip/phase2-habitat`, created from `feat/visual-phase0-cleanup` @ f456a69. This branch is **UNREVIEWED WIP**: do not merge it,
and do not treat it as accepted.

## Gate decisions (user approved 2026-10-16: "Sounds great, please go ahead")
Champions are habitat_v1, creature_v2 and objects_v3 (art/concepts/v1). Proceeding to Phase 2 with a paint-over/texture approach.

## Done / in this commit (unreviewed)
- D7 (Gemini, prompt in artifacts/phase2_wip/d7.txt, which is gitignored; a copy is kept in /tmp/mochi-agy):
  - terrarium_view.gd layered habitat is now drawn from topology_data with world-anchored textured polygons. It has
    parallax backdrop, back wall, topology-derived arches, baked light gradient, per-zone slab materials, moss strips, props,
    sprite objects with procedural fallback, and new terrarium/scripts/foreground_layer.gd.
  - New test file: tests/terrarium/test_topology_rendering.py.
  - Gemini reported pytest: 1 failed / 143 passed. The expected failure is
    tests/terrarium/test_layered_habitat.py::test_visualizer_ledge_and_ramp_parity_with_topology, because it parses the deleted
    hardcoded calls. TODO (reviewer): replace it with a parity test that asserts rendering iterates topology_data. Do not just
    delete it.
  - NOT yet verified by the reviewer: diff review, the Godot validator, harness screenshots.
- Assets: only tex_earth, tex_stone_wall and tex_wood were generated before the image quota ran out (429 on gemini-3.1-flash-image
  via agy). They are copied into terrarium/art/, but no provenance records exist yet. TODO: add records to
  art/concepts/provenance.jsonl, or keep a terrarium/art/PROVENANCE.md, before any review. Missing textures fall back to flat colours.

## Remaining assets (spec: artifacts/phase2_wip/assets_gen/assets.json; generation script task.txt in the same folder)
tex_stone_floor, tex_root, strip_moss, backdrop_deep, prop_nest/lamp/pots/roots/pillar/glass/foreground/puddle,
obj_circle/triangle/square/star. Props use a magenta (#FF00FF) background that must be keyed to alpha before use
(TODO: a small stdlib/magick key script). Re-run the generation when quota resets.

## Next steps
1. Review the D7 diff against the spec in d7.txt (no hardcoded coords, no kind/is_edible in _draw_entity, foreground clamp).
2. Fix or replace the parity test; run pytest, run_playtest_validation.sh, and visual_harness.py, then inspect the screenshots.
3. Generate the remaining assets, key the magenta backgrounds, and add provenance.
4. Then the creature rig (Phase 2 item 3) and the motion state machine (item 4).

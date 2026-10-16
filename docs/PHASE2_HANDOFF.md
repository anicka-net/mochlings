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

## Update 2026-10-16 (after review, commit bb70b87)
- I reviewed the D7 diff against the spec, and it is accepted. Changes I made during review:
  - Replaced the legacy parity test with a contract test. It checks that the topology is canonical, that the renderer reads
    only real surface fields, and that no topology point literal appears in terrarium_view.gd. I verified that the test fails
    when a hardcoded `Vector2(7.0, 12.5)` is reintroduced.
  - Level-0 ground is now one continuous mass carved to the side walls; short ground-level ramps fill the gaps.
  - The wood and root textures keep their painted aspect ratio (TEX_ASPECT).
  - The back wall uses a 6 m tile and is darker.
- Verified: pytest 328 passed, 0 failed; validator ALL PASS; harness frames render.
- Provenance for the 3 textures is in terrarium/art/provenance.jsonl (status: development placeholder, licensing unrecorded).
- The second generation run (assets_rest.json) failed on all 16 assets with 429 quota on gemini-3.1-flash-image. Re-run with:
  `cd artifacts/phase2_wip/assets_gen && agy --model gemini-3.8-flash-medium --sandbox --dangerously-skip-permissions
  --print-timeout 3400s -p="$(cat task_rest.txt)"` (style_ref.png and objects_ref.png must be in the same folder).
- Visual state (harness overview): the textured wall, wood shelves, earth ground and arches render. Because the moss, root,
  stone-floor, backdrop and prop textures are missing, those parts still show flat fallback colours (grey stone floor, brown
  bridge, dark arches). Objects still use the old glossy procedural drawing until the obj_*.png files exist.

## Update 2026-10-16 (OpenRouter assets)
- All 19 habitat/object assets are now in terrarium/art/. The remaining 16 were generated with scripts/asset_gen_openrouter.py
  (OpenRouter, google/gemini-3.1-flash-image, key ~/.openrouter_api_key) for about $1.15 in total, using the same verbatim
  prompts and refs. Magenta was keyed with ImageMagick (fuzz 30%, alpha erode+blur, despill), then trimmed and resized to
  <=1024 px. Provenance, including raw and processed sha256 and the postprocess recipe, is in terrarium/art/provenance.jsonl.
- Fix: back props and front props skip ramps (a duplicate puddle had appeared on ramp_nest_main / ramp_main_alcove).
- Harness frames are now not bit-identical across runs, only in frames that contain the creature (1-67 px AE of 1M).
  Frames without the creature are identical. TODO: find the source (likely sub-pixel creature placement over textured
  ground); if it is benign, compare with a small AE tolerance.
- Remaining visual issues (reviewer):
  - The creature is still the pink front-facing plush. Next: cut-out rig from creature_v2.
  - The arch openings have hard edges.
  - The pillar on the main floor stands in front of the lower-mid ramp.
  - Objects are about 25% smaller than in the concept art.

## Update 2026-10-16 (creature rig)
- Harness determinism is fixed: facing, heading, gait phase and gaze are pinned per capture. All frames are byte-identical
  across runs except science_overlay, whose inference-latency readout is genuine wall-clock telemetry.
- Habitat: the arch rims are now soft inner shadows. Support pillars step sideways until they no longer cross a ramp.
- Creature: a painted cut-out rig in mochling_view.gd, with the procedural Phase-0 creature kept as fallback.
  - Parts: terrarium/art/creature/part_{bodyhead,leg,ear,tail}.png. These are neutral-grey paintings made with
    OpenRouter google/gemini-3-pro-image from creature_v2. Provenance is in terrarium/art/provenance.jsonl.
  - Coat: tinted by the new terrarium/shaders/coat_rig.gdshader, which uses phenotype base/accent colours, a
    domain-warped wave pattern keyed by pattern_seed, and fatigue softening. It has no TIME and no glow.
  - Profile view mirrors on facing. A turn is approximated by narrowing the rig.
  - Every channel has an authoritative driver:
    - Legs swing in a diagonal gait from _gait_phase (moving only), and the tail sways slightly while moving.
    - The ear flattens on recoil and perks on look.
    - The eyelid follows fatigue_level, and the glint follows the neural gaze.
    - Chewing happens only in the EAT window.
    - Breathing is capped at 1.5%.
  - Phenotype hooks: body_scale, ear_size/ear_shape (round = shorter and wider, floppy = rotated down), tail_shape
    (slim/puff/curled), eye_scale, base/accent/eye colour, pattern_seed.
  - Static contract: tests/terrarium/test_creature_rig.py.
- Known rig TODOs:
  - There is no authored three-quarter turn frame.
  - The leg-to-body seam is visible at the hips.
  - The ear plume is pale and close to white under pink coats; consider multiplying it by the accent colour.
  - Variation between Mochlings is limited to the existing appearance fields. Designing genome-to-phenotype is MVP-1,
    so not now.

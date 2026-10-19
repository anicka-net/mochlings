# Phase 2 visual work history (2026-10-16–19)

Current integration and verification: [2026-10-19 consolidation](INTEGRATION-20261019.md).
Anna requested reconciliation of PR 8 and the visual branches on 2026-10-19.
The dated entries below retain the original development history; their TODOs and
branch restrictions describe their recorded state, not the current merge decision.

Visual source: `wip/phase2-habitat` through `372361a`, including phase 0 at `f456a69`.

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

## Update 2026-10-19 (rig rough edges, science panels, harness determinism)
Scope: reviewer pass that closed the three creature rough edges, reskinned the F2 memory panel, and made the
harness deterministic again. No backend, model, protocol, action or topology semantics changed.

### Creature rough edges closed
- **Leg seam / rump lumps.** `part_bodyhead.png` and `part_leg.png` were re-post-processed deterministically
  (`artifacts/phase2_wip/creature_gen/raw/` -> shipped PNG):
  - `part_bodyhead.png`: a single smooth convex belly curve plus a rounded rump replaces the amputated
    limb stumps and tail nub that previously hung below the torso; stump creases and the eye-socket hollow are
    softened so the flank and face read as clean fur.
  - `part_leg.png`: the painted dark contour around the upper hip is removed by propagating interior fur outward,
    and the top of the leg is alpha-feathered, so a near leg blends into the flank instead of sitting on it like a
    pasted doll joint.
  - Anchors are now measured off the processed image rather than guessed. Opaque bbox is `x[0.043..1.0]`,
    `y[0..0.829]`; the crown sits at `xf≈0.775, yf=0`; the widest row is `yf=0.398`.
    `RIG_BODY_BOTTOM_FRAC=0.84`, `RIG_CLEARANCE=11`, `RIG_FORE_ANCHOR=(0.51,0.62)`, `RIG_HIND_ANCHOR=(0.20,0.62)`,
    `RIG_LEG_SWING=0.28`, `pivot_y=0.18`. The leg is now laid out so its paw lands exactly on the rig ground line.
- **Ear tint.** `part_ear.png` root stem de-outlined and bottom 18 % alpha-feathered; highlights pulled back so the
  plume no longer blows out to chalk under pink coats.
  `coat_rig.gdshader` now selects a part role from `modulate.a` (torso/tail `>=0.95`, legs `0.75..0.95`, ears `<0.75`):
  - ears: no body blotches; warm `accent_color` root/rachis grading to soft `base_color` tips;
  - legs: hip blends with the torso pattern, lower ankle/paw grades toward accent;
  - torso: dorsal coat pattern with a cleaner underbelly and snout tip.
  The painted texture alpha is preserved (`COLOR.a = paint.a`); `modulate.a` is only a role marker.
  `_rig_ear_params` fans the narrow plume (`width_mul` 1.0 -> 1.75, round 2.1) and `RIG_EAR_ANCHOR=(0.72,0.05)` puts
  the base on the crown surface, so the plume is no longer buried inside the skull.
- **Turn.** A second authored 3/4 body pose was generated, trialled and **rejected**: that concept-sheet view is
  painted close-up, so swapping it in at body scale changed the creature's proportions and flashed a different
  creature for ~0.3 s on every direction reversal. `part_bodyhead_turn.png` and its provenance record were deleted.
  The accepted behaviour is a plain mirror of one painted body with a gentle width ease
  (`lerpf(0.90, 1.0, absf(facing))`) and a slower facing rate (`delta*5.0`). `TODO(phase3)` records the need for
  authored 3/4 frames drawn at body scale.

### F2 episodic memory panel (restyle)
- Same panel language as F1 (dark translucent, phosphor border) but laid out top-left, and no longer a transparent
  slab of clipped text over the world.
- One card per engram: cue icon drawn from the observable shape/colour words of the decoded cue (object atlas),
  verb + cue, humanised outcome ("rejected: not edible"), signed delta meters for hunger/energy, and a right column
  with engram number, salience and recall count. Actively retrieved engrams get an accent border.
- Horizontal scrolling is disabled and labels clip, so rows cannot widen the panel. Cards are rebuilt only when the
  content signature changes, which keeps the scroll position and avoids per-frame node churn.

### F1 science overlay fixes
- `ActionProbsText` had `size_flags_vertical = EXPAND_FILL` with no minimum, so the Verb Probabilities table
  collapsed and the probabilities were invisible. It now has `fit_content = true` and a minimum height.
- `Params:` printed a raw float (`836103.0`); it is now formatted as an integer.
- `[dim]` is not a Godot 4 BBCode tag, so `(masked)` was printed literally. Now plain text.

### Harness determinism (fixed again)
- Root cause of the lingering frame diffs: `ForegroundLayer` is re-queued only from `TerrariumView._process`.
  `place_camera_at()` disables that processing, so the foreground kept geometry drawn for the *previous* camera
  scroll, leaving a 1 px offset in the fern band whose magnitude depended on history.
  `place_camera_at()` now also re-queues the foreground layer.
- `_freeze_presentation_clocks()` now pins `presented_sim_pos` to `target_sim_pos` (authoritative position) instead
  of leaving the wall-clock easing in place. Do not set `moch.position` there: it must be recomputed after the
  camera scroll is snapped, or the creature is drawn offset.
- The F2 captures frame from the authoritative sim position via `place_camera_at`, because the follow camera's
  deadzone carries easing history.
- New frames: `creature_turn_0..3` (facing `1.0, 0.45, -0.45, -1.0`) and `memories_open` / `memories_filled`.
  Harness is now 21 frames, byte-identical across runs except `science_overlay` (live latency text).

### Guards added
- `tests/terrarium/test_creature_rig.py`: anchors normalised inside the part image; no second body pose is swapped
  in (mirror only, and the width ease may not collapse the rig); the shader selects a part role without touching
  texture alpha and ears receive no body blotches.
- `tests/terrarium/test_science_panels.py`: no BBCode tags outside the Godot 4 set (detects literals only, so
  GDScript array literals are not false positives); memory rows cannot overflow the panel; cards rebuild only on
  content change; both panels are opt-in.

### Verification
- `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q` -> 339 passed, 5 skipped, 4 xfailed.
- `bash scripts/run_playtest_validation.sh` -> all in-engine pointer playtest validations passed.
- Harness run twice: all frames byte-identical except `science_overlay`.

### Current remaining items
- Provenance shipping was resolved in `372361a`: a narrow ignore exception includes
  all 23 asset records. Licensing remains unrecorded for development placeholders;
  provenance alone does not establish redistribution rights.
- Ear plumes still read slightly pale on very light coats.
- Mochling visual variation remains MVP-1 (genome -> phenotype); not started by design.

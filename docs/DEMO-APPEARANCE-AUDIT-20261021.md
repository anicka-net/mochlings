# Visual Implementation Audit: Mochling Phenotype & Painted Rig (2026-10-21)

This audit determines which fields of `MochlingAppearance` (`mochi/terrarium/appearance.py`) actually affect the cut-out painted rig used in runtime presentation (`terrarium/scripts/mochling_view.gd`, `terrarium/shaders/coat_rig.gdshader`) versus only the fallback procedural drawing (`_on_draw_body`, `_on_draw_face`).

---

## 1. Active Rig vs. Procedural Fallback

At initialization (`_setup_rig()` in `mochling_view.gd:161-178`), `MochlingView` inspects the creature texture parts (`res://art/creature/part_{bodyhead,leg,ear,tail}.png`) and the rig shader (`res://shaders/coat_rig.gdshader`):
- All four cut-out textures and `coat_rig.gdshader` exist in the repository (`tests/terrarium/test_creature_rig.py`).
- When those resources load successfully, `_rig_ready` evaluates to `true`, and the rendering hooks (`_draw()`, `_on_draw_body()`, `_on_draw_face()`) early-exit into `_draw_rig_shadow()`, `_draw_rig_body()`, and `_draw_rig_face()`.
- The locally supplied baseline screenshot (`playtest_0_initial.png`) (creature bounding box $x \in [298, 442]$, $y \in [585, 676]$) depicts this painted rig active in the habitat, tinted by `coat_rig.gdshader`.

---

## 2. Appearance Field Behavior Matrix

| `MochlingAppearance` Field | Default | Affects Painted Rig? | Painted Rig Behavior & Code Evidence | Affects Fallback Procedural? | Fallback Procedural Behavior & Code Evidence |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `body_scale` | `1.0` | **YES** | Directly scales the entire rig transform `_rig_xf()` (`mochling_view.gd:597-598`): `sx = turn_sign * lerpf(0.90, 1.0, absf(facing)) * body_scale * pose_scale.x * ...`, `sy = body_scale * pose_scale.y * ...`. Also scales ground drop shadow (`line 666`). | **YES** | Scales torso ellipse (`body_w`, `body_h`), drop shadow, and tail position (`lines 750, 758, 771-772`). |
| `head_scale` | `1.25` | **NO** | **Ignored.** In the painted rig, head and body are a single monolithic texture (`part_bodyhead.png`, lines `688, 577-580`). `head_scale` is never referenced in `_rig_xf()`, `_rig_body_size()`, `_draw_rig_body()`, or `_draw_rig_face()`. | **YES** | Sets `head_radius = 21.0 * head_scale`, shifts facial features, scales ear distances and eye positions (`lines 773, 801, 813, 816, 845`). |
| `eye_scale` | `1.15` | **YES** | Scales eye radii in `_draw_rig_face()` (`mochling_view.gd:705-706`): `eye_rx = 3.3 * eye_scale`, `eye_ry = 3.7 * eye_scale`. Also affects pupil clamp distance (`line 325`). | **YES** | Scales eye radii in procedural face (`mochling_view.gd:849-850`): `eye_rx = 5.2 * eye_scale * pose_scale.x`. |
| `ear_shape` | `"tuft"` | **YES** | Governs ear cut-out sizing and angle in `_rig_ear_params()` (`mochling_view.gd:624-627`): `"round"` applies `length *= 0.7` and `width_mul = 2.1`; `"floppy"` sets base rotation `rot = -1.35` (vs default `-0.30`). | **YES** | Selects distinct procedural shapes in fallback (`lines 823-841`): circles for `"round"`, ellipses for `"floppy"`, polygons for `"tuft"`. |
| `ear_size` | `0.90` | **YES** | Directly scales ear length and width in `_rig_ear_params()` (`mochling_view.gd:621, 631`): `length := 26.0 * ear_size`, `w := length * ... * width_mul`. | **YES** | Scales radius/height of procedural ear shapes (`mochling_view.gd:824, 827, 832`). |
| `tail_shape` | `"puff"` | **YES** | Sets tail length, thickness, and base angle in `_rig_tail_params()` (`mochling_view.gd:641-648`): `"slim"` (len 40, thick 0.75), `"puff"` (len 24, thick 1.25), `"curled"` (rot -0.65). | **YES** | Chooses ellipse (`"curled"`) vs double circle (`"puff"`) in procedural drawing (`mochling_view.gd:759-763`). |
| `base_color` | `"#FFDFD3"` | **YES** | Passed to `_rig_material` uniform `base_color` (`mochling_view.gd:361`). In `coat_rig.gdshader:61, 68, 73`, tints the neutral-grey painted textures (`part_*.png`) across torso, legs, and ear tips. | **YES** | Fills procedural torso/head ellipses (`line 790-792`) and inner puff tail (`line 763`). |
| `accent_color` | `"#FF9AA2"` | **YES** | Passed to `_rig_material` uniform `accent_color` (`mochling_view.gd:362`). Used in `coat_rig.gdshader:61, 68, 73` for procedural wave spots, paws, and ear plume rachis. | **YES** | Fills procedural feet, ears, and outer tail (`lines 760, 762, 808-809, 824`). |
| `eye_color` | `"#2B2D42"` | **YES** | Directly colours eyes and mouth slit in `_draw_rig_face()` (`mochling_view.gd:714, 716, 725`). | **YES** | Directly colours procedural eye ellipses and mouth (`mochling_view.gd:860, 863, 881, 888`). |
| `pattern_seed` | `42` | **YES** | Passed to `_rig_material` uniform `pattern_seed` (`mochling_view.gd:363`). Drives domain warp and wave frequencies in `coat_rig.gdshader:24-34, 48-52`, rearranging dorsal mottling on the painted rig. | **YES** | Passed to `_turing_material` uniform `pattern_seed` (`line 380`). |

---

## 3. Findings on Coat Color, Pattern, and Scales

1. **Coat Colors and Pattern:**
   - Both `base_color`, `accent_color`, and `pattern_seed` are fully hooked and active on the painted rig via `_rig_material` and `coat_rig.gdshader`.
   - The shader takes neutral-grey cut-out textures (`part_bodyhead.png`, etc.) and modulates them using `procedural_wave_pattern(p + warp * 0.9, pattern_seed)`, blending between `base_color` and `accent_color`.
   - Modulate alpha controls regional part blending: dorsal spots on torso/head and tail ($a \ge 0.95$), hip-to-paw gradient on legs ($0.75 \le a < 0.95$), and feather gradient on ears ($a < 0.75$).

2. **Rig vs. Fallback Discrepancy on `head_scale`:**
   - `head_scale` has **no effect** on the painted rig because `part_bodyhead.png` is an unsegmented single sprite.
   - Any variation in `head_scale` across genomes will be completely silent visually in the painted game client.

3. **Juvenile Scaling:**
   - `body_scale` scales the complete rig coordinate frame (`_rig_xf()`), including body, legs, ears, tail, and facial anchors.
   - Juvenile presentation can be expressed via `body_scale` (e.g. juvenile offspring at `body_scale: 0.65 - 0.75`), or via a dedicated juvenile scale factor applied to `body_scale` in `_rig_xf()`.
   - `eye_scale` is independent: juveniles typically have larger relative eye sizes, which `eye_scale` already affords.

---

## 4. Minimal Code Change for Unexpressed Coat Parameters

- **Are existing coat parameters affecting the painted rig?**
  **YES.** `base_color`, `accent_color`, and `pattern_seed` all actively affect `coat_rig.gdshader` on the painted rig.
- **Smallest optional enhancement (if richer pattern expression is needed):**
  `coat_rig.gdshader` defines `spot_scale` (default `0.17`) and `pattern_intensity` (default `0.65`), but `mochling_view.gd:_update_shader_uniforms()` does not expose or pass them for the rig. If we want pattern frequency or density as an inherited gene without modifying texture art:
  - Add `spot_scale: float = 0.17` to `MochlingAppearance` (`mochi/terrarium/appearance.py`).
  - Pass `_rig_material.set_shader_parameter("spot_scale", spot_scale)` in `mochling_view.gd:361-364`.
  However, this is not strictly necessary for MVP October 28 since `pattern_seed`, `base_color`, and `accent_color` already produce distinct, visible coat phenotypes.

---

## 5. Recommended Minimal Demo Loci for Real Expressed Inheritance

To ensure every inherited gene in the demo exhibits real visual expression on the active painted rig without unexpressed silent parameters:

| Recommended Locus | Type / Alleles | Target Appearance Property | Visual Expression on Painted Rig |
| :--- | :--- | :--- | :--- |
| **Coat Base Tone** | Color / discrete palette or hex | `base_color` | Primary body, leg, and ear coat tint in `coat_rig.gdshader`. |
| **Coat Accent Tone** | Color / discrete palette or hex | `accent_color` | Spot mottle, paw tint, and ear plume rachis. |
| **Coat Pattern Seed** | Integer | `pattern_seed` | Re-seeds domain warp and spots on torso and flanks. |
| **Ear Morphology** | Categorical: `"tuft"`, `"round"`, `"floppy"` | `ear_shape` | Changes cut-out plume aspect ratio and splay angle. |
| **Tail Morphology** | Categorical: `"puff"`, `"slim"`, `"curled"` | `tail_shape` | Changes cut-out tail length, thickness, and rest angle. |
| **Eye Proportion** | Float: $[0.95, 1.30]$ | `eye_scale` | Distinct visible pupil/eye dimension in facial rig. |
| **Adult Body Stature** | Float: $[0.90, 1.10]$ | `body_scale` | Visual scale of the entire rig; simulator footprint must be checked separately. |

*(Note: `head_scale` should be excluded from the demo genome loci until head and body cut-outs are partitioned into separate sprites).*

---

## 6. Verification and limits

Gemini Flash Low through agy produced the source/call-path audit and reported
its own checks. Codex independently inspected the renderer and shader paths
above and ran, from main with offline CPU settings:

```
.venv/bin/python -m pytest tests/terrarium/test_creature_rig.py \
  tests/terrarium/test_day_night_cycle.py \
  tests/terrarium/test_layered_habitat.py \
  tests/terrarium/test_checkpoint_resolution.py -q
```

Result: **61 passed in 4.14 seconds**. These include static rig contracts and
backend tests; they do not measure rendered differences between trait variants.
The baseline screenshot shows one founder. Pixel comparisons of altered traits,
juvenile rendering, matching physical footprint and multi-rig composition still
need actual Godot captures before screenshot acceptance. Godot is installed and
its separate selector/learning-panel validators passed during this workstream.

The source supports using coat palette/pattern and ear/tail morphology without
new creature artwork. Keep the initial genome small; body/eye variation and new
pattern density controls are optional. No renderer or genetics code was changed
by this audit. Age-dependent growth remains unimplemented.

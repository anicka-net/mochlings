# Habitat Layout Guides

This directory contains pixel-accurate walkable geometry guides generated directly from the authoritative habitat topology (`mochi.terrarium.topology.create_default_layered_topology()`).

The purpose of these guides is to provide concept artists, human painters, and image-generation models with the exact walkable surfaces, slope angles, floor depths, and scale references matching the game's follow camera.

---

## 1. Camera & Viewport Specifications

- **Follow-camera model:** Identical to `terrarium/scripts/terrarium_view.gd` follow mode.
- **Scale:** `85 px/meter` (`meter_to_pixels = 85.0`).
- **Full Viewport:** `1280 × 800` pixels.
- **Guide Frame Dimensions:** `1280 × 772` pixels. The guides represent the active habitat world area **below** the top 28 px edge strip (screen y 28..800).
- **Coordinate Mapping:**
  ```
  screen_x = 0.0 + sim_x * 85.0 - scroll_x
  screen_y = 28.0 + sim_y * 85.0 - scroll_y
  guide_image_x = sim_x * 85.0 - scroll_x
  guide_image_y = sim_y * 85.0 - scroll_y
  ```

---

## 2. Visual Legend & Colors

| Visual Element | Color (RGB) | Description |
|---|---|---|
| **Background** | `(128, 128, 128)` | Neutral mid-grey backdrop. |
| **Flat Walk Line** | `(255, 0, 0)` | Pure red, 3 px thick line indicating flat horizontal walking floors. |
| **Ramp Walk Line** | `(255, 140, 0)` | Orange, 3 px thick line indicating sloped connectors/ramps. |
| **Minimum Solid Mass** | `(200, 200, 200)` | Light grey, 40 px tall band starting 2 px below each walk line. Marks where solid floor/soil/rock mass must exist (no paper-thin floating platforms). |
| **Creature Scale Reference** | `(0, 200, 255)` | Cyan vertical bar, 3 px wide at `x = 24`, rising 95 px upward from the lowest visible surface walk line with a 10 px tick at the top. |

---

## 3. Scale Anchors

- **Creature Height:** ~95 px tall (~1.12 m). Side-profile artificial organism standing in the walk band.
- **Objects (Pods, Sprigs, Blocks, Shells):** ~30–40 px (~0.35–0.5× creature height). The creature visibly bends down to inspect or eat them.
- **Walk Band:** Floors must show depth and mass beneath the walk line rather than floating beams or hairline wires.

---

## 4. Regeneration & Invariants

These guides are strictly derived from code:
- **Authoritative Topology:** `mochi/terrarium/topology.py`
- **Camera Constants:** `terrarium/scripts/terrarium_view.gd`
- **Camera Frame Stops:** `artifacts/visual/manifest.json`

If the habitat topology, zone coordinates, or camera constants are updated, **all guides must be regenerated** by running:
```bash
.venv/bin/python scripts/make_layout_guides.py
```

Each guide image (`guide_<frame>.png`) is accompanied by a machine-readable sidecar JSON (`guide_<frame>.json`) documenting the screen-space endpoints of all visible surfaces and the creature reference bar coordinates.

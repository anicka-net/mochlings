# Garden Plant Visual State Guide (2026-10-31)

This guide defines the visual state table, allowed state transitions, sprite geometry, and the strict epistemic pixel invariant for persistent garden plants (`berry_bush`).

---

## 1. Authoritative Inputs

Garden rendering reads **only** the authoritative fields emitted by the backend:

* `WorldState.garden`:
  * `observation_mode`: `"g1_visible"` | `"g2_hidden"`
  * `organism_can_perceive_ripeness`: `true` | `false`
  * `plants`: list of `{entity_id, species, portions, capacity, ripe, regrow_remaining, regrowth_seconds}`
* `EntityView` (in `WorldState.entities[]`):
  * `id`, `position`, `shape`, `color`, `size`, `is_movable`, `is_held`, `distance_to_creature`
  * `plant` (optional): `{species, portions, capacity, ripe, regrow_remaining, regrowth_seconds}`

Legacy frames carry neither `WorldState.garden` nor `EntityView.plant` and must render identically to the pre-garden world. If `regrowth_seconds` is absent (e.g. a frame from an older server), the client treats the total regrowth interval as unknown and shows no progress (`depleted`) rather than inventing a local constant.

---

## 2. State Table

| State | Condition (from authoritative fields) | `g1_visible` (`organism_can_perceive_ripeness == true`) | `g2_hidden` (`organism_can_perceive_ripeness == false`) |
|---|---|---|---|
| `ripe` | `portions >= 1` (steady state) | `bush_ripe.png` (`shape == "circle"`): lush rounded bush with visible fruit | **Identical to `depleted`** (`bush_ripe.png`, `Color.WHITE`, zero offset/scale change) |
| `depleting` | Transition observed when `portions` decreases (either `portions >= 1` after a multi-portion harvest or `portions == 0` immediately following a harvest from `portions >= 1`) | Brief fruit-pick settle cue on the bush (bounded purely to the observed server frame transition) | **Identical to `ripe` / `depleted`** (no animation, no sprite or modulate change) |
| `depleted` | `portions == 0` and (`regrowth_seconds` missing or `regrow_remaining <= 0.0` or `regrow_remaining >= regrowth_seconds`) | `bush_depleted.png` (`shape == "square"`): bare branches and pruned shrub, no fruit | **Identical to `ripe`** (`bush_ripe.png`, `Color.WHITE`, same draw calls) |
| `regrowing` | `portions == 0` and `regrowth_seconds > 0.0` and `0.0 < regrow_remaining < regrowth_seconds` | `bush_regrowing.png` (`shape == "square"`): subtle pale-green leaf/calyx buds on branches, no fruit | **Identical to `ripe`** (`bush_ripe.png`, `Color.WHITE`, same draw calls) |
| `ready` | Transition observed from `depleted` / `regrowing` (`portions == 0`) to `ripe` (`portions >= 1`) on a subsequent server frame | `bush_ripe.png` with a brief soft highlight/pop on the frame of refill | **Identical to `ripe`** (`bush_ripe.png`, `Color.WHITE`, same draw calls) |

---

## 3. Allowed Transitions

All transitions are driven exclusively by consecutive authoritative server frames (`WorldState`), never by client-side timers or predicted harvest outcomes:

1. **`ripe → depleting → depleted`** (single-portion species, `capacity == 1`):
   * Frame $t$: `portions >= 1` (`ripe`).
   * Frame $t+1$ (after server validates EAT / hand-feed): `portions == 0`, `regrow_remaining == regrowth_seconds`. In `g1_visible`, the plant enters `depleting` on the transition frame and settles into `depleted`.
2. **`ripe → depleting → ripe`** (multi-portion species, `capacity > 1`):
   * Frame $t$: `portions == k` ($k \ge 2$).
   * Frame $t+1$: `portions == k - 1 >= 1`. In `g1_visible`, the plant shows the brief `depleting` pick cue while remaining fruit-bearing (`ripe`).
3. **`depleted → regrowing`**:
   * Frame $t$: `portions == 0`, `regrow_remaining == regrowth_seconds`.
   * Frame $t+1$: `portions == 0`, `0.0 < regrow_remaining < regrowth_seconds`.
4. **`regrowing → ready → ripe`**:
   * Frame $t$: `portions == 0`, `0.0 < regrow_remaining < regrowth_seconds`.
   * Frame $t+1$: `portions >= 1`, `regrow_remaining == 0.0`. In `g1_visible`, the plant enters `ready` on the refill transition frame and settles into `ripe`.
5. **Reset / Initial Load (`* → ripe` or `* → depleted` / `regrowing`)**:
   * Initial snapshot or `timeline_epoch` change snaps directly to the authoritative state (`ripe`, `depleted`, or `regrowing`) with no transition cue.

---

## 4. Exact Pixel Rule for `g2_hidden`

> **Epistemic Invariant:** When `organism_can_perceive_ripeness` is `false` (`observation_mode == "g2_hidden"`), the rendered plant in `TerrariumView` must be **pixel-identical** across `ripe`, `depleting`, `depleted`, `regrowing`, and `ready`.

Specifically, when `organism_can_perceive_ripeness == false`:
1. **Same Sprite:** Always binds `garden/bush_ripe.png` (or the identical `circle` + `COLOR_ENT_GREEN` fallback if the texture is absent). Never binds `bush_depleted.png` or `bush_regrowing.png`.
2. **Same Geometry & Pivot:** Identical `spr_rect` (256×256 canvas, bottom-center pivot aligned to `screen_pos + Vector2(0, 2)`), identical contact shadow ellipse, zero scale/position offset.
3. **Same Modulate:** Always `Color.WHITE` (`Color(1, 1, 1, 1)`).
4. **Same Draw Calls:** Zero extra draw calls—no badge, no dimming, no counter, no colour shift, no animation, no shadow change, and no particle effect. Decreasing `regrow_remaining` across frames changes **zero pixels** in `g2_hidden`.
5. **Side Panel (`garden_panel.gd`):** In `g2_hidden`, shows `species` and `"state unknown to the creature"` **only**—no portion count, no capacity (`N/M`), no regrowing progress, and never `"ripe"`, `"empty"`, `"depleted"`, or `"regrowing"`.

---

## 5. Sprite Specifications & Fallback

* **Files:** `terrarium/art/garden/bush_ripe.png`, `terrarium/art/garden/bush_depleted.png`, `terrarium/art/garden/bush_regrowing.png`
* **Canvas & Format:** `256×256` RGBA PNG, transparent background.
* **Perspective & Pivot:** Bottom-center pivot `(128, 256)` matching `obj_circle.png` (`1024×159`, 4 columns of `256` px, bottom-aligned) and `obj_square.png` (`1024×201`, 4 columns of `256` px, bottom-aligned), lit from the upper-left in the warm muted terrarium palette.
* **Fallback Path:** If a garden texture is missing (`_art("garden/...") == null`), `terrarium_view.gd` falls back cleanly to the existing palette polygon renderer (`COLOR_ENT_GREEN` `#2A9D8F`, using the entity's authoritative `shape` and `color`) without error.

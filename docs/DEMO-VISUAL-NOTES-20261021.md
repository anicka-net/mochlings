# Visual Inspection & UI Layout Notes (2026-10-21)

Inspection of reference capture: baseline playtest `playtest_0_initial.png` (1280×800); supplied to the agent locally as `artifacts/reference/current.png`.
Context: Approved October 28 talk demo architecture (`docs/DEMO-IMPLEMENTATION-20261028.md` and `docs/DEMO-ACTOR-CONTRACT.md`).

---

## 1. Inspection of Existing Viewport & Screen Layout (`current.png`)

Inspection of the baseline 1280x800 reference capture reveals the existing layout structure, spatial affordances, and collision boundaries:

1. **Top Instrument Strip (`TopBar`, height 28px, y: 0–28px):**
   - Matte dark bar (`Color(0.055, 0.070, 0.075, 0.97)`) containing simulation controls (`Resume/Pause`, `Step`, `1x`, `2x`, `4x`, `Save`, `Load`, `Reset`), tool separators, and mode toggles (`Science (F1)`, `Memories (F2)`, `Learning (F3)`, `Help`).
   - Clean aesthetic with 12px neutral typography (`#C3CDC7`) and muted gold accents on active states (`#E9C46A`).

2. **Caretaker Tray (Right edge, width ~56px, x: ~1224–1280px):**
   - Vertical slot container docked at the upper-right containing collectible/placeable props: berries, herbs, wooden blocks, and starfish toys.
   - Any inspector panel (such as `DebugOverlay` or family inspector) positioned on the right must dock adjacent to or replace this strip when opened to prevent occluding interactable trays.

3. **Habitat Geometry & Floor Clearance:**
   - Multi-tier terrarium layout: upper wooden bridge beam with moss, pots, and star toy; lower stone/earth tier with bedding nest at bottom-left (`x: ~150–400px, y: ~610px`).
   - Single Mochling founder currently rests on the lower substrate near the nest.
   - Ground baseline leaves ample vertical air space in the center-left and center-top for non-intrusive UI overlays.

4. **Lower Edge Chrome:**
   - Bottom-left contains the `Talk (T)` button (`offset_left: 8px, offset_top: -38px`).
   - Bottom-center / right has pointer telemetry (`InputTelemetryLabel`, `y: -28px to -8px`).

---

## 2. Layout Constraints for Multi-Actor UI Integration

When integrating multi-actor support (two founder parents and one offspring) as scoped for the October 28 demo:

1. **Horizontal Space in Top Bar:**
   - The current `TopBar` has vacant horizontal space between the mode buttons (`Help`) and right edge.
   - Placing the `CreatureSelector` directly in `TopBar` adjacent to the mode buttons or docked slightly below (`y: 32px`, top-left or top-center) provides immediate actor switching without competing with world interactions.
   - A dedicated actor strip directly under `TopBar` (or cleanly integrated inside `TopBar/HBox`) preserves full vertical clearance for the world camera.

2. **Occlusion Avoidance:**
   - The caretaker tray occupies `x: 1224–1280px`. F1/F2/F3 debug overlays currently dock at `anchor_left = 1.0, offset_left = -380px`, ending at `offset_right = -16px`, which overlaps the tray if open.
   - For the demo presentation screenshot, the inspector panel should be anchored cleanly on the right (`width: 340–360px`) while ensuring the main habitat area (parents + child + food/toy interactions) remains uncluttered in the center.

3. **Touch / Click Target Disambiguation:**
   - In-world direct clicks on a creature must route to local actor selection rather than caretaker petting if a selection mode is active or when clicking distinct actor colliders.
   - Dedicated selector buttons provide a fail-safe, keyboard/accessible mechanism to select creatures without mis-clicking adjacent or overlapping sprites in the nest.

---

## 3. Composition Proposal: Family Strip + Selected-Actor Inspector

To meet the talk deliverable without claiming backend or assets are finished:

1. **Actor Selector Strip (`CreatureSelector`):**
   - Docked horizontally: compact `HBoxContainer` displaying plain text actor tabs/buttons (`Mochi Alpha (mochi-1)`, `Mochi Beta (mochi-2)`, child `Mochi Junior (mochi-3)`).
   - Styled consistently with the existing UI instrument strip (`#141A18` background, `#2E3A33` border, `#E9C46A` gold highlight when selected).
   - Changing selection via the selector changes **only local Godot client selection state** and emits `creature_selected(mochling_id)`. It never mutates world physics, simulation ticks, or neural models.

2. **Selected-Creature Inspector Panel:**
   - Reuses and extends the existing inspector framework (`DebugOverlay` / `LearningPlanePanel` styling).
   - Shows data bound strictly to the selected actor ID:
     - Identity & Lineage (Parents: Founder A × Founder B, or Founder).
     - Live physiological drives (Energy, Hunger, Fatigue) driven by deterministic body state.
     - Observable cues and current neural action probabilities (retaining honest verb rows).
     - Retrieved episodic memory (if any retrieved for the selected decision).
   - Completely decoupled from other actors: selecting Actor A must never display Actor B's internal engrams or physiological deltas.

3. **Status & Limitations Notice:**
   - The UI components are built with clean schema separation and robust fallbacks.
   - Backend multi-actor stepping, genetic crossover, and multi-rig Godot presentation remain to be wired in subsequent slices as planned in `DEMO-IMPLEMENTATION-20261028.md`.

Codex integration review corrected explicit unknown-ID fallback after an existing
selection, enabled visible keyboard focus, retained the pressed state when the
selected toggle is clicked again, and deduplicated actor identities. A reviewer
regression failed before the correction and passed afterwards. The component
remains unwired until real multi-actor transport is available.

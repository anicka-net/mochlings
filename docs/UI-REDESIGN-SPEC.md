# Mochlings UI Redesign Specification & Feature Migration Checklist

## 1. Visual Language (Day + Night Lantern)
- **Day (Naturalist's Vellum):**
  - Surface primary: `#F4ECDB` (96% opacity) · Surface recessed: `#EAE0CA` · Card: `#F8F2E4` (92%)
  - Border / botanical ink: `#8C7A5B` (65%) · Accent warm amber: `#C69244` · Accent moss: `#5E7A56`
  - Text primary: `#2E271E` · Text secondary: `#615544` · Text muted: `#857763`
- **Night (Lantern-Lit Botanical Slate):**
  - Surface primary: `#1A2423` (96% opacity) · Surface recessed: `#141D1D` · Card: `#1D2928` (92%)
  - Border / tarnished brass: `#B88E4F` (62%) · Accent warm lantern amber: `#E0A956` · Accent nocturnal sage: `#6A9175`
  - Text primary: `#F0E6D2` · Text secondary: `#B9B09E` · Text muted: `#858276`
- **Day/Night transition:** Driven smoothly from `terrarium_view.day_illumination` via a single normalized `night_factor` (`0.0` = full day, `1.0` = full night), interpolating all theme tokens without disturbing layout, focus, or active inputs.
- **Native UI first:** All text, buttons, tabs, bars, sliders, lists, and tables remain native Godot `Control` nodes styled via centralized `BotanicalTheme` (`terrarium/scripts/botanical_theme.gd`) with clean 9-slice/rounded borders and delicate SVG botanical corner ornaments.

## 2. Consolidated Information Architecture
- **Top-Left (Persistent):** Scalable Mochling Portrait Strip — circular medallions with coat-tinted portrait, name, vitality ring, and active-selection ring. Scales cleanly beyond 2 creatures via compact horizontal scrolling / wrap strip with population count badge when `> 4`.
- **Top-Center (Persistent):** Airy Biome Pill (`Nest · Meadow · Forest · Beach`) when in multi-biome world, replacing the overlapping text banner.
- **Top-Right (Persistent):** 3 quiet icon buttons:
  1. **Time / Pause** (Sun/Moon + Pause/Play + compact `1x/2x/4x` speed popover)
  2. **Field Journal** (opens/closes the right-hand Naturalist's Journal)
  3. **Menu** (Save/Load slots, Settings, Sound mute, Weather/Photo, Build Contraptions, Reset, Help)
- **Bottom-Center (Persistent):** Compact floating Caretaker Tool/Item Tray (watercolor item icons dragged into the world, plus Talk button and pure **Observe** eye toggle). Observe mode hides all HUD with a subtle hover/Esc restore cue.
- **Lower-Left (Contextual on creature selection):** Compact floating **Selected Creature Card** (portrait, name + rename, stage/generation, 3 visual bars for Energy / Hunger / Curiosity, `Hand-feed`, `Follow Camera`, `Talk`, `Journal`).
- **In-World Conversation:** Speech bubbles anchored above the speaking Mochling (clamped inside viewport, avoiding overlaps). Player text input stays in a **stable screen-space pill** above the bottom tray, explicitly showing who is being addressed (`Talking to Burrow`) plus a toggleable compact history popover.

## 3. Naturalist's Field Journal (Right-Hand Slide-Over, 4 Tabs)
1. **Creature:** Live coat-tinted portrait (using expressed genetic coat & pattern), name + rename, life stage/age/generation, coat hex & expressed traits (metabolism, recovery, pattern), physiology summary, `Guide to Nest`, `Pair Mochlings`, `Archive`, and empirical quirks/observations clearly labelled as recorded observations.
2. **Memories:** Explicitly separated into:
   - *Internal Episodic Memory* (live neural engram bank currently held by the creature)
   - *Persistent Scrapbook* (recorded historical events composed from actual event metadata & game sprites — clearly noted as historical archive, not guaranteed to remain in neural memory).
3. **Family:** Compact multigenerational lineage view (wraps existing `family_tree_panel` + `family_ui` pairing/cap controls + `collection_control` archive/return).
4. **Field Lab (Serious Research Instrumentation):**
   - **Passive Observation (clearly separated from manipulation):**
     - Decision & Action Inspector (real `explanation_card` + raw `debug_overlay` telemetry: proposed action/target, executed action/target, rejection/override reason, raw scores/masks where provided by backend, retrieved engrams, active model/adapter versions).
     - Learning Timeline (`learning_plane_panel`) & Lab Notebook (`lab_notebook_panel`, trace recording & export).
     - Simulation `Pause`, `Step`, `1x/2x/4x` controls.
   - **Experimental Manipulations (explicitly badged & separated):**
     - Wraps `control_lab_panel` (direct body-state overrides, steering, baseline restore) under a clearly labelled *Experimental Manipulation* section so it is never confused with caretaker care.
   - **Epistemic honesty:** Never displays raw logits as calibrated probabilities and never invents neural activation heatmaps or attribution scores not backed by real simulation data.

## 4. Feature Migration Checklist

| Existing Feature / Script | Destination in Redesigned UI | Legacy Compatibility |
|---|---|---|
| `creature_selector.gd` | Top-left scalable portrait medallion strip | Underlying signal/selection state preserved |
| `terrarium_view.gd` biome bar | Top-center airy biome pill | `get_biome_strip_rect()` / click-to-pan preserved |
| `terrarium_view.gd` right item shelf | Bottom-center floating botanical tray (drag-to-spawn) | Drag-and-drop & `get_shelf_slot_rect()` preserved |
| `ui_controller.gd` TopBar Pause/Speed | Top-right Time/Pause button + Field Lab controls | `Space`, `BtnPlayPause`/`BtnSpeed*` signals preserved |
| `ui_controller.gd` Save/Load/Reset/Mute/Help | Top-right Menu popover (`save_slots_panel.gd`, `HelpPanel`) | `Ctrl+S`, `Ctrl+L`, `Ctrl+R`, `M` shortcuts preserved |
| `device_toolbar.gd` (`Build (B)`) | Menu → Contraptions + `B` shortcut | `B` hotkey and build mode preserved |
| `care_card.gd` + `hand_feed_control.gd` | Lower-left compact Creature Card + Journal `Creature` tab | Existing `care_card` API/tests preserved |
| `ui_controller.gd` `ConversationBar` | Stable screen-space Talk pill + in-world speech bubble | `T` hotkey, `handle_say` & ack sequence preserved |
| `memory_viewer.gd` | Journal `Memories` tab (Episodic vs. Scrapbook) | `F2` hotkey & `memory_viewer` API preserved |
| `family_ui.gd`, `family_tree_panel.gd`, `collection_control.gd`, `birth_reveal_card.gd` | Journal `Creature` + `Family` tabs; Birth Reveal overlay restyled | Pairing, nest guidance, archive, cap preserved |
| `explanation_card.gd`, `debug_overlay.gd`, `learning_plane_panel.gd`, `lab_notebook_panel.gd`, `control_lab_panel.gd` | Journal `Field Lab` tab (Passive Observation vs. Experimental Manipulation) | `F1`, `F3`, `F4`, `N`, `C` shortcuts & all panel APIs preserved |
| Observe / TV mode (`H` / eye icon) | Bottom-center Observe eye button + auto-restore cue (`Esc` / `H`) | Existing observation mode preserved |

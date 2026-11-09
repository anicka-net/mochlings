# Living Lab — Visual Concept, Token Set & Screen Specification (2026-11-02)

- **Owner of Visual Concept & Godot Prototype:** Gemini
- **Contract References:**
  - `docs/GEMINI-LIVING-LAB-BRIEF-20261102.md`
  - `docs/LIVING-LAB-L0-20261102.md` (§3, §6, §7)
  - `artifacts/living-lab-20261102/explanation_events.json`
  - `artifacts/living-lab-20261102/harness/assemble_fixture_events.py` (`KEYS`)

---

## 1. Visual Metaphor: The Scientist's Field Notebook in a Living Garden

The Living Lab explanation layer lets a player or researcher ask *"what happened?"* about a creature, a decision, a care action, or a memory without turning the habitat into a telemetry dashboard or pretending the creature is a person with feelings.

The visual language treats the terrarium as a **living garden** and every explanation as a **pressed-paper field notebook card** pinned beside the event:
- **Warm archival paper (`#F2EAD9`)** and **graphite/sepia ink (`#1E1B16`)** framed by the terrarium's existing **warm wood border (`#5C4033`)** and **dark slate-moss backdrop (`#232924` / `#353F36`)**.
- **Strict progressive disclosure across three modes:**
  1. **Mode 1 — Ambient Mark:** One small, quiet, **uniform** notebook mark on the creature (one glyph for every notable event kind; no mark at all on quiet ticks). Never an entity-type-specific ring or plant glyph on world objects.
  2. **Mode 2 — Pinned Contextual Card (`ExplanationCard`):** A compact `220–320 px` (`296 px` default) field-notebook card anchored near the creature, never overlapping the creature's bounding box or the caretaker controls.
  3. **Mode 3 — Lab Expansion:** An on-demand technical drawer inside the same card exposing full raw/post-mask probability vectors, verb masks, provenance (`checkpoint_id`, `care_profile`, `environment_profile`), and JSON `source_refs` paths.

---

## 2. Hard Boundaries: Do & Don't List

| DO (Required) | DON'T (Forbidden) |
|---|---|
| Render **only** from the assembled `ExplanationEvent` dicts in `explanation_events.json` (`title_key`, `caption_key`, `parameters`, `evidence_classes`, `source_refs`, `absence`). | **Never** build or join a card from `fixtures.json` (raw telemetry) or `WorldState` fields outside the assembled event. |
| Render **both** title and caption strictly from `doc["keys"][title_key]` / `doc["keys"][caption_key]` + `parameters` loaded at runtime from `explanation_events.json` (single source of truth). | **Never** keep a mirrored `KEYS` dict in GDScript, author free-text titles, paraphrase claim text, or bake literal numbers into templates. |
| Render actor display names strictly from the recorded `actor_name` / `parameters.actor_label` (seed 42: `mochi-1` = `"Rezishae"`, `mochi-2` = `"Maeni"`), falling back to `actor_id`. | **Never** print an invented actor or entity name that the record does not contain. |
| Use **one uniform ambient glyph** (`notebook_pin`) on the creature for all notable events (and no mark on quiet ticks), clamped inside the viewport with full right-cap padding so text is never truncated. | **Never** draw entity-type-specific ambient marks (no ring on a berry, no plant glyph, no rock badge) that would leak world truth on the playfield before inspection. |
| Show an **Evidence chip** for the **weakest** class present in `evidence_classes` (`Observed`, `Computed`, `Partial`, `Unknown`), **plus** a second **`Partial / not recorded`** chip (`half-eye` glyph) whenever `absence` is non-empty. | **Never** use colour alone to distinguish evidence classes, and never let a card with non-empty `absence` look fully observed. |
| Give raw and post-mask probabilities **equal typographic weight** (identical font size, weight, and ink). When `abs(post_mask - raw) > 0.15` for the selected verb, show the masked-out top raw verb on the **same line**. | **Never** render a "hero" number, a growth bar, or an up-arrow (`↑`), which visually misrepresent action masking as learning. |
| Style the engram row in **neutral archival ink** identically for eaten meals (`A_self_eat`) and rejected attempts (`F_rejected`). | **Never** style a rejection engram as an error banner or a meal engram as a celebratory badge. |
| Render each `absence` entry on its own line as `"Not recorded: <what> — <why>"`. | **Never** display `last_mochi_utterance` or `last_caretaker_utterance` inside an action card (an utterance beside an action reads as a stated reason). |
| Depict boring and negative states (`E_honest_negative`, `F_rejected`) as calm, deliberate field-notebook entries. | **Never** depict emotion, intention, or social meaning (no hearts, no thought bubbles, no `wanted`, `chose`, `decided`, `knew`, `felt`, `learned`, `understood`, `preferred`, `tried to`). |

---

## 3. The Three Modes

### Mode 1: Ambient Mark (Default, Rate-Limited, Uniform)
- **Visual form:** A single uniform `18×18 px` parchment pin badge (`#F2EAD9` fill, `#5C4033` border, uniform `notebook_pin` nib icon) positioned `14 px` above the creature's head anchor.
- **Strict uniformity:** Every notable event (`action_executed`, `care_hand_feed`, `body_gate_fired`, `action_rejected`) uses the **exact same glyph** on the creature. Quiet events (`severity == "quiet"`, e.g. `E_honest_negative`) show **no** ambient mark unless the player explicitly taps the creature to inspect. World entities (`red_berry`, `yellow_rock`, `berry_bush_1`) carry **zero** ambient rings or badges.
- **Hover / Tap:** Hovering shows the rendered `title_key` one-liner (`"EAT executed (mask-selected)"`, `"Caretaker fed Rezishae"`, `"Body gate: WAIT"`, `"EAT rejected"`), sized to the measured string width + `44 px` icon/cap padding and clamped inside the viewport so it is never truncated. Tapping opens Mode 2 (`ExplanationCard`).

### Mode 2: Explain — Pinned Contextual Card (`ExplanationCard`)
- **Geometry & Placement:** Width `220–320 px` (`296 px` standard), placed via `place_card_avoiding(anchor_screen, creature_rect, viewport_rect, avoid_rects)` so its `Rect2` **never intersects** the creature's bounding rect or caretaker UI controls at both `1280×720` and `1280×1280`.
- **Strict Vertical Stack (in contract order):**
  1. **Title row:** Rendered strictly from `title_key` + `parameters`, plus compact metadata (`actor_id · epoch · tick · sim_time`) and a keyboard-focusable `[×]` dismiss button.
  2. **Licensed caption:** Rendered strictly from `caption_key` + `parameters` (`2–4` wrapped lines).
  3. **Evidence chip row:**
     - **Chip 1 (Weakest class in `evidence_classes`):** Resolves `evidence_classes` by epistemic strength (`observed > computed > partial > counterfactual_model_input > experimentally_supported > hypothesis_unknown`) and displays the weakest class with its distinct vector glyph + text label.
     - **Chip 2 (`Partial / not recorded`):** Automatically rendered alongside Chip 1 whenever `absence` is non-empty, using the `half-eye` glyph and dashed border.
  4. **Compact numerals block (`2–5` rows, monospace, contrast `≥ 7:1`):**
     - Equal typographic weight (`11 px` monospace `#12100D` on `#E6DEC8`, contrast `13.4:1`).
     - No hero number, no growth bar, no up-arrow.
     - **Same-line mask rule:** Whenever `abs(post_eat - raw_eat) > 0.15`, the masked-out top raw verb is printed on the **same line** (`raw APPROACH 0.8987 → masked 0.0000 · raw EAT 0.0957 → post-mask 0.9450`).
     - Neutral archival engram row (`engram eng_00000000 · cue "red circle"` or `engram eng_00000000 · status rejected_not_edible`).
  5. **Expandable `"Show sources (N)"` link:** Toggles the `source_refs` drawer showing exact source types, ticks, entities, and `field_path` values.
  6. **Absence lines:** Each entry in `absence` rendered on its own line: `"Not recorded: <what> — <why>"`.

### Mode 3: Lab Expansion (Expert Drawer)
- **Visual form:** Toggled via `"Lab view"` on the card footer; expands a ruled technical drawer (`#E4DCC6` background) clamped inside the viewport with every line wrapped to fit within the inner panel width.
- **Contents:** Full raw and post-mask probability breakdown, `proposed_action`, `executed_action`, `action_status`, `execution_source`, `body_gate`, `observed_changes`, `provenance` (`checkpoint_id`, `care_profile`, `environment_profile`), and `source_refs` paths.
- **Utterance exclusion:** `last_mochi_utterance` and `last_caretaker_utterance` are never rendered in action cards.

---

## 4. Shared Design Tokens & Accessibility

### 4.1 Colour & Surface Tokens

| Token Name | Hex | Role | Contrast vs Surface | Border / Shape |
|---|---|---|---|---|
| `COLOR_PAPER` | `#F2EAD9` | Pinned card primary surface | Base | `2 px` solid `#5C4033`, `6 px` radius |
| `COLOR_NUMERALS_BG` | `#E6DEC8` | Recessed numerals well | Base for numerals | `1 px` solid `#B8AA92`, `4 px` radius |
| `COLOR_ABSENCE_BG` | `#EAE2CE` | Absence & sources well | Base for meta | `3 px` left accent `#7A5C3E` |
| `COLOR_LAB_BG` | `#E4DCC6` | Mode 3 Lab expansion drawer | Base for lab table | `1 px` solid `#5C4033` |
| `COLOR_INK_PRIMARY` | `#1E1B16` | Title & caption ink | **`13.9:1`** on `#F2EAD9` (`≥ 4.5:1`) | — |
| `COLOR_INK_NUMERALS` | `#12100D` | Monospace numerals ink | **`13.4:1`** on `#E6DEC8` (`≥ 7.0:1`) | Equal weight across all digits |
| `COLOR_INK_META` | `#4A4339` | Metadata, sources, absence ink | **`7.6:1`** on `#F2EAD9` (`≥ 4.5:1`) | — |
| `COLOR_CHIP_OBSERVED` | `#DCECE7` | `Observed` chip fill | **`10.8:1`** w/ `#153B35` ink | Solid border `#2A9D8F` |
| `COLOR_CHIP_COMPUTED` | `#DFEAEF` | `Computed` chip fill | **`10.5:1`** w/ `#183647` ink | Double left rule `#457B9D` |
| `COLOR_CHIP_PARTIAL` | `#EFE6D5` | `Partial / not recorded` chip fill | **`9.9:1`** w/ `#4A3520` ink | Dashed border `#8C6239` |
| `COLOR_CHIP_UNKNOWN` | `#EAE4D7` | `Unknown` chip fill | **`9.8:1`** w/ `#383229` ink | Chamfered lozenge `#6E6252` |
| `COLOR_FOCUS_RING` | `#2A9D8F` | Keyboard focus ring | `2 px` high-contrast outline | Visible on all interactive buttons |

### 4.2 Evidence Class Glyphs (CVD-Safe, Never Colour-Only)

| Evidence Class / State | Chip Text Label | Glyph ID | Vector Icon & Prefix | Border Encoding |
|---|---|---|---|---|
| `observed` | `Observed` | `eye` | `(◉)` Full eye contour + pupil | Solid `1 px` border |
| `computed` | `Computed` | `calculator` | `[#]` Abacus/calculator frame + 4 grid dots | Solid border + `3 px` left rule |
| `partial` (or non-empty `absence`) | `Partial / not recorded` | `half_eye` | `(◐)` Half-shaded eye split by diagonal occlusion | Dashed/notched amber-earth border |
| `hypothesis_unknown` | `Unknown` | `question` | `<?>` Question mark inside diamond lozenge | Chamfered `2 px` corner border |
| `experimentally_supported` *(reserved)* | `Experimental` | `flask` | `[△]` Laboratory Erlenmeyer flask | Solid border |
| `counterfactual_model_input` *(reserved)* | `Counterfactual` | `rewind` | `[↺]` Counter-clockwise rewind arrows | Solid border |

---

## 5. Screen-by-Screen Specification (`explanation_events.json`)

### Screen 1 — `A_self_eat` (`mochi-1/1/3/action_executed`)
- **Title (`title.action.masked_selected`):** `EAT executed (mask-selected)`
- **Caption (`caption.action.masked_selected`):**
  > "The brain's raw preference put APPROACH first (0.8987) and EAT low (0.0957). After the action mask, EAT was 0.945 and APPROACH was 0.0. The world executed EAT on the red circle at distance 0.28 (EAT is allowed within 1.0 units, so the target was in reach). Energy +0.443, hunger -0.668, reward 1.9. Engram eng_00000000 was written."
- **Evidence chips:** `[ [#] Computed ]` (weakest of `["observed", "computed"]`) + `[ (◐) Partial / not recorded ]` (`absence` non-empty)
- **Numerals (equal weight; masked-out top raw verb on same line since `|0.9450 - 0.0957| = 0.8493 > 0.15`):**
  - `raw APPROACH 0.8987 → masked 0.0000 · raw EAT 0.0957 → post-mask 0.9450`
  - `executed: eat on red_berry · distance 0.28 · status success (controller)`
  - `energy +0.443 · hunger -0.668 · reward 1.9`
  - `engram eng_00000000 · cue "red circle"`
- **Absence line:**
  - `Not recorded: why APPROACH was masked — the decision row records the post-mask probabilities but not the per-verb mask reason; the reason must come from the validator rule, not from the row`

### Screen 2 — `B_hand_feed` (`mochi-1/1/30/care_hand_feed`)
- **Title (`title.care.hand_feed`):** `Caretaker fed Rezishae`
- **Caption (`caption.care.hand_feed`):**
  > "The caretaker fed Rezishae with red_berry. Energy 0.0 to 0.45; hunger 0.975 to 0.3; nutrition 0.45. The decision history did not change (30 rows before and after), so no neural decision ran, and no memory was written."
- **Evidence chips:** `[ [#] Computed ]` + `[ (◐) Partial / not recorded ]`
- **Numerals:**
  - `energy 0.000 → 0.450 · hunger 0.975 → 0.300 · nutrition 0.45`
  - `entity: red_berry · source: caretaker · status: success`
  - `decision rows: 30 before and after (unchanged)`
- **Absence line:**
  - `Not recorded: whether a neural decision was skipped — the care event does not yet record neural_action=none; the caption uses the unchanged decision-row count as the receipt`

### Screen 3 — `C_exhaustion` (`mochi-2/1/126/body_gate_fired`)
- **Title (`title.body.gate`):** `Body gate: WAIT`
- **Caption (`caption.body.gate`):**
  > "The brain proposed APPROACH on red_berry_2. The body gate exhaustion was active, so the world executed WAIT instead (source physiology). Energy after the step 0.001. No memory was written."
- **Evidence chips:** `[ [#] Computed ]` + `[ (◐) Partial / not recorded ]`
- **Numerals:**
  - `proposed: APPROACH on red_berry_2 · executed: WAIT`
  - `body_gate: exhaustion · status: physiological_exhaustion (source: physiology)`
  - `energy after step: 0.001 · memory_written: none`
- **Absence line:**
  - `Not recorded: the creature's reason for proposing APPROACH — the record contains a proposal, not a motive`

### Screen 4 — `E_honest_negative` (`mochi-1/1/48/action_quiet`)
- **Title (`title.action.quiet`):** `Nothing notable`
- **Caption (`caption.action.quiet`):**
  > "The brain proposed WAIT and the world executed WAIT. WAIT was also the highest post-mask verb (0.5488); no mask changed the winner and no exploration was drawn. No target was selected, no memory was written and no body gate fired."
- **Evidence chips:** `[ (◉) Observed ]` (weakest of `["observed"]`) + `[ (◐) Partial / not recorded ]` (`absence` non-empty)
- **Numerals:**
  - `proposed: wait · executed: wait · post-mask WAIT 0.5488 (raw argmax)`
  - `target: none · body_gate: none · memory_written: none`
- **Absence lines (2 entries):**
  - `Not recorded: what the creature was doing or why — the record supports the proposed and executed action only; there is no motive field`
  - `Not recorded: whether retrieved memories influenced this choice — retrieval is recorded; influence requires the L3 replay, which does not exist`

### Screen 5 — `F_rejected` (`mochi-1/1/2/action_rejected`)
- **Title (`title.action.rejected`):** `EAT rejected`
- **Caption (`caption.action.rejected`):**
  > "The brain proposed EAT on the yellow square at distance 0.28. The world refused it: the validator returned rejected_not_edible. That status is the simulator's own rule (world truth, not something the creature can see). The refusal itself was recorded as engram eng_00000000."
- **Evidence chips:** `[ [#] Computed ]` + `[ (◐) Partial / not recorded ]`
- **Numerals (neutral archival styling for the rejection engram):**
  - `proposed: eat on yellow_rock (cue "yellow square") · distance 0.28`
  - `executed: wait · validator status: rejected_not_edible (simulator world truth)`
  - `engram eng_00000000 · cue "yellow square" (archival record)`
- **Absence lines (2 entries):**
  - `Not recorded: the validator's own human-readable reason — the decision row stores the status enum but not the reason string; 'not edible' is world truth inferred from the status, not read`
  - `Not recorded: whether the creature understood anything — a recorded refusal is not evidence of understanding`

### Screen 6 — `g2_hidden_plant` (Paused Garden Branch Only — `organism_can_perceive_ripeness=false`)
- **Title (`title.garden.g2_hidden_plant`):** `Garden plant (g2_hidden)`
- **Caption (`caption.garden.g2_hidden_plant`):**
  > "Persistent plant berry_bush_1 (species berry_bush). Under profile g2_hidden, the creature's sensory encoder receives identical shape and colour features regardless of plant state. Whether this plant holds a portion is unknown to the creature."
- **Evidence chips:** `[ <?> Unknown ]` (weakest of `["observed", "hypothesis_unknown"]`) + `[ (◐) Partial / not recorded ]`
- **Numerals (zero portion counts, zero `N/M` ratio, zero ripeness words):**
  - `entity: berry_bush_1 · species: berry_bush · cue: green circle`
  - `organism_can_perceive_ripeness: false · state unknown to the creature`
- **Absence line:**
  - `Not recorded: plant ripeness and portion state — withheld when organism_can_perceive_ripeness=false to prevent affordance leakage`

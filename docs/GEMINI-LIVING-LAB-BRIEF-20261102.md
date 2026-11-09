# Visual delegation brief — Living Lab presentation concepts (2026-11-02)

Owner of this brief: Jantar (architecture, data contract, integration, review).
Owner of the work described here: **Gemini** (visual concepts, layout, typography, motion).

This is a **concept and layout** task first; the Godot prototype comes second and must be
driven by the committed fixtures, not by imagined screenshots.

---

## 1. What this is for

Project Mochlings is adding a small, honest explanation layer: the player can ask *what
happened* about a creature, an event, a care action or a memory, and see a short card backed
by recorded telemetry. The goal is that education feels like **a scientist's field notebook
inside a living garden**, not a debug dashboard pasted onto a pet game — and never like a
narrator inventing feelings.

The authoritative text and numbers come from
`artifacts/living-lab-20261102/explanation_events.json` (assembled `ExplanationEvent` dicts with
`title_key`, `caption_key`, `parameters`, `evidence_classes`, `source_refs`, `absence`) and from
`docs/LIVING-LAB-L0-20261102.md` §3 and §7. The rendered strings are in
`artifacts/living-lab-20261102/harness/assemble_fixture_events.py` (`KEYS`). Do **not** build a
card from `fixtures.json`: that file is raw telemetry, and joining it in GDScript would be
client-side derivation, which this brief forbids. You design how the card *looks*; you do not
write the claims.

## 2. Hard boundaries

**You must not:**

- invent telemetry, numbers, field names or events;
- derive any state on the client: read only the assembled event dict, never `fixtures.json`,
  never `WorldState` fields outside the event;
- write or paraphrase claim text; the strings are `title_key`/`caption_key` + parameters and
  are rendered by the contract layer;
- depict emotion, intention or social meaning (no hearts, no "wants", no speech bubbles that
  imply thoughts, no friendship icons, no affection animation);
- imply that the Mochling is a person, a pet with feelings, or an AI assistant;
- use colour alone to convey an evidence class;
- add backend capabilities, edit `mochi/`, `tests/` (Python), protocol fields, or simulation
  constants;
- decide any game outcome. The client is presentation only.

**You must:**

- design one visual language for all three modes (ambient mark / pinned card / lab expansion);
- use the existing painted, cozy terrarium palette and hand-made look
  (`terrarium/scripts/terrarium_view.gd` colours; `terrarium/art/*`);
- keep captions away from the creature and from the care controls;
- support keyboard focus, dismissal, pause, `reduced_motion`, and scalable font;
- show boring and negative states as deliberately designed screens, not gaps;
- show a second "partial / not recorded" chip whenever `absence` is non-empty, so a card never
  looks fully observed while it also admits something is missing.

## 3. The three modes to design

1. **Ambient** — a small, quiet, **uniform** mark on the creature (one glyph for every event
   kind). One line on hover/tap. Rate-limited; dismissible; auto-fades. It must be readable at
   a glance without stealing focus during play.
   **No entity-type-specific marks** (no ring on "the edible berry", no plant glyph): a
   differentiated ambient mark would leak world truth on the playfield before inspection.
2. **Explain** — a pinned card, 220–320 px wide, anchored near the event but never covering
   the creature or the controls. Contents (in this order):
   - title line: rendered from `title_key` + parameters only (e.g. "EAT executed
     (mask-selected)", "Body gate: WAIT", "Caretaker fed Rezishae") — no free-text titles;
   - the licensed caption from `caption_key` + parameters (2–4 lines);
   - an **Evidence** chip showing the **weakest** class present in `evidence_classes`
     (`Observed`, `Computed`, `Partial`, `Unknown`), text + glyph, never colour-only;
   - a second **Partial / not recorded** chip whenever `absence` is non-empty;
   - a compact numbers block (2–5 rows, monospace numerals, **equal typographic weight** for
     raw and post-mask, no hero number, no growth bar or up-arrow), e.g.
     `raw APPROACH 0.8987 → masked 0.0000` / `raw EAT 0.0957 → post-mask 0.9450` /
     `energy +0.443` / `engram eng_00000000` (neutral archival styling, identical for
     rejections);
   - when the post-mask probability of the selected verb differs from raw by more than 0.15,
     the masked-out top raw verb **must** be shown on the same line;
   - a link to "show sources" that expands the `source_refs` list;
   - each `absence` entry as its own line: "Not recorded: <what> — <why>".
3. **Lab expansion** — the same card, expanded with the full probability vectors (raw and
   post-mask), the verb mask, the body before/after, checkpoint id, profile, and JSON paths.
   Expert instrument, same vocabulary.
   `last_mochi_utterance` / `last_caretaker_utterance` must **not** appear in an action card:
   a CHILDES utterance beside an action reads as a stated reason.

## 4. Required screens (deliver these as boards + a Godot prototype)

1. `A_self_eat` — mask-selected EAT with an engram write (fixture A).
2. `B_hand_feed` — caretaker fed the creature; no neural EAT; energy rose (fixture B).
3. `C_exhaustion` — brain proposed APPROACH, body gate executed WAIT (fixture C).
4. `E_honest_negative` — "Nothing notable" card: WAIT, no memory written, no motive
   supported (fixture E). **This screen is not optional**: it is how the design proves it
   can be boring honestly.
5. `F_rejected` — EAT rejected on a rock, with the world's reason and the rejection engram
   (fixture F).
6. `g2_hidden plant` (only if the garden branch ships) — a plant card that shows the creature
   *cannot* perceive ripeness: no portion count, no badge; the card states what is not known.
   (Contract: `organism_can_perceive_ripeness=false` ⇒ no state-revealing visual.)

Use the exact values from `explanation_events.json` (they are the recorded fixtures, not
illustrative text). Screens that contradict the numbers are rejected even if they look good.
Screen F must name the cue ("yellow square") and label `rejected_not_edible` as simulator truth,
not as something the creature sees.

## 5. Design tokens and accessibility

- One shared token set: type scale (card title / body / numerals / metadata), spacing, corner
  radius, paper texture, ink colours, evidence-chip shapes. Reuse the terrarium palette;
  the notebook should look like paper and pencil, not neon UI.
- Distinguish with colour vision deficiency: distinct glyphs — `eye` = observed,
  `calculator` = computed, `half-eye` = partial / not recorded, `question` = unknown,
  `flask` = experimental, `rewind` = counterfactual (the last two reserved, not used in L1a).
- Contrast: body text ≥ 4.5:1 on the card surface; numerals ≥ 7:1 for the primary number.
- `reduced_motion`: no sliding/scale animations; fade only, ≤120 ms.
- Focus ring visible on keyboard navigation; `Esc` dismisses; the card never traps focus.
- Czech strings will come later: leave room for ~30 % longer text; no baked-in English in
  images.
- Laptop resolution 1280×720 and 1280×1280 (the project's logical viewport); test both.

## 6. Deliverables

1. `terrarium/art/guides/living-lab-concept.md` — the concept: three modes, tokens, the six
   screens described, and the do/don't list from §2.
2. Concept boards as PNGs under `terrarium/art/guides/living-lab/` (one per screen), 1280 px
   wide, readable at 50 % zoom.
3. `terrarium/scripts/explanation_card.gd` — the Godot implementation, reading only the
   assembled event dict **and** the `keys` registry from `explanation_events.json` (fields in
   the contract; no derivation, no defaults that invent data, no title or caption strings
   authored in GDScript — a mirrored copy of the claim text is a defect, not a convenience).
4. `terrarium/scripts/explanation_card_tests.gd` — headless tests: renders A, B, C, E, F from
   `explanation_events.json`; **title and caption** text equal the licensed strings; E contains
   no causal verb; evidence chips present, glyph-distinct and showing the weakest class;
   a second partial chip when `absence` is non-empty; card rect does not intersect the creature
   rect; each absence line renders; raw/post-mask numerals have equal font size; no hero number;
   no utterance text in action cards; no entity-type-specific ambient glyph.
5. Run and report: `godot --headless --path terrarium -s scripts/explanation_card_tests.gd`
   plus the eleven existing validators.

## 7. Review criteria (Jantar's integration review)

- Every number on a screen matches `fixtures.json`.
- Every sentence is either an approved `explanation_key` phrase or a parameter value.
- The negative screen exists and does not look like an error state.
- Nothing implies emotion, intention or social meaning.
- Keyboard, reduced motion, contrast, overlap checks pass.
- No backend edits; no invented fields.

If a required field is missing from the contract, say so and stop — do not invent it.

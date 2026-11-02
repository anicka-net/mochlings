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

The authoritative text and numbers come from `docs/LIVING-LAB-L0-20261102.md` and
`artifacts/living-lab-20261102/fixtures.json`. You design how it *looks*; you do not write
the claims.

## 2. Hard boundaries

**You must not:**

- invent telemetry, numbers, field names or events;
- write or paraphrase claim text; the strings are `explanation_key` + parameters and are
  rendered by the contract layer;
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
- show boring and negative states as deliberately designed screens, not gaps.

## 3. The three modes to design

1. **Ambient** — a small, quiet mark near the event (dot on the creature, ring on a fed
   berry, tiny glyph near a plant). One line on hover/tap. Rate-limited; dismissible;
   auto-fades. It must be readable at a glance without stealing focus during play.
2. **Explain** — a pinned card, 220–320 px wide, anchored near the event but never covering
   the creature or the controls. Contents (in this order):
   - title line: the event in plain words ("EAT executed", "Body gate: WAIT", "Caretaker fed");
   - the licensed caption (2–4 lines);
   - one **Evidence** chip: `Observed`, `Computed`, `Unknown` (text + icon, not colour-only);
   - a compact numbers block (2–5 rows, monospace numerals): e.g.
     `raw EAT 0.10 → post-mask 0.95`, `energy +0.44`, `engram eng_00000000`;
   - a link to "show sources" that expands a small list of receipt references;
   - optional absence line: "Not recorded: why approach was masked at contact".
3. **Lab expansion** — the same card, expanded with the raw probability table, both masks,
   checkpoint id, profile, and JSON paths. Expert instrument, same vocabulary.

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

Use the exact fixture values. Screens that contradict the numbers are rejected even if they
look good.

## 5. Design tokens and accessibility

- One shared token set: type scale (card title / body / numerals / metadata), spacing, corner
  radius, paper texture, ink colours, evidence-chip shapes. Reuse the terrarium palette;
  the notebook should look like paper and pencil, not neon UI.
- Evidence classes must be distinguishable with colour vision deficiency: distinct glyphs
  (`eye` = observed, `calculator` = computed, `question` = unknown).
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
   assembled event dict (fields in the contract; no derivation, no defaults that invent data).
4. `terrarium/scripts/explanation_card_tests.gd` — headless tests: renders A, B, C, E, F from
   fixtures; caption text equals the licensed string; E contains no causal verb; evidence
   chips present and glyph-distinct; card rect does not intersect the creature rect; absence
   line renders when the field is present.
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

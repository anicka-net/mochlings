# PR: Living Lab L0 — shared explanation contract, reconciliation and L1a plan

Branch: `design/living-lab-l0-20261102` (docs, artefacts and tests only — no `mochi/` change)
Base: `main` @ `c86119e` (PR #37 merge)

**Status: design PR. Do not merge without Anna's review. No gameplay default changes.**

---

## What this is

The 2026-11-02 Living Lab handoff proposes a holistic learning layer: explanations,
counterfactuals, biography, experiments, and eventual steering. This PR does the prerequisite
work only:

1. **Reconciles the brief against the live repository** — claim by claim, in code, with line
   references. Several of the brief's assumptions are wrong in ways that change the design.
2. **Defines the shared evidence contract** — one immutable `ExplanationEvent`, one source
   reference vocabulary, one set of evidence classes, one agent vocabulary, and an explicit way
   to say "not recorded".
3. **Proves the contract against real telemetry** — six fixtures collected from the frozen
   `mvp-0.11` controller, assembled by a reference assembler, and checked mechanically.
4. **Plans the smallest honest first slice (L1a)** — three events: body gate, caretaker feed,
   self-meal.
5. **Delegates the visual language to Gemini** with a contract that forbids invented data and
   emotional framing.

No controller, reward, care-profile, garden default or save format changes in this PR.

## The problem the contract solves

The brief says the client must not rediscover causal truth, and that is correct — but the
existing telemetry makes the naive versions of it wrong:

- **Raw and executed disagree.** Fixture A: the brain's raw preference is APPROACH 0.8987 /
  EAT 0.0957; after the action mask it is APPROACH 0.0 / EAT 0.945. A caption built from
  `mochling.action` alone would say "it chose to eat"; one built from raw probability would say
  "it did not want to eat". Both are wrong. The card must carry both vectors and the distance.
- **The frame is primary-only.** Top-level `mochling`/`learning_plane`/`debug_telemetry` belong
  to `mochi-1`; a 1.5 envelope keeps its state view under `state`, not `mochling`. During
  fixture collection this produced a wrong-actor caption for `mochi-2` until fixed. The
  assembler therefore takes `(actor_id, frame)` and the fixture is the regression case.
- **Engram ids collide.** `EngramMemoryBank` numbers ids per bank (`eng_00000000` …), `clear()`
  resets the counter, and `reset_family()` can reuse an actor id. A "memory caused this"
  statement without `(actor_id, timeline_epoch, engram_id)` is unverifiable; fixtures A and F
  literally share `eng_00000000`.
- **The gate receipt is volatile.** `last_step_audits` holds `body_gates` but is *stale*, not
  per-step cleared (the only reset is inside `reset_family`), and the decision row does not carry
  the gate at all. So the "why" for an exhaustion caption dies at the next cognitive boundary.
- **No mask reason is recorded.** The row keeps post-mask probabilities but not the per-verb
  reason, so an honest caption must say "why is not recorded" rather than "because it was at
  contact" — a mistake the first draft of this document made.
- **No stable ids in the side sources.** Care events have no id and `player_seq` resets when a
  new client claims ownership; the family `pairing` and `birth` events share one `id`; the
  spatial-history deque has no id and `epoch + tick + kind` is not unique.

## The contract (summary)

`ExplanationEvent v1` (`schema_version: living-lab-explain/1`) with:

- `event_id = <actor>/<own epoch>/<tick>/<event_kind>[/<care_seq>]` — stable across frames,
  unaffected by another actor's archive or a save/load;
- non-empty `source_refs` that must resolve in the frame; a broken ref downgrades the event to
  `hypothesis_unknown` instead of inventing;
- `evidence_classes` as an ordered list, displayed as the **weakest** class plus a
  "partial / not recorded" chip whenever `absence` is non-empty;
- `title_key` + `caption_key` + `parameters`: captions render from keys only, and the templates
  contain no literal digits;
- `absence: [{what, why}]` so ignorance is a first-class field;
- agent vocabulary: *brain proposed*, *world executed*, *body prevented*, *caretaker supplied*,
  *simulator scheduled*, *experimenter changed* — never "wanted", "knew", "learned", "decided".

Six invariants: reference integrity (S1), stable ids (S2), **no flow back into the brain /
memory / reward** (S3), engram scope by actor+epoch (S4), field-backed causal clauses (S5), and
a pinned event rather than per-frame assembly (S6).

## Measured numbers

| measurement | value |
|---|---|
| single-creature frame today | 22,796 B (learning plane 17,585 B; one decision row ≈ 568 B) |
| adding 7 receipt fields to all 32 rows | +303 B/row → **+9,696 B (+43 %)** → rejected |
| standalone receipt duplicating row fields | ≈ 525 B/receipt → **+4,200 B (+19 %)** → rejected |
| standalone receipt, additive fields only | ≈ 305 B/receipt → **+2,440 B for 8** (+11 %), +4,880 B for 16 (+21 %) |
| pinned event (L1a) | ≈ 700–900 B per actor per notable tick |
| fixtures (seed 42, `flat_debug`, CPU) | A tick 3; B tick 30; C tick 126 (`mochi-2`); D tick 4 (separate session); E tick 48; F tick 2 |

## Six real fixtures and the captions they license

All in `artifacts/living-lab-20261102/`:

- `fixtures.json` — raw telemetry captured from the frozen controller; every case records its
  placement and the evidence it does not have.
- `harness/collect_fixtures.py` — the collector (re-runnable, CPU-only).
- `harness/assemble_fixture_events.py` — the reference assembler: fixtures → `ExplanationEvent`
  dicts with parameter-only captions.
- `explanation_events.json` — the six assembled events (the visual tests read this file).
- `harness/verify_events.py` — the mechanical guard: every `source_ref` resolves; every caption
  number equals a fixture value; templates contain no literal digits; no forbidden causal phrase;
  a caption with non-empty `absence` contains no "because"; the document's `keys` registry equals
  the assembler's. Currently **OK: 6 events verified**.

Captions, verbatim:

- **A** "The brain's raw preference put APPROACH first (0.8987) and EAT low (0.0957). After the
  action mask, EAT was 0.945 and APPROACH was 0.0. The world executed EAT on the red circle at
  distance 0.28 (EAT is allowed within 1.0 units, so the target was in reach). Energy +0.443,
  hunger −0.668, reward 1.9. Engram eng_00000000 was written." *Not recorded: why APPROACH was
  masked.*
- **B** "The caretaker fed Rezishae with red_berry. Energy 0.0 to 0.45; hunger 0.975 to 0.3;
  nutrition 0.45. The decision history did not change (30 rows before and after), so no neural
  decision ran, and no memory was written."
- **C** "The brain proposed APPROACH on red_berry_2. The body gate exhaustion was active, so the
  world executed WAIT instead (source physiology). Energy after the step 0.001. No memory was
  written."
- **D** the A template with tick-4 numbers (raw approach 0.8949 → 0.0; raw eat 0.0997 → 0.9479;
  distance 0.26), a separate session, and an engram was written.
- **E** "The brain proposed WAIT and the world executed WAIT. WAIT was also the highest post-mask
  verb (0.5488); no mask changed the winner and no exploration was drawn. No target was selected,
  no memory was written and no body gate fired." *Not recorded: what it was doing or why; whether
  retrieved memories influenced the choice.*
- **F** "The brain proposed EAT on the yellow square at distance 0.28. The world refused it: the
  validator returned rejected_not_edible. That status is the simulator's own rule (world truth,
  not something the creature can see). The refusal itself was recorded as engram eng_00000000."

## Visual layer (delegated to Gemini): concepts only in this PR

`terrarium/art/guides/living-lab-concept.md` and six concept boards
(`A_self_eat`, `B_hand_feed`, `C_exhaustion`, `E_honest_negative`, `F_rejected`,
`g2_hidden_plant`) come from Gemini via `paseo`/`antigravity`, under the brief in
`docs/GEMINI-LIVING-LAB-BRIEF-20261102.md`. The boards are field-notebook material
(parchment, graphite ink, rule lines) rather than a debug overlay, and boring/negative states
are designed as first-class entries, not error banners. They stay here as design evidence for
the contract, because each board renders one real recorded event with the fixture values on it.

**What was removed from this PR.** The ~1,500-line Godot card and its 374-check test suite were
developed alongside the contract, which made a design-and-provenance PR also a substantial
presentation implementation. They now live on `visual/living-lab-card-prototype` with their own
PR, explicitly as an experimental prototype rather than an integrated feature. This PR is now
design, contract, fixtures and boards only.

Integration found and removed the defect that matters most: the first version kept its own
`EXPLANATION_TEMPLATES` dict in GDScript and its tests defaulted to the stale `0.55 → 1.00`
numbers. A presentation-layer copy of the claim text is exactly the drift the contract exists
to prevent, so the assembler now emits the one `keys` registry inside
`explanation_events.json`, the card loads `doc["keys"]` at runtime, and there is a test
("unregistered key renders empty — no local GDScript mirror"). `verify_events.py` fails if the
document's registry diverges from the assembler.

Evidence chips show the **weakest** class present plus a `Partial / not recorded` chip whenever
`absence` is non-empty; raw and post-mask numerals have equal weight, with the masked-out top raw
verb shown next to the selected verb; ambient marks are one uniform glyph on the creature; no
utterance text in action cards; the `g2` plant board carries no portion ratio and none of
`ripe`/`empty`/`depleted`/`regrowing`.

**Verification of this PR:** Python suite **922 passed, 5 xfailed** (same as `main`); the ten
remaining Godot validators all `[ALL PASS]`. `verify_events.py` reports 6 events, 6 unique ids,
all `source_refs` resolve, captions parameter-clean. The card's own suite (374 checks) moved with
the prototype.

**Packaging is not solved here.** The prototype resolves
`res://../artifacts/living-lab-20261102/explanation_events.json`, which is acceptable for
development tests and not something an exported game can rely on. A runtime needs a packaging
step that ships the single `keys` registry with the build and resolves it inside the exported
resource tree. There must never be a second copy of claim text in GDScript; the registry stays
authoritative.

**Visual review, twice.** The first pass happened while the vision channel was down: the boards
were reviewed through the concept document and the headless tests only, and the PR body recorded
that as a limitation. When native image reading became available the boards were looked at
directly, and that pass found three defects the tests had missed — invented actor names
(`Maeni (mochi-1)`, `Vlček (mochi-2)`; the seeded generator gives `Rezishae` and `Maeni`), an
ambient label clipped for the longest title, and field labels colliding with the actor pill
("d circle (0.28)", "low square (0.28)"). All three are fixed: the harness records
`actor_name` from the frame, Invariant S0 forbids printing a value the record does not contain,
and the card tests now measure text width inside its own bubble and assert that no two field
labels overlap.

**Lesson carried into the contract:** a test that checks "the bubble is inside the viewport"
passes while "the text is inside the bubble" clips. Text-fit needs its own assertion.

## Independent review and triage

An external review (Gemini 4 Argon, `agy` plan mode, pinned model, no tools, full bundle) found
launch-blocking defects. Every one was verified against the code or re-measured before fixing;
none was accepted on the reviewer's word alone.

Verified and fixed: B's inherited numbers (0.55→1.00 vs recorded 0.0→0.45); E was not boring
(contact mask + exploration, replaced with a greedy unmasked WAIT); C's wrong-actor read and
pre/post-step energy inversion; A's invented mask reason; D's false "same session" provenance and
missing engram; F's simulator truth in the caption; the payload math (standalone receipt
duplicates fields → breaches the frame gate); missing modules in the L1a file list
(`cognition.py`, `population_session.py`, `population_persistence.py`, the transport); `event_id`
instability across archive/load; missing `bank_epoch`; `care_seq` vs `player_seq`; family events
sharing an id; history events lacking a stable id; template-baked causal invention; single-chip
evidence inflation; unconstrained title text; "hero number" visual bias; entity-type ambient
glyphs; utterances inside action cards.

Refuted / corrected in the review's own claims: it said `last_step_audits` is cleared each step —
it is not (the only reset is in `reset_family`), which *strengthens* the "don't read it" decision;
and one line reference (`persistence.py:186` → `182`) was slightly off.

## What this PR does not do

- No runtime change of any kind; `grep -c '^mochi/'` over the change set is 0.
- No change to `mvp-0.11`, care-profile constants, garden defaults or rewards.
- No L2 (timeline/biography), L3 (`Why?` replay), L4 (experiments), L5 (social), L6 (steering).
- No LLM anywhere in the caption path.
- The garden branch (`garden/persistent-plants-20261031`) is untouched by this branch; it has
  since been rebuilt as `garden/clean-20261103` (PR #40) so a plant card can cite a garden that
  is on `main`.

## Recommendations (provisionally chosen 2026-11-03, awaiting this PR's review)

The four questions were put to Anna in conversation and she chose the option recommended in
each case. Those choices are recorded in the L0 doc §11 as the **intended scope** for L1a and
L1b — not as approved decisions, because this PR has not been reviewed as a concrete proposal
yet, and no implementation should treat them as settled:

1. **Verbosity:** occasional dismissible marks — one uniform glyph on the creature on notable
   ticks, the card only on request.
2. **World truth:** perceptible view only. `is_edible` and nutrition stay in the research/lab
   mode; the play surface never renders an answer key.
3. **History:** one pinned event per actor in L1a; the receipt ring stays deferred to L1b.
4. **Garden:** rebuilt as PR #40 first; L1a ships without plant cards and gains them after
   #40 merges.

## Reproduce

```
# fixtures (CPU, frozen checkpoint; ~2 min per case)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python \
  artifacts/living-lab-20261102/harness/collect_fixtures.py

# assembled events + mechanical verification
python3 artifacts/living-lab-20261102/harness/assemble_fixture_events.py
python3 artifacts/living-lab-20261102/harness/verify_events.py     # OK: 6 events verified

# design branch has no runtime change; the full suite must still be green
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```

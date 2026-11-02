# Living Lab — L0: the shared explanation contract (design, 2026-11-02)

**Status: design only. No runtime change, no gameplay default change, no merge without Anna's
review.** This document defines the evidence vocabulary and event contract that every player
surface (ambient captions, contextual cards, science panels, biography, experiments, future
steering) must share. It reconciles the 2026-11-02 Living Lab handoff against the live
repository and names exactly which telemetry is missing for honest captions.

Companion files in this PR:

- `docs/LIVING-LAB-RECONCILIATION-20261102.md` — the claim-by-claim audit of the brief.
- `docs/GEMINI-LIVING-LAB-BRIEF-20261102.md` — the visual delegation contract (Gemini owns
  visual concepts; this document owns data).
- `artifacts/living-lab-20261102/harness/collect_fixtures.py` and `fixtures.json` — six
  explanation fixtures collected from the **real frozen controller**, not written by hand.
- `docs/L1A-PLAN-20261102.md` — the proposed first implementation slice.

---

## 0. Environment work: explicitly paused, not abandoned

The garden (persistent fruit-bearing plants) is **complete locally and paused pending review**:

| branch | head | state |
|---|---|---|
| `design/environment-proposal-20261031` (PR #38) | `1adeff9` | docs only, open, unmerged, unchanged |
| `garden/persistent-plants-20261031` | `9692b53` | 19 commits, 26 garden tests, 53 Godot presentation tests, 11 Godot validators green, Python suite 949 passed / 5 xfailed; **not pushed** |

**Why paused rather than finished:** GitHub credentials are still dead (invalid `gh` token,
no `GH_TOKEN`, no SSH key), so the branch cannot be pushed, reviewed by CI, or merged. The
garden code itself needs no further work; it needs a push and a review. Resuming it is
Anna's call; nothing in this design PR depends on the garden being merged, and no garden
file is touched here.

This L0 design branch is based on `main` (`c86119e`), so it stays independent of the paused
garden branch. Where a surface depends on garden telemetry it is marked
**(garden branch only)**.

## 1. Reconciliation: the brief against the live repository

The brief says it verified the baseline before writing. It is mostly right; the deviations
matter, and three of them change the design. Full table in
`docs/LIVING-LAB-RECONCILIATION-20261102.md`; the load-bearing ones:

| brief claim | live repo | consequence |
|---|---|---|
| `LearningPlaneView` has a bounded 32-decision history | **true**: `mochi/terrarium/session.py:971–990` appends one row per decision and trims to 32; population does the same at `population.py:620–632` | every card must survive its row ageing out: either a bounded presenter cache or an explicit "history no longer retained" |
| Slice 3 `Why?` is documented, not implemented | **true**: `docs/learning_plane.md:26`; no counterfactual code anywhere in `mochi/terrarium/` | L3 is future work, not a gap L0 repairs |
| decision rows carry proposed vs executed | **partly true**: rows carry `selected_verb`, `executed_action`, `action_status`, `execution_source` | they do **not** carry `sim_time`, `timeline_epoch`, `actor_id`, `body_gates`, the validator's reason string, or the outcome deltas |
| body-gate provenance exists | **true but volatile**: `population.py:633–650` builds `body_gates` (at `:642`) inside `last_step_audits`, kept for exactly one step (set at `:650`, cleared at `:885`) | the "why" for an exhaustion caption is destroyed on the next tick unless captured |
| engram ids are usable as global keys | **false**: `mochi/memory/bank.py:56` numbers engrams `eng_00000000` **per bank**, so every actor's bank starts at `eng_00000000` | any cross-actor join must key on `(actor_id, engram_id, bank epoch)`; the fixtures prove the collision |
| care events are addressable | **partly**: `care.py:136–143` writes a dict into `habitat.care_events`, trimmed to the last 24 | no stable event id, no per-event actor epoch, no statement of neural non-participation |
| lineage includes allele provenance | **true**: `genetics.py:56–68` (`Allele`) stores `origin_parent_id` + `origin_allele_index`; `population.py:818–840` exposes it | birth/family cards can cite real allele origins today |
| spatial history is a player-facing source | **false today**: `PopulationSession.history_snapshot()` (`population_session.py:334`) is not carried in `WorldState` and no client reads it | world-history cards need an additive read-only pull or frame field in L1b |
| protocol 1.4 single-creature, 1.5 population | **true**: `protocol.py:10`, `protocol.py:14` | new fields must be additive and optional so 1.4 frames stay valid |
| `cozy-v2` default, `cozy-v3` opt-in frozen | **true**: `day_cycle.py:41–61`, freeze pinned by `tests/terrarium/test_care_profile_freeze.py` | explanation text must be profile-aware: never promise an exhaustion gate under legacy/`cozy-v1` (`care.py:29`) |
| garden telemetry exists | **on the paused branch only**: `EntityView.plant`, `WorldState.garden`, `organism_can_perceive_ripeness` | cards about plants must degrade cleanly when the garden is off |

Three brief statements need correction in spirit, not just detail:

1. **"tap an event … to see a What happened? card"** is achievable now for decisions, care,
   birth and memory, but **not** for world-history or peer encounters, because those sources
   are not in the frame. L0 must therefore distinguish *available* evidence from *planned*
   evidence rather than promising a uniform inspector.
2. **"the same statement must not become more certain when moving from an expert panel to a
   casual caption"** is correct and stronger than it looks: in this checkpoint the raw
   preference is often the *opposite* of the executed action (fixture A: raw `approach` 0.90,
   executed `eat`), so a casual caption built from `mochling.action` alone would be wrong.
3. **"do not use a free-form LLM"** is not merely a preference: with no receipt fields in the
   row for the mask, the LLM would have to invent the causal link. The contract below makes
   invention mechanically detectable.

## 2. Why one contract, in three real failure modes

All three are demonstrated by the committed fixtures (§6), not hypothesised:

1. **Wrong actor join.** The population frame's top-level `mochling`, `learning_plane` and
   `debug_telemetry` are the *primary* actor's. During collection, joining actor `mochi-2`'s
   audit against the top-level plane produced a row showing `approach → green_herb` while the
   audit said `approach(red_berry_2) → wait(physiological_exhaustion)`. A client that does
   this would caption the wrong creature's decision.
2. **Raw-vs-executed confusion.** Fixture A: `raw_verb_probs.eat = 0.0957`,
   `post_mask_verb_probs.eat = 0.945`, executed `eat`. A caption reading only the executed
   verb would say "it chose to eat"; a caption reading only raw probability would say "it did
   not want to eat". Both are wrong. The honest statement needs *both* numbers and the mask.
3. **Identity collision.** Fixture A and fixture F both write `eng_00000000` — different
   sessions, different banks. Any "memory X caused Y" statement without the actor and bank
   scope is unverifiable.

## 3. The explanation contract

An explanation event is an **immutable, versioned, presenter-assembled record**. It is built
by a small read-only assembler from existing telemetry; the client never derives causal
claims, and nothing here is an input to the brain.

### 3.1 Shape

```
ExplanationEvent v1
  schema_version: "living-lab-explain/1"
  event_id:        "<actor_id>/<timeline_epoch>/<tick>/<event_kind>"      # stable, unique
  timeline_epoch:  int            # from the frame; invalidates across reset/load
  tick:            int            # cognition boundary tick
  sim_time:        float          # seconds of simulated time (NEW, see §5.1)
  actor_id:        str | null     # subject creature when applicable
  related_entity_ids: [str]       # world entities referenced (targets, peers, plants)
  domain:          "action" | "care" | "body" | "memory" | "family" | "ecology" | "world"
  event_kind:      str            # e.g. "action_executed", "action_rejected",
                                  # "body_gate_fired", "care_hand_feed", "engram_written",
                                  # "birth", "plant_depleted" (garden branch only)
  severity:        "notable" | "ordinary" | "quiet"
  source_refs: [SourceRef]        # REQUIRED, non-empty
  proposed_action: {verb, target_id} | null
  executed_action: {verb, target_id} | null
  action_status:   str | null     # ActionStatus value, e.g. "rejected_not_edible"
  execution_source: "controller" | "physiology" | "family" | "caretaker" | null
  body_gate:       "exhaustion" | "fatigue_rest" | "family_ceremony" | null   # NEW
  observed_changes: [{field, before, after, units}]   # e.g. energy, hunger, portions
  evidence_class:  "observed" | "computed" | "counterfactual_model_input" |
                   "experimentally_supported" | "hypothesis_unknown"
  explanation_key: str            # i18n key, not prose
  parameters:      { ... }        # values interpolated into the key
  certainty_limit: str | null     # mandatory text for non-"observed" classes
  provenance: {
    checkpoint_id, care_profile, environment_profile,
    intervention_id?, run_or_snapshot_id?
  }
  absence: [{what, why}]          # what could NOT be established, and why (§3.4)
```

`SourceRef` is the join, and it is the only thing that may be used to build a caption:

```
SourceRef v1
  source: "decision_row" | "engram_write" | "engram_snapshot" | "care_event"
        | "family_event" | "lineage" | "body_state" | "world_entity"
        | "day_cycle" | "history_sidecar" | "garden_summary"
  actor_id?: str
  timeline_epoch?: int
  decision_tick?: int
  engram_id?: str
  care_seq?: int
  history_event_index?: int
  field_path?: str               # optional exact path inside the source object
```

**Invariant S1.** Every `ExplanationEvent` has ≥ 1 `SourceRef`, and every referenced
(source, key) tuple resolves to a value that exists in the frame or in a declared sidecar at
assembly time. If it does not resolve, the event is *downgraded* to
`evidence_class="hypothesis_unknown"` with `absence` entries, or dropped (§3.5).

**Invariant S2.** `event_id` is unique within a `timeline_epoch` and stable across frames:
`(actor_id, epoch, tick, event_kind)`. One decision per actor per tick guarantees
uniqueness; a tick with two events of the same kind (e.g. two care events) appends a
disambiguator (`care_seq`).

**Invariant S3.** No field of an `ExplanationEvent` is ever read by the encoder, the brain,
the reward path or the memory bank. The assembler consumes telemetry; nothing flows back.

### 3.2 Evidence classes (persistent, visible on expansion)

| class | means | may be said |
|---|---|---|
| `observed` | a recorded fact | "the world executed WAIT", "an engram was written" |
| `computed` | a faithful arithmetic consequence of recorded facts | "0.4 energy was gained", "distance 3.2" |
| `counterfactual_model_input` | a read-only replay with one input changed | "removing this memory changed the EAT probability to X *in this replay*" — never "it would have" |
| `experimentally_supported` | a named protocol, comparison and limitation | only with the protocol reference and the model/profile it applies to |
| `hypothesis_unknown` | inference not established by the record | "the record does not establish why" |

### 3.3 Agent vocabulary

Captions name the agent, never the feeling:

- **brain proposed** — `proposed_action` from the controller.
- **world executed** — validator/applier produced `executed_action`.
- **body prevented** — `execution_source="physiology"` and `body_gate` set.
- **caretaker supplied** — `execution_source="caretaker"` / care event.
- **world scheduled** — replenishment queue, regrowth timer, birth delay.
- **experimenter changed** — only inside a declared experiment/snapshot, with
  `provenance.intervention_id`.

Forbidden without a separately measured functional definition: "wanted", "knew", "decided
to help", "felt", "learned to forage", "taught", "understood", "preferred" (as a mental
state). Allowed when the number is the subject: "the raw probability of EAT was 0.10 and the
post-mask probability was 0.95".

### 3.4 Absence semantics

Ignorance must be representable, not inferred from a missing field:

```
absence: [
  {"what": "why EAT became available", "why": "the per-decision action mask reasons are not recorded"},
  {"what": "whether the memory influenced the choice", "why": "retrieval is recorded; influence requires the L3 replay"},
  {"what": "this creature's earlier history", "why": "decision history retains 32 rows; the event is older"}
]
```

A caption with a non-empty `absence` list is still allowed to say what *was* observed; it
must not fill the gap.

### 3.5 Assembly rules

1. Assemble on demand, for one `(actor_id, epoch, tick)`. Never assemble per frame for all
   actors.
2. Resolve sources in a fixed order; the first missing required source downgrades the event.
3. `severity` is decided by a declared predicate table (executed ≠ proposed, status ≠
   success, engram written, body gate fired, birth, plant state change), not by aesthetics.
4. Text is rendered from `explanation_key` + `parameters` only. No string formatting may
   introduce a claim that is not a parameter.
5. The assembler is pure: no RNG, no time, no writes; same inputs → byte-identical output
   (tested).

## 4. Surface mapping (what a player can tap, and what backs it today)

| surface | sources available today | join key | gap for an honest card |
|---|---|---|---|
| creature card | `MochlingStateView` (body, action, `action_status`, `executed_action`, `execution_source`, `is_exhausted`, `is_resting`, `memory_bank_count`), envelope `learning_plane` | actor + current frame | current-frame only; no per-tick history of body gates |
| decision card | `learning_plane.decision_history[tick]` (32 rows) | actor + epoch + tick | missing `sim_time`, `epoch`, `actor_id`, gate, reason, deltas (§5) |
| memory card | `recent_engrams` (10), `last_engram_write`, decision row `memory_written`/`retrieved_memories` | `(actor_id, engram_id)` | retrieved similarity is stored, influence is not (L3); cue is decoded features, not a name |
| care card | `WorldState.care.events` (24, shared), `feeding_offer` rows | `player_seq` + tick | no event id; no actor epoch; no "no neural EAT" statement (§5.3) |
| exhaustion/rest card | frame flags + `care` rows + (volatile) `last_step_audits.body_gates` | actor + tick | gate provenance not retained per decision (§5.2) |
| birth/family card | `family.events`, `MochlingEnvelope.lineage` (alleles with origins), `family.pending` | family event id | child's engram count at birth is not recorded as an event |
| world-history card | `history_snapshot()` (sidecar, `mochi-spatial-history-v1`) | sidecar `epoch` + `tick` + `kind` | not in the frame; needs an additive pull (L1b) |
| object card | `EntityView` (shape/colour/position/`is_movable`), `WorldState.ecology` | entity id + tick | no interaction history per entity; edibility is world truth, not perception |
| plant card **(garden branch only)** | `EntityView.plant`, `WorldState.garden`, `organism_can_perceive_ripeness` | entity id + tick | who-depleted-when is not recorded; `g2` must not show portions (§garden brief) |
| decision "why" (L3) | nothing yet | — | requires immutable snapshot + replay; out of scope here |

## 5. Missing telemetry (additive, read-side only)

These are the smallest changes that let honest captions exist. Every one is additive to an
existing structure, optional in the schema, and covered by a test that proves it cannot
reach the controller.

**5.1 A separate, bounded action-receipt ring** (`LearningPlaneView`).

Measured payload first: today's single-creature frame is **22,796 bytes**, of which the 32-row
`learning_plane` is **17,585 bytes** (a decision row is 568 bytes). Enriching every row with
the receipt fields below costs **+303 bytes per row = +9,696 bytes per frame (+43 %)**; an
eight-row receipts ring costs **+2,424 bytes (+11 %)**. That measurement decides the shape:

```
LearningPlaneView v1.1 (additive):
  action_receipts: [ActionReceipt]   # bounded to 8, newest last
ActionReceipt:
  tick, sim_time, timeline_epoch, actor_id
  proposed_action, executed_action, action_status
  execution_source, body_gate ("exhaustion"|"fatigue_rest"|"family_ceremony"|null)
  outcome_message            # the validator's own reason string
  outcome_deltas             # delta_energy, delta_hunger, reward, nutrition_gained, displacement
  targets_present            # ids within the decision's relevant range
```

Rationale: the 32-row history stays byte-compatible for existing consumers, while honest
captions get a declared, bounded window. A card older than eight decisions says
**"action receipt no longer retained"** through the `absence` mechanism (§3.4) rather than
pretending. Every field above is already computed in the same scope as the existing row; none
is a neural input. `outcome.message` is the honest replacement for re-deriving "too far" vs
"not edible" — the brief forbids re-deriving, and this string already exists on the outcome
object.

**5.2 Keep the gate receipt with the receipt.** The `body_gates` block exists only in
`last_step_audits`, cleared every step. The `ActionReceipt.body_gate` field above carries it;
the volatile audit stays a last-step debugging view and is never cited by a caption.

**5.3 Care-event identity.** Add `care_seq` (monotonic, already implicit in `player_seq` for
player actions) plus `neural_eat_tick: null` semantics: the event must record
`"neural_action": "none"` explicitly rather than requiring the client to prove a negative by
looking for a missing decision row. Also `entity_kind_at_feed` = `"world_food"` |
`"garden_plant"` (the latter only when the garden is enabled), and `portions_after` for
plants.

**5.4 Engram scope.** Every engram reference in the contract is `(actor_id, engram_id)`
plus `bank_epoch`; `recent_engrams` entries gain `actor_id` and `bank_epoch` so a presenter
cannot conflate banks.

**5.5 Retrieval influence is not a field.** Deliberately not added: whether a retrieved
memory changed the choice is only establishable by L3's replay. Until then the caption says
"four memories were retrieved; whether any of them influenced this choice is not recorded".

**5.6 History sidecar read path.** For L1b: expose `history_snapshot()` through the existing
read-only command channel (or an additive `WorldState.history_summary` block with counts and
the last N events). Never write it into the save.

**5.7 Family/birth evidence.** Add to a birth event: `child_id`, `generation`,
`alleles_received` (locus → {value, origin_parent_id}), and `child_engram_count: 0` recorded
at birth. All are already available in `genetics.py`/`population.py`.

**5.8 Plant depletion attribution (garden branch, only if it ships).** Record
`(entity_id, actor_id, tick, portions_before, portions_after)` in a bounded world-event list
so "the patch was depleted when A ate; B's later attempt failed" is a recorded fact rather
than a reconstruction.

## 6. Fixtures: six real cases, with the caption each licenses

Collected by `artifacts/living-lab-20261102/harness/collect_fixtures.py` against the frozen
`mvp-0.11` checkpoint, seed 42, `flat_debug`, CPU. Full rows in `fixtures.json`. Placement
is recorded in each case: the creature is put near a target so the case exists. **None of
these cases claims the creature found the target autonomously.**

### A. Self-meal at contact (mask-selected), tick 3, sim 1.2

| field | value |
|---|---|
| proposed verb | `eat` (raw p: eat **0.0957**, approach 0.8987) |
| post-mask | eat **0.945**, approach 0.0 |
| executed | `eat` on `red_berry`, status `success`, source `controller` |
| engram | `eng_00000000`, cue "red circle", reward 1.90, Δenergy +0.443, Δhunger −0.668, salience 0.70 |

**Licensed caption:** "The brain proposed EAT on the red berry. Its raw preference was low
(0.10); after the action mask it was 0.95, because approach was not allowed at contact. The
world executed EAT: energy +0.44, and engram `eng_00000000` was written."

**Forbidden:** "it wanted to eat", "it chose wisely", "it learned that berries are food".

### B. Caretaker hand-feeding, tick 30, sim 12.0

| field | value |
|---|---|
| care event | `kind=hand_feed`, `entity_id=red_berry`, `nutrition=0.45`, `player_seq=1` |
| body | 0.55 → 1.00 energy, hunger 0.75 → 0.075 |
| decision rows | 30 before, 30 after → **unchanged** |
| engrams | bank size unchanged |

**Licensed caption:** "You fed Maeni. Energy rose 0.55 → 1.00 and the berry was consumed.
The feeding did not run a neural decision (no decision row was created) and no episodic
memory was written."

### C. Exhaustion gate, actor `mochi-2`, tick 126, sim 50.4

| field | value |
|---|---|
| proposal (audit) | `approach` on `red_berry_2` |
| executed (audit) | `wait`, status `physiological_exhaustion`, source `physiology` |
| gate | `exhaustion.active=true`, `ticks=1`; energy after = 0.0012 |
| engram | none (`memory_written: null`) |

**Licensed caption:** "The model proposed APPROACH. The body was exhausted (energy 0.001), so
the world executed WAIT. No neural meal and no memory write occurred."

**Forbidden:** "it wanted to eat but was too tired" (motive) — the record supports the
proposal and the gate, not a desire.

### D. Raw-vs-mask asymmetry, tick 4, sim 1.6

Same session as A, one decision later: raw eat 0.0997 → post-mask 0.9479, executed eat.
**Licensed caption:** the same as A without the memory sentence. **Purpose:** proves the
contract needs both probability vectors, and that a caption built from `mochling.action`
alone is insufficient.

### E. Honest negative, tick 49, sim 19.6

| field | value |
|---|---|
| executed | `wait`, no target, status `success` |
| raw | approach 1.00, eat 0.00; post-mask eat 0.044 |
| engram | none |
| retrieved | four engrams (`eng_00000004`, `eng_00000001`, `eng_00000002`, `eng_00000003`) |

**Licensed caption:** "The brain proposed WAIT and the world executed it. No memory was
written and no body gate fired. Four memories were retrieved in the ordinary way; whether any
influenced this choice is not recorded. This trace does not support an interpretable motive."

**Forbidden:** any sentence that turns retrieval into causation.

### F. Rejected attempt, tick 2, sim 0.8

| field | value |
|---|---|
| proposed | `eat` on `yellow_rock` (raw eat 0.7266) |
| executed | `wait`; status `rejected_not_edible` |
| engram | `eng_00000000` **was written** (rejections are salient) |

**Licensed caption:** "The brain proposed EAT on the yellow rock. The world refused it: a
rock is not edible. The failed attempt was itself recorded as engram `eng_00000000`."

**Note the trap:** a rejection is a *real* memory, and its id collides with A's engram id in
a different bank. The caption must carry the actor.

## 7. Representative UI examples

Three presentation modes, one vocabulary. Text below is what the assembler may output for
the fixtures above; nothing else is allowed.

**Ambient (default, rate-limited):** an unobtrusive dot on the creature with one line on
hover/tap:

- exhaustion: "Body gate: WAIT (exhausted)."
- hand-feed: "Caretaker fed Maeni. No neural EAT."
- self-meal: "EAT executed · engram written."

**Explain (pinned card, 2–4 lines):** the licensed captions in §6, plus an `Evidence` row
whose label is the evidence class (`Observed`, `Computed`, `Unknown`) and which expands to
exact numbers:

```
Brain proposed     eat (raw 0.10 → post-mask 0.95)
World executed     eat · red_berry · success
Body               energy +0.44 · hunger −0.67
Memory written     eng_00000000 · "red circle" · reward 1.90
Evidence           Observed + Computed
Why we know        decision row @ tick 3 · engram write @ tick 3
Not recorded       why approach was masked at contact
```

**Lab (expert):** the same event with the raw probability table, both masks, the checkpoint
identity, the profile, and links to the exact JSON paths (`source_refs`). No new claims.

**Negative / boring rendering** (a first-class requirement, not an edge case):

```
Nothing notable.
Brain proposed wait · world executed wait · no memory written · no body gate.
This trace does not support an interpretable motive.
```

**Accessibility and i18n:** every string is an `explanation_key` + parameters, English base
with Czech keys reserved; evidence classes are also icons and text (never colour-only);
cards never cover the creature or the controls; keyboard navigation and pause are supported;
`reduced_motion` disables transitions; verbosity is a player preference (`off` /
`occasional` / `detailed`), stored per player, never in creature history.

## 8. Measurable acceptance criteria

L0 and L1a must each demonstrate these, with named tests:

| # | criterion | how it is measured |
|---|---|---|
| 1 | **Trajectory invariance** | same seed/config, UI+recording on vs off: per-actor `proposed_action`, `executed_action`, `action_status`, `memory_written`, and the Python/NumPy/Torch RNG states are identical. Test compares hashes of the decision logs, not prose. |
| 2 | **Reference integrity** | every emitted event's `source_refs` resolve in the same frame; a deliberately broken ref must downgrade to `hypothesis_unknown` rather than raise or invent. |
| 3 | **Actor isolation** | joining `mochi-2`'s audit against the top-level plane must be impossible through the API: the assembler takes `(actor_id, frame)` and returns `mochi-2`'s row or `None`. Fixture C is the regression case. |
| 4 | **Honest negatives** | fixtures E and F render as specified; a caption with a non-empty `absence` list must not contain a causal verb. Asserted by a forbidden-phrase list per class. |
| 5 | **No leakage** | no `ExplanationEvent` field is imported by `mochi/perception`, `mochi/brain`, the reward path or `EngramMemoryBank`; an import-graph test enforces the direction. |
| 6 | **Contract compatibility** | a 1.4 single-creature frame and a 1.5 population frame both assemble; optional fields absent → degraded caption, never a crash. |
| 7 | **Determinism** | assembling the same tick twice yields byte-identical JSON; no wall-clock or RNG in the assembler. |
| 8 | **CPU budget** | measured: card assembly for one tick < 2 ms on CPU; 32-row timeline build < 5 ms; no per-frame assembly for all actors. Numbers recorded in the L1a result doc. |
| 9 | **Boring coverage** | the fixture set contains at least one negative, one rejected, one gate and one caretaker case; the Godot presentation test renders all of them. |
| 10 | **Visual validation** | Gemini's screens: ordinary, unusual, boring; text compared against `fixtures.json`; keyboard, overlap and colour-independence checks. |

**Stop conditions** (from the brief, made mechanical): if a caption cannot cite a receipt,
omit or downgrade it; if replay fidelity fails, disable the L3 control; if a feature harms
playability or CPU, reduce automatic display before changing the creature.

## 9. L1a — the first implementation slice (plan)

Scope: **three events only** — exhaustion, hand-feeding, self-eating — in ambient and explain
modes, plus the shared assembler. No timeline, no biography, no lab, no counterfactuals.

Deliverables (see `docs/L1A-PLAN-20261102.md` for the file-level plan):

1. `mochi/terrarium/explanation.py` — pure assembler: `assemble_events(frame, actor_id)`,
   `explanation_for(frame, actor_id, tick, kind)`, the §3.1 dataclasses, the absence builder.
   No imports from brain/memory/perception.
2. Additive receipt fields from §5.1–5.3 in `session.py` and `population.py` (7 + 3 fields),
   with tests proving identical decisions before/after.
3. Python tests: `tests/terrarium/test_explanation_contract.py` — fixtures A–F as unit
   fixtures (committed JSON), reference integrity, actor isolation, determinism, absence,
   no-leakage import graph, trajectory invariance.
4. Godot: `terrarium/scripts/explanation_card.gd` rendering from the assembled event only
   (Gemini's visual layer), plus `explanation_card_tests.gd` for the three cases and the
   negative.
5. Docs: `docs/L1A-RESULT-20261102.md` with CPU numbers and the three captions beside their
   receipts.

Exit evidence: manual play through each of the three cases with the card open, CPU
measurements, the full Python suite green, headless Godot tests green, and **no change to
`mvp-0.11`, the care profiles, the garden defaults or any reward**.

## 10. Visual delegation

`docs/GEMINI-LIVING-LAB-BRIEF-20261102.md` is the contract: Gemini owns concepts, layout,
typography, motion and the three modes' visual language; the data contract above is fixed
and Gemini may not invent fields, derive state, or write claim text. Deliverables are concept
boards plus a Godot layout prototype driven by `fixtures.json`, with boring and negative
states shown explicitly.

## 11. Decisions for Anna

1. **Default verbosity:** occasional dismissible marks (suggested) vs all explanations
   opt-in.
2. **World truth for players:** may a non-research player inspect `is_edible`/nutrition by
   explicit request ("inspect" mode), or only the creature's perceptible view? Suggested:
   explicit request only, clearly labelled, never in blind study mode.
3. **Timeline retention:** presenter cache only (bounded, lost on reload) vs an opt-in
   sidecar journal. Suggested: cache first, sidecar later and separate from the save.
4. **Garden:** resume the paused branch (needs push + review) before L1b's plant card, or
   ship L1a without plant cards?

## 12. Explicitly out of scope

L2 (timeline, biography, album), L3 (`Why?` replay), L4 (experiment worksheet), L5a/b
(social observation/signalling), L6 (steering) are **not** implemented here, and this PR
makes no runtime change. L3–L6 remain the brief's roadmap; L0 only fixes the vocabulary they
must reuse, so that a future steering receipt cannot be worded like an observed event.

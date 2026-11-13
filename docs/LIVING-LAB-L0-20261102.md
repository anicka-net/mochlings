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
- `artifacts/living-lab-20261102/harness/assemble_fixture_events.py`, `verify_events.py` and
  `explanation_events.json` — the reference assembler, its mechanical verifier (source refs
  resolve, captions parameter-clean, no forbidden phrases), and the six assembled events with
  the exact captions this document quotes. The document also carries the single `keys` registry;
  a client that keeps its own copy of the claim text is a defect, and the verifier fails if the
  document's copy diverges.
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
| body-gate provenance exists | **true but volatile**: `population.py:633–650` builds `body_gates` (at `:642`) inside `last_step_audits` (set at `:650`); the only reset to `None` is at `:885` inside `reset_family`, so between cognitive boundaries the audit is **stale, not empty** | the "why" for an exhaustion caption is destroyed on the next tick unless captured |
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
  schema_version: "living-lab-explain/1.1"   # v1 refs were not identity-safe, see §3.5
  event_id:        "<actor_id>/<own timeline_epoch>/<tick>/<event_kind>[/<care_seq>]"
  timeline_epoch:  int            # the epoch recorded WHEN the event was produced,
                                  # not the frame's current epoch (archiving another
                                  # actor or loading a save increments the frame epoch
                                  # without clearing history: population_session.py:524,
                                  # :607)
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
  evidence_classes: [ "observed" | "computed" | "counterfactual_model_input" |
                      "experimentally_supported" | "hypothesis_unknown" ]
                                  # ordered, most-certain first; the card shows the
                                  # WEAKEST class present plus a "partial / not
                                  # recorded" chip whenever absence is non-empty
  title_key:       str            # i18n key for the card title, never free text
  caption_key:     str            # i18n key for the caption, not prose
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
  engram_id?: str               # scoped by actor + epoch (see Invariant S4)
  care_seq?: int                # monotonic per habitat, NOT player_seq
  family_event_id?: str         # always paired with family_event_kind
  family_event_kind?: str       # pairing and birth share the same pending id today
  history_event_seq?: int       # monotonic at emit time; the deque index is unstable
  field_path?: str               # optional exact path inside the source object
```

**Invariant S0 (no invented labels).** An event may print only values that the record
contains. The actor's display name comes from `actor_name` (the frame's `inspected_actor.name`
for a single creature, the envelope's `name` in a population frame); if the record does not
carry it, the actor id is printed instead. An earlier revision of the reference assembler
mapped `mochi-1 → "Maeni"` and `mochi-2 → "Vlček"`; both were invented — the seeded generator
gives `mochi-1 = Rezishae` and `mochi-2 = Maeni`, and "Vlček" existed nowhere. Same rule for
entity labels: the cue (colour + shape) may be printed, the simulator id may be printed when it
is the reference, and nothing else.

**Invariant S1.** Every `ExplanationEvent` has ≥ 1 `SourceRef`, and every referenced
(source, key) tuple resolves to a value that exists in the frame or in a declared sidecar at
assembly time. If it does not resolve, the event is *downgraded* to
`evidence_classes=["hypothesis_unknown"]` with `absence` entries and `certainty_limit`, or
dropped (§3.5).

**Invariant S2.** `event_id` is unique within a `timeline_epoch` and stable across frames:
`(actor_id, epoch, tick, event_kind)`. One decision per actor per tick guarantees
uniqueness; a tick with two events of the same kind (e.g. two care events) appends a
disambiguator (`care_seq`).

**Invariant S3.** No field of an `ExplanationEvent` is ever read by the encoder, the brain,
the reward path or the memory bank. The assembler consumes telemetry; nothing flows back.

**Invariant S4 (engram scope).** An engram reference is `(actor_id, timeline_epoch,
engram_id)`. `EngramMemoryBank` numbers ids per bank (`memory/bank.py:56`), `clear()` resets
`_next_id` to 0 (`:41`), and `reset_family()` resets the actor counter so a later child can be
`mochi-3` again (`population.py:878`). Without the epoch, `eng_00000000` is ambiguous.

**Invariant S5 (causal clauses must be field-backed).** A caption may contain a causal clause
only if a parameter is filled from a resolved source field that states it. If the
corresponding fact is listed in `absence`, the caption must not assert it. Mechanical test:
caption templates contain no literal digits, and the rendered text contains no "because"
whenever `absence` is non-empty (`artifacts/living-lab-20261102/harness/verify_events.py`).

### 3.5 Correction (2026-11-09): SourceRef v2 and `living-lab-explain/1.1`

The v1 reference contract above described the right idea and the implementation did not
enforce it. `verify_events.py` resolved a reference by *scanning all fixture cases* for the
first one whose optional fields matched, so a reference with only an `engram_id` resolved to
whichever case happened to hold that local id. The fixtures made this concrete: `A_self_eat`
and `F_rejected_eat` are two independently recorded sessions that both contain
`eng_00000000`, with different cues and different outcomes. A reference intended for one of
them could appear sourced while resolving to the other. Three further defects were in the
same function: numeric parameters passed if *any* number in the resolved case agreed with
them, case coverage was checked by unique tick values rather than case identity, and a care
event had no identity at all beyond "the case's care event".

**What changed.**

```
SourceRef v2  (ref_contract = "source-ref/2")
  source:           "decision_row" | "engram_write" | "care_event" | "body_state"
                  | "world_entity" | "case"
  case_id:          str          # REQUIRED: the recorded case, by fixture case identity
  session_id:       str          # REQUIRED: that case's independent recording session
  actor_id:         str          # REQUIRED
  timeline_epoch:   int          # REQUIRED
  decision_tick?:   int          # required for decision_row / case / body_state
  engram_id?:       str          # required for engram_write; identity is
                                 # (session_id, actor_id, engram_id)
  care_seq?:        int          # required for care_event; identity is
                                 # (session_id, actor_id, care_seq), stable across
                                 # repeated hand-feeds, save/load, and separate sessions
  entity_id?:       str          # world_entity: must be the case's target or nearest entity
  field_path?:      str          # exact path inside the source object
  binds?:           {parameter: "field" | "$value" | {"join": [...]} |
                                 {"$active_key": true} | "$derived:<name>"}
  optional?:        bool         # only with downgrade_for naming an absence entry
  downgrade_for?:   str
  rounded_to?:      int          # declared display rounding, tolerance = 0.5*10^-n
```

`fixtures.json` therefore carries an `identity` block (fixture set id, per-case
`session_id`, care command sequence). It is metadata only: the measured cases are unchanged,
verified by hashing the `cases` array before and after the edit.

**What the verifier now enforces.**

1. A reference resolves only inside the case and session it names; a missing case, a
   mismatched session, actor, epoch, tick, engram id, care sequence or entity is `MISSING`,
   and an unresolved non-optional reference fails validation.
2. An event may not mix recordings: every reference's `case_id`/`session_id` must equal the
   event's, and `provenance.fixture_case` / `provenance.session_id` must repeat it.
3. Coverage is by case identity: every fixture case produces exactly one event, and no event
   names an unknown case.
4. Every parameter is backed by the field it declares (`binds`), including composed strings
   (`$join`), active-gate names (`$active_key`) and recomputed claims (`$derived:mask_equal`,
   `$derived:decisions_unchanged`). A number that agrees with some other field of the case is
   no longer accepted for the field it claims.
5. Absent evidence is either a failure or an explicit downgrade: an `optional` reference must
   name an absence entry, and a parameter may not be invented from a reference that did not
   resolve.
6. The packaged in-tree copy of the document
   (`terrarium/art/guides/living-lab/explanation_events.json`, written by
   `harness/package_registry.py`) must be byte-identical to the assembled document, so an
   exported game reads the one registry from inside `res://` and packaging cannot introduce a
   second copy of the claim text.

Regression tests are adversarial in `tests/terrarium/test_living_lab_event_integrity.py`:
swap actor, epoch, session, case, engram, entity, care sequence, decision tick; swap a
probability for another field's value; add a parameter with no declared source; point a
reference at another recording; leave an optional reference undeclared; assert the six
original fixtures still validate.

**Invariant S6 (pinned event, not per-frame assembly).** In L1a the assembler runs only on a
notable tick and the resulting event is pinned for that actor; the frame carries at most one
assembled event per actor. No per-frame assembly for all actors, and no client-side joins.

### 3.2 Evidence classes (persistent, visible on expansion)

| class | means | may be said |
|---|---|---|
| `observed` | a recorded fact | "the world executed WAIT", "an engram was written" |
| `computed` | a faithful arithmetic consequence of recorded facts | "0.4 energy was gained", "distance 3.2" |
| `counterfactual_model_input` | a read-only replay with one input changed | "removing this memory changed the EAT probability to X *in this replay*" — never "it would have" |
| `experimentally_supported` | a named protocol, comparison and limitation | only with the protocol reference and the model/profile it applies to |
| `hypothesis_unknown` | inference not established by the record | "the record does not establish why" |

`evidence_classes` is a list because one card mixes classes: an executed action is observed,
its energy delta is computed, and the mask reason is unknown. The card's chip shows the
**weakest** class present (`hypothesis_unknown` < `counterfactual_model_input` <
`experimentally_supported` < `computed` < `observed`), and a second "partial / not recorded"
state whenever `absence` is non-empty, so a card never looks fully observed while it also says
something is missing.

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
4. Text is rendered from `title_key`/`caption_key` + `parameters` only, using the one `keys`
   registry (in the shipped document, not a copy in the client). No string formatting may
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

Two shapes are distinguished because they cost very different amounts: the **pinned event**
(L1a) and the **receipt ring** (L1b, for browsing older events).

### 5.1 Pinned event (L1a) — one assembled event per actor per notable tick

The frame gains one optional block per actor:

```
MochlingEnvelope.explanation | WorldState.explanation      # additive, omitted when None
```

It holds the §3.1 `ExplanationEvent` assembled at the tick where the notable event fired, from
values already in scope at that moment (row, outcome, gate, body before/after, engram write).
Measured cost: an event is **~700–900 bytes**; one per actor, not one per decision. This avoids
two failure modes a ring cannot avoid: `last_engram_write` and `valid_verb_mask` are
current-tick-only fields, and the frame's `mochling.body` is the current body, not the body at
the event.

### 5.2 Receipt ring (L1b) — bounded history, additive fields only

Only if the player must browse older events. Measured payload first: today's
single-creature frame is **22,796 bytes**, of which the 32-row `learning_plane` is **17,585
bytes** (one row ≈ 568 bytes).

| design | measured / estimated cost | verdict |
|---|---|---|
| add the seven receipt fields to every one of the 32 rows | **+303 B/row → +9,696 B (+43 %)** | rejected |
| standalone receipt **duplicating** tick, proposed/executed, status, source | ≈ 525 B/receipt → **+4,200 B (+19 %)** | rejected: it breaks the L1a frame budget and is redundant |
| standalone receipt with **only** the additive fields, joined to the decision row on `tick` | ≈ 305 B/receipt → **+2,440 B for 8 (+11 %)**, +4,880 B for 16 (+21 %) | **chosen for L1b** |

```
ActionReceipt (additive only; join on tick):
  tick, sim_time, timeline_epoch, actor_id
  body_gate ("exhaustion"|"fatigue_rest"|"family_ceremony"|null)
  outcome_message            # the validator's own reason string
  outcome_deltas             # delta_energy, delta_hunger, reward, nutrition_gained, displacement
  body_before, body_after    # needed because the frame's body is the CURRENT body
  engram_written             # the small last_engram_write summary at that tick
  targets_present            # ids within the decision's relevant range
```

A card older than the ring says **"action receipt no longer retained"** through `absence`
(§3.4). In a 3-actor population frame the primary's plane is also mirrored at top level
(`population_session.py:456`), so a ring is serialised up to 4× — which is another reason the
ring is L1b and the pinned event is L1a.

### 5.3 Care-event identity

Add `care_seq` (monotonic on the habitat), `actor_timeline_epoch`, `neural_action: "none"`,
`memory_written: null`, `entity_kind_at_feed` (`world_food`; a plant kind only when the garden
lands) and `portions_after` (garden only). `care_seq` must **not** be `player_seq`:
`player_seq` resets whenever a new client claims ownership (`server.py:134–135`) and on load
(`population_session.py:522`). The 24-event ring still drops old events; `care_seq` makes the
drop detectable rather than silently renumbering.

### 5.4 Engram scope

Every engram reference is `(actor_id, timeline_epoch, engram_id)`; `recent_engrams` entries
gain `actor_id`, `timeline_epoch`, and `tick` so a presenter cannot conflate banks or read a
later write as the event's write. This is a naming/serialisation change only, no bank logic.

### 5.5 Retrieval influence is not a field

Deliberately not added: whether a retrieved memory changed the choice is only establishable by
L3's replay. Until then the caption says "four memories were retrieved; whether any of them
influenced this choice is not recorded".

### 5.6 History sidecar read path (L1b)

`SpatialHistory.events` is a `deque(maxlen=4096)` with no stable id, and `epoch + tick + kind`
is not unique because `_emit` records one `actor_activity` per actor per tick. Add a monotonic
`history_event_seq` at emit time (`spatial_history.py:242–255`), expose `history_snapshot()`
through the existing read-only command channel (it exists at `population_session.py:334` but
is not in `WorldState` and no client reads it), and never write history into the save.

### 5.7 Family/birth evidence (L2 preparation)

`pairing` and `birth` share the same pending `id` (`population.py:779`, `:979`), and neither
carries `tick` or `timeline_epoch`. A family card must key on `(family_event_id, kind)`; add
`tick` and `timeline_epoch` at record time, plus `alleles_received` (locus → value +
`origin_parent_id`) and `child_engram_count: 0` at birth (all already available in
`genetics.py`/`population.py`).

### 5.8 Plant depletion attribution (garden branch, only if it ships)

Record `(entity_id, actor_id, tick, portions_before, portions_after)` in a bounded world-event
list so "the patch was depleted when A ate; B's later attempt failed" is a recorded fact rather
than a reconstruction.

### 5.9 Runtime bugs the contract exposes (fix in L1a, additive)

1. `SharedWorldRuntime.timeline_epoch` is only set by `PopulationSession`; headless use falls
   back to `getattr(self, 'timeline_epoch', 1)` (`population.py:635`) and `reset_family()` does
   not increment it. Initialise it on the runtime and increment on `reset_family`.
2. `ArchiveMochlingCommand` and `load_world` increment the session epoch without clearing
   history (`population_session.py:524`, `:607`) — hence Invariant S2's "own epoch" rule.

## 6. Fixtures: six real cases, with the caption each licenses

Collected by `artifacts/living-lab-20261102/harness/collect_fixtures.py` against the frozen
`mvp-0.11` checkpoint, seed 42, `flat_debug` profile, CPU. Full rows in `fixtures.json`;
assembled events and their captions in `explanation_events.json`, produced by the reference
assembler `assemble_fixture_events.py` and checked by `verify_events.py` (every `source_ref`
resolves, every number in a caption is a parameter equal to a fixture value, no forbidden
causal phrase, no literal digits in templates).

Placement is recorded in every case: the creature is put near a target so the case exists.
**None of these cases claims the creature found its target autonomously.** An earlier draft of
these captions was wrong in four ways (inherited illustrative numbers, an invented mask reason,
a "boring" case that was actually exploration-sampled, and simulator truth in a caption);
those corrections are part of the record.

### A. Self-meal at close range (mask-selected), tick 3, sim 1.2, actor `mochi-1`

| field | value |
|---|---|
| placement | 0.6 units from `red_berry`; distance at the decision **0.28** |
| proposed verb | `eat` (raw: approach **0.8987**, eat **0.0957**) |
| post-mask | approach **0.0**, eat **0.945** |
| executed | `eat` on `red_berry`, status `success`, source `controller` |
| body | Δenergy **+0.443**, Δhunger **−0.668** |
| engram | `eng_00000000`, cue "red circle", reward **1.90** |

**Licensed caption:** "The brain's raw preference put APPROACH first (0.8987) and EAT low
(0.0957). After the action mask, EAT was 0.945 and APPROACH was 0.0. The world executed EAT on
the red circle at distance 0.28 (EAT is allowed within 1.0 units, so the target was in reach).
Energy +0.443, hunger −0.668, reward 1.9. Engram eng_00000000 was written."
**Not recorded:** why APPROACH was masked — the row stores post-mask probabilities, not the
per-verb mask reason. The caption must not say "because it was at contact".

**Forbidden:** "it wanted to eat", "it chose wisely", "it learned that berries are food",
"because approach was not allowed at contact".

### B. Caretaker hand-feeding, tick 30, sim 12.0, actor `mochi-1`

| field | value |
|---|---|
| care event | `kind=hand_feed`, entity `red_berry`, nutrition **0.45**, `player_seq` 1 (applied seq 1) |
| body | energy **0.0 → 0.45**; hunger **0.975 → 0.30** |
| decision rows | **30 before, 30 after** — unchanged |
| memory | bank unchanged |

**Licensed caption:** "The caretaker fed Rezishae with red_berry. Energy 0.0 to 0.45; hunger 0.975
to 0.3; nutrition 0.45. The decision history did not change (30 rows before and after), so no
neural decision ran, and no memory was written."

**Forbidden:** "it enjoyed being fed", "it asked for food". The energy values are the
previously recorded 0.0 → 0.45, not the illustrative 0.55 → 1.00 that the external brief used.

### C. Exhaustion gate, actor `mochi-2`, tick 126, sim 50.4

| field | value |
|---|---|
| proposal (audit) | `approach` on `red_berry_2` |
| executed (audit) | `wait`, status `physiological_exhaustion`, source `physiology` |
| gate | `exhaustion.active = true`, `ticks = 1`; energy after the step **0.001** |
| engram | none |

**Licensed caption:** "The brain proposed APPROACH on red_berry_2. The body gate exhaustion was
active, so the world executed WAIT instead (source physiology). Energy after the step 0.001. No
memory was written."

**Forbidden:** "it wanted to eat but was too tired". The record holds a proposal and a gate,
not a motive. Note also that reading the top-level frame for this actor returns the primary
actor's state — the event must come from the envelope (`state` key), which the fixture harness
now does.

### D. Raw-vs-mask asymmetry, tick 4, sim 1.6, actor `mochi-1`

A **separate session**, creature placed 0.9 units from `red_berry`; distance at the decision
**0.26**; raw approach 0.8949 → post-mask 0.0; raw eat 0.0997 → post-mask 0.9479; executed
`eat`; an engram **was** written (`eng_00000000`). Its purpose is to show that one row is not
enough: the same decision shape appears at two different distances, and the caption must carry
both probability vectors and the distance.

**Licensed caption:** the same template as A, with these numbers. It is *not* "the same as A
without the memory sentence" — an earlier draft said so and was wrong.

### E. Honest negative, tick 48, sim 19.2, actor `mochi-1`

| field | value |
|---|---|
| placement | starts at (14.0, 14.0); the selected tick is the first decision meeting the rule |
| selection rule | executed verb is the **raw and post-mask argmax** (greedy, unmasked), `exploration_fired` **false**, no target, no engram |
| raw = post-mask | wait **0.5488** (argmax), approach 0.4498, look 0.0013 |
| body | energy 0.0, hunger 1.0, fatigue 0.94 |
| nearest entity | 0.2654 units (a `wandering_mote`) |

**Licensed caption:** "The brain proposed WAIT and the world executed WAIT. WAIT was also the
highest post-mask verb (0.5488); no mask changed the winner and no exploration was drawn. No
target was selected, no memory was written and no body gate fired."
**Not recorded:** what the creature was doing or why; whether retrieved memories influenced the
choice.

**Forbidden:** any motive sentence, and any claim that the creature was "far from everything" —
an entity was 0.27 units away. The earlier draft selected a *different* tick where exploration
had sampled WAIT over a higher-probability RETREAT at contact; that was not a boring case and
the caption would have been false.

### F. Rejected attempt, tick 2, sim 0.8, actor `mochi-1`

| field | value |
|---|---|
| placement | 0.6 units from `yellow_rock`; distance at the decision **0.28** |
| proposed | `eat` on `yellow_rock` (raw eat 0.7266) |
| executed | `wait`; status `rejected_not_edible` |
| cue the creature can see | **yellow square**, size 0.6 |
| engram | `eng_00000000` **was written** (rejection status, reward 0.0, salience 0.306) |

**Licensed caption:** "The brain proposed EAT on the yellow square at distance 0.28. The world
refused it: the validator returned rejected_not_edible. That status is the simulator's own rule
(world truth, not something the creature can see). The refusal itself was recorded as engram
eng_00000000."

**Trap:** the entity is named `yellow_rock` in the simulator and "not edible" is world truth;
the caption names the **cue** and labels the validator's reason as world truth. And the
rejection engram id collides with A's id in a different bank, so the actor must be carried.

## 7. Representative UI examples

One vocabulary, three presentation modes. The text below is exactly what the reference assembler
emits for the fixtures (`explanation_events.json`); nothing else is allowed.

**Ambient (default, rate-limited):** one uniform event mark on the creature (never an
entity-type-specific glyph — an ambient ring on "the edible berry" would leak world truth before
inspection). One line on hover/tap, from `title_key`:

- body gate: "Body gate: WAIT"
- hand-feed: "Caretaker fed Rezishae"
- self-meal: "EAT executed (mask-selected)"
- quiet tick: no mark at all.

**Explain (pinned card, 2–4 lines):** the licensed caption in §6, then:

```
Evidence        Observed + Computed · [question glyph] Not recorded: why APPROACH was masked
Numbers         raw APPROACH 0.8987 → masked 0.0000     (equal weight, same line)
                raw EAT      0.0957 → post-mask 0.9450
                energy +0.443 · hunger −0.668 · reward 1.90
                engram eng_00000000 · cue "red circle"   (neutral archival styling,
                                                          identical for rejections)
Why we know     decision row @ tick 3 · engram write @ tick 3 · entity cue · distance 0.28
Not recorded    why APPROACH was masked; the row keeps post-mask probabilities only
```

The **masked-out top raw verb is always shown next to the selected verb** when the post-mask
probability differs from raw by more than 0.15: hiding it would make "EAT 0.10 → 0.95" look like
learning rather than a contact mask. The raw and post-mask numerals have equal typographic
weight; there is no "hero" number and no growth bar or up-arrow. The engram row is styled
neutrally whether the outcome was a success or a rejection.

**Lab (expert):** the same card expanded: both full probability vectors, the verb mask, the body
before/after, the checkpoint identity and profile, and the exact JSON paths in `source_refs`. No
new claims. `last_mochi_utterance` and `last_caretaker_utterance` are **excluded** from action
explanations: a CHILDES utterance displayed beside an action reads as a stated reason.

**Negative / boring rendering** (a first-class requirement, not an edge case):

```
Nothing notable.
Brain proposed WAIT · world executed WAIT (0.5488, also the raw argmax; no mask, no exploration).
No target · no memory written · no body gate.
Not recorded: what it was doing or why; whether retrieved memories influenced the choice.
[question glyph] Not recorded
```

**Accessibility and i18n:** every string is a `title_key`/`caption_key` + parameters, English
base with Czech keys reserved; evidence is glyph **and** text (never colour-only); the "partial /
not recorded" state is a second chip whenever `absence` is non-empty; cards never cover the
creature or the controls; keyboard navigation and pause work; `reduced_motion` disables
transitions; verbosity is a player preference (`off` / `occasional` / `detailed`), stored per
player, never in creature history.

## 8. Measurable acceptance criteria

| # | criterion | how it is measured |
|---|---|---|
| 1 | **Trajectory invariance** | run A with the assembler+emitter on, run B with a flag that disables emission; compare SHA-256 of the full decision rows, `body_state`, `memory_bank.to_dict()` and every RNG state (`torch`, `random`, habitat, selector, birth). Must be identical. Calling the assembler on every tick must not change any of them. |
| 2 | **Reference integrity** | every emitted event's `source_refs` resolve in the same frame; a deliberately broken ref downgrades to `hypothesis_unknown` (never raises, never invents). `verify_events.py` is the fixture-level guard. |
| 3 | **Actor isolation** | the assembler takes `(actor_id, frame)` and returns that actor's row or `None`; joining `mochi-2` against the top-level primary block is impossible through the API. Fixture C is the regression case, including the envelope's `state` key. |
| 4 | **Honest negatives** | fixtures E and F render as specified; a caption with a non-empty `absence` list must contain no "because" and no motive verb (forbidden-phrase test per evidence class). |
| 5 | **Caption/receipt agreement** | every number in a caption is a parameter that equals the fixture value; templates contain no literal digits; title text is asserted as well as caption text. |
| 6 | **No leakage** | no `ExplanationEvent` field is imported by `mochi/perception`, `mochi/brain`, the reward path or `EngramMemoryBank`; an import-graph test enforces the direction. No entity-type-specific ambient glyphs; no utterances in action cards. |
| 7 | **Contract compatibility** | a 1.4 single-creature frame and a 1.5 population frame both assemble; missing optional fields produce a degraded caption, never a crash. |
| 8 | **Determinism** | assembling the same tick twice yields byte-identical JSON; no wall-clock or RNG in the assembler. |
| 9 | **CPU budget** | measured: card assembly for one tick < 2 ms CPU; 32-row timeline build < 5 ms; no per-frame assembly for all actors. Numbers recorded in the L1a result doc. |
| 10 | **Payload budget** | pinned event ≤ +900 B per actor; if the L1b ring lands, per-receipt ≤ 320 B and the ring bound is tested (oldest receipt drops, card reports absence). |
| 11 | **Boring coverage** | the fixture set contains at least one negative, one rejected, one gate and one caretaker case, each rendered by the Godot presentation test. |
| 12 | **Visual validation** | Gemini's screens: ordinary, unusual, boring; text compared against `explanation_events.json`; keyboard, overlap and colour-independence checks; raw/post-mask numerals equal weight; masked-out top verb shown. |

**Stop conditions** (from the brief, made mechanical): if a caption cannot cite a receipt, omit
or downgrade it; if replay fidelity fails, disable the L3 control; if a feature harms playability
or CPU, reduce automatic display before changing the creature.

## 9. L1a — the first implementation slice (plan)

Scope: **three events only** — exhaustion, hand-feeding, self-eating — pinned per actor, in
ambient and explain modes. No timeline, no biography, no lab expansion, no counterfactuals, no
history browsing (that is L1b's receipt ring).

Deliverables (file-level detail in `docs/L1A-PLAN-20261102.md`):

1. `mochi/terrarium/explanation.py` — pure assembler with the §3.1 dataclasses, the severity
   predicate table, the absence builder, the key registry and `render_key(event)`.
2. Additive receipt fields (§5.1 pinned event; §5.3 care identity; §5.4 engram scope) in
   `session.py`, `population.py`, `cognition.py` (buffers live on `CognitionState`),
   `population_session.py` and `population_persistence.py` (save/load/archive of the pinned
   event), plus `care.py` (`care_seq`, `neural_action`).
3. A read-only transport: the pinned event travels inside the existing frame; no new command and
   no client-side join.
4. Python tests: fixtures A–F as unit fixtures, reference integrity, actor isolation,
   determinism, absence, no-leakage import graph, full-state trajectory invariance, ring-free
   payload budget.
5. Godot `explanation_card.gd` + tests driven by `explanation_events.json` (assembled events, not
   raw telemetry) — Gemini's visuals, Jantar's integration.
6. `docs/L1A-RESULT-20261102.md` with the measured CPU and payload numbers beside the captions.

Exit evidence: the Python suite green with no changed existing expectations; headless Godot
tests green plus the eleven existing validators; a manual run of the three cases with the card
open and text equal to `explanation_events.json`; payload/CPU numbers recorded; **no change** to
`mvp-0.11`, the care profiles, the garden defaults or any reward.

## 10. Visual delegation

`docs/GEMINI-LIVING-LAB-BRIEF-20261102.md` is the contract: Gemini owns concepts, layout,
typography, motion and the three modes' visual language; the data contract above is fixed
and Gemini may not invent fields, derive state, or write claim text.

**What this PR carries, and what it does not.** This PR carries the concept document and the
six boards (`terrarium/art/guides/living-lab/*.png`) as source material, because they are
design evidence for the contract: each board renders one real recorded event, and the
numbers on them are the fixture values. It does **not** carry a runtime implementation. The
~1,500-line Godot card that was developed here is a prototype, not an integrated feature; it
now lives on `visual/living-lab-card-prototype` with its own PR, so a design-and-fixtures PR
is not also a large presentation implementation.

The packaging question the prototype exposes is a real one and is not solved here: the
prototype reads `res://../artifacts/living-lab-20261102/explanation_events.json`, which is
fine for development tests and unsafe to assume for an exported game. A runtime needs a
packaging step that ships the `keys` registry (one authoritative copy) with the build and
resolves it inside the exported resource tree; no second copy of claim text may be embedded
in GDScript.

## 11. Recommendations (provisionally chosen 2026-11-03, awaiting PR review)

These four were the open questions. In conversation on 2026-11-03 Anna chose the option this
document recommended in each case; those choices are recorded below as the **intended scope**
for L1a and L1b. They are *not* approved decisions until this design PR is reviewed: nothing
here has been reviewed as a concrete proposal yet, and no implementation should treat them as
settled. Wording is deliberately "recommended" rather than "decided".

1. **Default verbosity — occasional dismissible marks.** A single uniform glyph appears on the
   creature on notable ticks; the full card only on explicit request. The glyph stays uniform
   across every event kind, so the ambient layer carries "something was recorded here" and
   nothing about the world.
2. **World truth — perceptible view only.** A non-research play card shows what the creature
   could see. `is_edible` and nutrition stay in the research/lab mode; the play surface never
   renders an answer key. This is stricter than "explicit request, clearly labelled" and
   removes the incentive to optimise against labels instead of perception.
3. **History browsing — one pinned event per actor in L1a.** The receipt ring stays deferred to
   L1b; its ageing and volatility questions (a receipt that cites a volatile source is not
   stable) are unsolved, and the pinned event is ~700–900 B per actor.
4. **Garden — rebuilt as a reviewable PR before L1b's plant card.** The original branch had
   drifted 114 commits from `#20`; it now exists as `garden/clean-20261103` (six garden commits
   on `origin/main`, PR #40), so the plant card in L1b can cite a garden summary that is
   actually on `main` once that PR is merged.

If these recommendations are accepted, L1a ships without plant cards and picks up the plant
card only after PR #40 merges.

## 12. Explicitly out of scope

L2 (timeline, biography, album), L3 (`Why?` replay), L4 (experiment worksheet), L5a/b
(social observation/signalling), L6 (steering) are **not** implemented here, and this PR
makes no runtime change. L3–L6 remain the brief's roadmap; L0 only fixes the vocabulary they
must reuse, so that a future steering receipt cannot be worded like an observed event.

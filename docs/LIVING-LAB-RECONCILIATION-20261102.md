# Living Lab brief — claim-by-claim reconciliation against the live repository

Date: 2026-11-02. Repo state reconciled: `main` = `c86119e` (PR #37 merged). Brief reconciled:
`mochlings_holistic_learning_feature_handoff_2026-11-02.md` (untracked in the working copy;
committed into this branch as `docs/LIVING-LAB-BRIEF-20261102.md` for provenance).

Method: every load-bearing claim in the brief was opened in code. "Verified" means I read the
implementation, not a document. Line references are to `main` at `c86119e`.

---

## A. Baseline claims (§0 of the brief)

| brief claim | verdict | evidence |
|---|---|---|
| `mvp-0.11` is the frozen normal controller | verified | `checkpoints/grounding/childes_mvp011_bridge.pt`, `mochi/checkpoints.py`; frozen hash recorded in the garden mission and the binding-study docs |
| `cozy-v2` is the normal family-demo care profile; `cozy-v3` is research-only opt-in | verified | `mochi/terrarium/day_cycle.py:41–61`; `profile_has_energy_exhaustion` at `:156`; freeze pinned by `tests/terrarium/test_care_profile_freeze.py` |
| `cozy-v3` constants frozen | verified | freeze test; `docs/CARE-PROFILE-FREEZE-20261030.md` |
| `LearningPlaneView` exists with a bounded 32-decision history, latest engram, ≤8 consolidation events | **partly verified** | `protocol.py:178–187` defines the view; `session.py:971–990` and `population.py:620–632` enforce the 32-row trim. Consolidation list is trimmed to 8 in `session.py:902` and `population.py:573`, not on `CognitionState`; the brief's "up to eight" should be re-checked against `sleep consolidation` capacity before any UI relies on it |
| the documented `Why?`/counterfactual slice is not implemented | verified | `docs/learning_plane.md:26` describes it; `grep -rn counterfactual mochi/terrarium/` returns nothing |
| per-creature envelopes in population protocol 1.5; inspection, telemetry, family/lineage | verified | `protocol.py:190–220` (`MochlingEnvelope`), `protocol.py:254` (`inspected_actor`), `population.py:789–816` (`family_view`), `population.py:818–843` (`lineage_view`). In a 1.5 frame the per-actor state view is under the envelope's `state` key, not `mochling` |
| preserve 1.4 single-creature compatibility | verified as an active constraint | `protocol.py:10` (`1.4`) and `:14` (`1.5`); `WorldState.to_dict` drops `mochlings` for 1.4 frames (`protocol.py:256–271`); `care` is present in 1.4 frames too (`session.py:1146`) |
| independent controllers and memories in one shared deterministic world | verified | `population.py` (`SharedWorldRuntime`), per-actor `CognitionState` with separate banks |
| explicit player-initiated pairing; no mutation | verified | `population.py:770–787` (pairing/pending birth), `genetics.py:70` ("no mutation") |
| inherited coat/metabolism/recovery loci | verified | `genetics.py:37–39` (`COAT_LOCI`, `NUMERIC_LOCI`) |
| family active cap 3 | verified | `population.py:148` (`FAMILY_CAP = 3`) |
| birth is an authored world mechanic, not learned reproductive intention | verified | `_apply_family_ceremony` path (family source rows), `population.py:501` |
| collection is a reversible offscreen archive with no offscreen life/cognition | verified in intent | `mochi/terrarium/collection.py:18–35` (`archive_reason`, `restore_reason`) state the archive is inert |
| the first founder cannot currently be archived | verified | `collection.py:22` returns "The first founder anchors this habitat and stays here for now" |
| `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md` prohibits inherited/fabricated engrams | verified (document exists and is binding) | file present; consistent with `process_experience` being the only writer, and hand-feed writing none (`care.py:104–156`) |
| hand-feeding is caretaker action, not neural EAT and not a learning event | verified | `care.py:104` docstring; fixtures B (30 decisions before, 30 after) |
| spatial-history sidecar records physical events, not culture/territory/intent | verified | `spatial_history.py:48–62` (`EVENT_KINDS` are physical categories) |
| PR #37 merged with corrected binding claims | verified | `git log`; `docs/BINDING-MODULE-CORRECTION-20261031.md` |
| PR #38 open, docs-only, not an authorised implementation | verified | local branch `design/environment-proposal-20261031` at `1adeff9` |
| PR #34 open, research-only, negative reward interventions | verified | open PR at `b212187` per prior mission record |
| no claim of reliable semantic dialogue, autonomous foraging, social understanding, teaching or consciousness is warranted | accepted as the project's own standing position | not re-measured here; the L0 design relies on it as a constraint, not as a finding |

## B. Claims about telemetry and player surfaces (§2–§5)

| brief claim | verdict | consequence for L0 |
|---|---|---|
| "the client should not rediscover causal truth" | **agreed, and stronger than stated** | the fixtures show that raw preference and executed action can be opposites (fixture A: raw `approach` 0.90 → executed `eat`), so a client reading `mochling.action` alone would caption the wrong thing. L0 therefore mandates an assembler with `source_refs`, not client-side joins |
| `learning_plane.decision_history` alone cannot reconstruct proposed → executed → body-change | **verified and worse than stated** | rows lack `sim_time`, `timeline_epoch`, `actor_id`, `body_gates`, the validator's reason, and the outcome deltas (§5.1). Additionally `body_gates` lives only in `last_step_audits`, cleared each step (`population.py:650` (set); the only assignment back to `None` is `:885` inside `reset_family`, so the audits are **stale, not empty**, between cognitive boundaries) |
| "join authoritative existing sources at the same actor/timeline/tick" | **necessary but not sufficient** | the population frame's top-level `mochling`/`learning_plane`/`debug_telemetry` are the PRIMARY actor's only (`protocol.py:222–251`); joining another actor's audit against them yields a wrong-actor caption — demonstrated while collecting fixture C |
| "add additive read-side receipt fields with tests" | **agreed; this is the whole of L0's telemetry ask** | §5 of the L0 doc lists 8 additive fields/sets, all computed in the same scope as the existing rows |
| "never fill a missing causal link by guessing" | agreed, made mechanical | the `absence` list and the `hypothesis_unknown` downgrade (§3.4–3.5) |
| evidence vocabulary (observed / computed / counterfactual / experimentally supported / hypothesis) | adopted nearly verbatim | §3.2; `counterfactual_model_input` is reserved for L3 and is not emittable in L1a |
| explicit agents ("brain proposed", "world executed", "body prevented", "caretaker supplied", "simulator scheduled") | adopted | §3.3; `execution_source` already distinguishes `controller`/`physiology`/`family` (`population.py:501`), so the mapping exists |
| seven worked examples (§2 of the brief) | **four re-collected with real data** | exhaustion (C), caretaker feeding (B), self-meal (A), boring evidence (E), plus rejected attempt (F) and mask asymmetry (D). The brief's examples are illustrative; the fixtures are authoritative |
| "do not pass explanation labels into controller inputs/memory/reward" | adopted as invariant S3 | enforced by an import-graph test in L1a |
| blinded player evaluations must stay unaffected | adopted | inspect-mode world truth is explicitly requested and labelled; never on by default (decision for Anna, L0 §11.2) |

## C. Claims about future features (§5–§8)

| brief claim | verdict | consequence |
|---|---|---|
| L3 needs an immutable recorded snapshot of model inputs | **not yet possible** | the runtime keeps `last_step_audits` (one step) with `model_inputs` (`population.py:633–650`), but nothing is pinned; L3 requires an explicit snapshot structure. Out of scope here, but the contract's `counterfactual_model_input` class and `provenance.intervention_id` are reserved now |
| steering must separate caretaker/environment/input/activation/parameter changes | adopted as vocabulary only | no runtime work; the taxonomy is recorded in L0 §12 so a future receipt cannot masquerade as an observed event |
| social observation can start without mechanism changes | plausible but unverified | the peer representation exists (`peer_entity_view`, population peer targets), but no matched-control harness has been built. L5a is not in this PR |
| "do not implement social mechanisms or steering prematurely" | adopted | nothing implemented |

## D. Things the brief missed that matter for the design

1. **The decision-row ring is per actor and 32 entries.** A card for an event older than 32
   decisions must state "history no longer retained"; this is not a cosmetic edge case, it is
   the default state of a long session.
2. **`outcome.message` already exists on the outcome object** and carries the validator's own
   human-readable reason (`ActionOutcome.message`, used by `care.py:118`). The brief asks not
   to re-derive "too far" vs "not edible"; the fix is one added field, not new logic.
3. **Engram ids are per-bank** (`memory/bank.py:56`), so `eng_00000000` exists in every
   session's first bank. The brief warns about this; the fixtures prove it (A and F share the
   id across two sessions).
4. **`timeline_epoch` exists in frames and in audits** (`population.py:629`), but not in
   decision rows, so a presenter cannot tell whether a row predates a reset without extra
   bookkeeping.
5. **`action_event_seq` already provides a per-actor monotonic counter** (`cognition.py:60`,
   serialised at `persistence.py:182`), which is a better event anchor than tick alone when a
   tick can produce more than one event (e.g. care + decision).
6. **`history_snapshot()` exists but is not carried by `WorldState` and is not read by any
   client** (`population_session.py:334`). The brief treats world history as a player surface
   today; it is a sidecar contract, not a live surface. L1b needs an additive read path.
7. **The garden branch (paused) adds `EntityView.plant` and `WorldState.garden`**, including
   `organism_can_perceive_ripeness`. Plant cards must respect that flag exactly like the
   renderer; L1a is designed to work with or without the garden present.

## E. Corrections to the brief's own framing

1. It presents the *"Why?"* panel as if only documentation were missing. In fact the receipts
   needed for even a **factual** caption (mask reason, gate provenance, validator reason) are
   absent, so a "Why?" control cannot be honest until §5.1–5.2 land. Order is L0 → L1a →
   L1b, then L3.
2. It suggests a uniform "universal contextual inspector". Two of its surfaces (world history,
   peer encounter) have no live source; a uniform inspector today would have to invent them.
   L0 therefore defines the inspector **per surface** and marks the missing ones as planned.
3. Its fixture examples are written as if the creature's preference were the executed action
   (example 4, "real self-meal"). The measured case is mask-selected: raw eat 0.10, post-mask
   0.945. The design must make that distinction structural, not stylistic.

## F. Reconciliation verdict

The brief is usable as a roadmap with three corrections (missing receipts, per-surface
availability, raw-vs-mask) and one ordering constraint (L0 before any player-facing
explanation). Nothing in it requires a controller change, a reward change, a training run or
a gameplay default change. The L0 contract in `docs/LIVING-LAB-L0-20261102.md` is written to
be implementable in L1a without any of the future features.

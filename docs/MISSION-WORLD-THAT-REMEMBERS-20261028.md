# Mission report — A World That Remembers (2026-10-28)

**Scope:** ecology, experience and autonomous learning, with the controller frozen at `mvp-0.11` and
no fabricated engrams, no forced `eat`, no memory or reward injection, no privileged food information,
and no new default gameplay behaviour. Every study below has a protocol committed before its run.
**Branch:** `research/newborn-first-meal-20261027`, PR #23 (unmerged).

---

## 1. What PR #23 still needs before merging

**Code and tests.** Nothing outstanding. Full suite: **836 passed, 4 xfailed** (261 s) on the current
head. The runtime additions are opt-in and off by default: `starter_food` (historical E1 alias),
`birth_scenario` (named research arms), `record_history` (sidecar recorder); the saved-scenario fields
are backward compatible and the per-entity `regrows` flag defaults to True, both pinned by tests.

**Independent review.** Done and triaged in `docs/PR23-INDEPENDENT-REVIEW-20261028.md`. GLM-5.3 read a
16-file bundle (documents + harnesses + tests) in two passes, protocol first. Fifteen findings were
checked against the files: twelve fixed, two rejected, three recorded as limitations. The important
ones were **claim drift, not arithmetic** — the pilot's "Established" list still carried the mask
explanation its own amendment had withdrawn; "the verb token is necessary" was not isolated by its
arm; E1 said exploration fired 10/10 and 5/10 in the same section; "empty memory bank" described a
bank that by then held a failed-`push` engram; arm B had 7 contact opportunities, not zero; and E1's
opportunity-adjusted numbers had no shipped provenance (the harness now emits them, reproducing 1,005 /
105 / 145 and both contest definitions).

**Factual corrections.** All `cozy-v1` references inside the E1 documents were wrong: every trace
records `cozy-v2`, and both documents were corrected, with a transparency note. Raw-vs-post-mask `eat`
was re-audited against the traces: the pilot's meals are preference-driven (raw 0.969), E1's are
mask-driven (raw 0.0003 → post-mask 0.3539).

**What still blocks merge.** Only Anna's review. Two things she should look at deliberately: (i) the
pilot's headline survives but its *explanation* does not — the mask did not produce the meal, it
renormalised a 0.969 preference; (ii) "one authored berry" was not one berry, because regrowth at the
origin turns it into a standing patch. Both are in the documents, and E1b now supplies the cleaner
contrast.

## 2. What stable traces do Mochlings leave in the environment?

**Measured** (six seeds × 600 decisions, recorder on, no caretaker commands): 249 genuine meals in 21
cells; two cells (`[3,12]`, `[5,12]`) are top-5 in all six seeds; 15 of 21 meal cells used by two or
more distinct eaters; split-half top-5 agreement for meals has median Jaccard 1.00 (range 0.17–1.0).

**The mechanism is supply geometry, not memory.** Food arrives as a *new entity id at a fixed
coordinate* (`red_berry_3` at (5.0, 12.2)) and no subject id ever appears in two cells, so arrivals are
spawns, not food carried between places. Because `regrow_at_origin` places the replacement where the
meal happened, any eaten point becomes a permanent supply: arrivals and meals coincide cell-for-cell
(seed 81: 23/5/3 arrivals vs 22/5/3 meals). 201 of 249 meals happened at cells with no initial food, and
**no meal ever happened at a cell that never had supply**.

**What the traces are.** Six separate recordable categories — actor activity, resource use, resource
availability, object movement, caretaker activity, family events — each saying where, when and to whom,
never why. The child ate in exactly one cell in one seed, so "shared hotspot" describes the founders,
not a social arrangement.

## 3. Can we represent those traces for rendering without changing behaviour?

**Yes, and it is verified.**

- `mochi/terrarium/spatial_history.py` observes once per cognition boundary, reads only the audit the
  runtime already produced, holds no RNG and never writes back. Eleven tests pin: off by default;
  identical decisions (tick, proposed and executed verb, target, status, raw and post-mask
  probabilities, energy) with recording on and off; identical Python and Torch RNG state; byte-identical
  output from the same events; a bounded ring (`dropped == total − retained`); grid bounded by 36×14;
  timeline-epoch separation with window summarisation; and that the game save carries no recorder.
- The renderer-facing contract is `history_snapshot()` (`mochi-spatial-history-v1`), and the document
  now carries a **real captured example**, not a sketch. A renderer can distinguish routes,
  regrowth places, gathering places, object accumulation and caretaker-shaped places from the data
  alone; none of those asserts a role, territory or tradition, and the simulation never reads them back.
- Attachment is CLI-opt-in (`--record-history`), writing a sidecar JSON at shutdown; a failed dump
  never breaks shutdown. No save-schema growth: aggregate rows plus events, not a new saved state.
- **No gameplay advantage**: history is not consulted by any decision path. Making places respond to
  history is a separate versioned mechanic, explicitly out of scope here.

Limits: the recorder attributes entity changes to the boundary whose executed actions caused them; an
earlier version attributed them to the later boundary and recorded zero meals in every seed (fixed and
pinned by a test).

## 4. Does a genuine first meal improve later behaviour when environmental support is removed?

**Partly — and not enough to call it learning.**

- **8/8 seeds**: a newborn born beside one rooted berry eats it, controller-sourced and nutritionally
  real, at tick 25–38. **Every one of those meals is mask-selected** (raw `eat` 0.0009–0.1764): the
  contact rule removed `approach` and `eat` won among five near-zero residuals. The positive engram is
  retrieved on the next decision in 8/8 seeds.
- Unsupported meal counts rise over the no-food arm in **8/8** seeds; the opportunity-adjusted rate
  rises in **4/8** (86, 87, 88, 89). In seeds 83–85 the no-food arm's *rate* is higher (0.75 vs 0.165;
  0.787 vs 0.442; 0.75 vs 0.138) on denominators of 32/47/4 rows; seed 82 cannot be compared at all
  because that arm's child came within 0.25 m of no food in 1,200 decisions.
- Read-only counterfactual, 1,109 later `eat` decisions: flipping **only** the numeric reward of the
  retrieved eat engrams moves the decision by more than 0.01 in **1,106** rows (median |Δ| 0.948,
  lowering `eat` in 802 and raising it in 307). Replay fidelity is verified against the recorded live
  probabilities.

**The preregistered rule returns "acquired skill" (all four components met). This report refuses the
word**, on grounds stated in the document: the arms diverge at tick 23 because the berry is under the
child at birth, so every later number compares two trajectories rather than one trajectory with and
without a meal; the rate comparison rests on small, differently-composed denominators; all eight meals
are the weak kind; and cue "transfer" counts meals on the ambient herb that the no-food arm also eats.

Renewable support does not help either: arm R beats arm O on raw meals in only **3/8** seeds.

**Environmental facilitation / episodic influence / acquired skill / generalisation, separated:**
facilitation *not supported*; episodic influence *supported by rule in 4/8, consistent with the
counterfactual, not isolated from trajectory divergence*; acquired skill *refused*; generalisation
*beyond "another cue was also eaten" not tested*.

## 5. What is the smallest evidence-based next step?

**One arm, one seed set, no training.** Add arm **X** to the existing E1b geometry: a rooted
**inedible** object at the birth spot, same radius, same slot position. The newborn's first decisions
are then contact-masked identically to arm O, but no meal and no positive engram can occur. If arm O's
later rate still exceeds arm X's, the effect sits in the meal's memory; if it collapses to X's level,
the E1b "episodic influence" reading is withdrawn and the effect was the diverged trajectory. Seeds
82–89, 1,200 decisions, same preregistered rule, declared before the run. This is cheaper than any new
mechanic and decides the one thing the current design cannot.

Secondary, if wanted: a recorder-side query to test whether any meal is preceded by an active
`approach` to a remembered cell (the ecology run already records routes and per-cell activity), and an
arm **Y** that closes the founders' access to the nest patch for the first 300 decisions to test
whether the newborn's nest-cell meals depend on the founders' earlier meals.

---

## What was not done, and why

- No training, no checkpoint promotion, no controller change; the Google sleep/memory paper remains
  unidentified and nothing from it was implemented.
- No visual garden system; no place that responds to history; no new default gameplay behaviour.
- No ecology telemetry was mixed into the feeding experiment: the recorder runs in its own sessions,
  and the E1b runs used the existing decision-row instrumentation.
- The human playtest still has not happened. The Godot smoke test drove real UI input but is not a
  playtest, and no part of this report claims otherwise.

## Artefacts

| what | where |
| --- | --- |
| review triage | `docs/PR23-INDEPENDENT-REVIEW-20261028.md` |
| spatial history design + ecology result | `docs/SPATIAL-HISTORY-20261028.md`, `artifacts/spatial-history-20261028/{ecology.json,runs/}` |
| E1b protocol / result | `docs/FIRST-MEAL-CONTRAST-PROTOCOL-20261028.md`, `docs/FIRST-MEAL-CONTRAST-20261028.md`, `artifacts/first-meal-contrast-20261028/{contrast.json,traces/}` |
| histories meet | `docs/TWO-HISTORIES-20261028.md` |
| E1 result | `docs/NEWBORN-STARTER-FOOD-20261028.md`, `artifacts/newborn-starter-food-20261028/{starter.json,traces/}` |

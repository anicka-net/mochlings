# Overnight handoff — "Let the Mochlings Live", 2026-10-28 → 2026-10-29

Eight questions, answered with what was done, what was measured and what was not. Nothing was
merged; every merge stays with Anna.

> **Postscript, 2026-10-29 (integration).** Anna then authorised the merge. The stack went in as
> #24 (`4b59a49`), #25 (`10a1980`) and #23 (`2ef70e1`), followed by #26 (`7f21a87`) and #28
> (`d5905e2`); #29 and #27 followed. Two documentation corrections were made before merging: the
> ecology explanation in the Gemini handoff (supply geometry and regrowth-at-origin, not transport)
> and the tick timing in both the renderer spec and the handoff (0.4 s of simulated time at any
> speed). The merged `main` was re-verified: 873 passed / 4 xfailed, and the real-client smoke
> passed on the exact documented command. Short instructions now live in
> [PLAYING-TODAY-20261029.md](PLAYING-TODAY-20261029.md).

---

## 1. Merge readiness — is the stack ready for a human decision, and is CI green?

**READY FOR HUMAN MERGE DECISION, in order #24 → #25 → #23.** Re-verified tonight after a fresh
fetch:

| PR | branch | head | files | base | CI |
| --- | --- | --- | --- | --- | --- |
| #24 birth scenarios + regrows | `feat/birth-scenario` | `387aa17` | 8 | `main` | green |
| #25 spatial-history recorder | `feat/spatial-history` | `172a874` | 25 | `feat/birth-scenario` | green |
| #23 research evidence | `research/newborn-first-meal-20261027` | `f888958` | 113 | `feat/spatial-history` | green |

- **No new substantive reviews or blocking comments** appeared on any of the three (zero human
  reviews, zero non-bot comments; only the CI bot's own result comments).
- **#23 contains no runtime change**: `git diff --name-only feat/spatial-history...origin/research/…`
  contains no `mochi/`, `terrarium/` or `scripts/` path.
- **Protocol chronology preserved**: each protocol file was added before its result file and the
  author dates survived the rebases — E1 protocol 11:02 → result 11:40, E1b protocol 13:46 → result
  15:20, pilot protocol 23:01 → feasibility 23:45. The later amendments (the cozy-v1→cozy-v2 line
  correction, the patch-cap limitation) are documented as amendments, not rewrites.
- The old E1/E1b results were **not** recomputed with the corrected replenishment code and are not
  presented as new. Their runtime provenance is stated in the documents.

New work is on separate branches, deliberately not mixed into the stack:

| PR | branch | what | state |
| --- | --- | --- | --- |
| #26 | `fix/family-demo-default-creatures` | `--family-demo` implies its two founders instead of erroring | green, 2 files |
| #27 | `research/arm-x-prime-20261028` | X′ study (protocol, harness, traces, result) | draft, green, stacked on #24 |
| #28 | `artefact/spatial-history-viewer` | read-only diagnostic viewer + Gemini handoff | green, main-based |
| #29 | `docs/playtest-kit` | playtest kit, playability record, this handoff | main-based |

## 2. Playability — can a human launch the normal game and start playing without research docs?

**Yes, with one trap fixed and two wordings recorded.**

- The real Godot client was driven against the real headless backend with no research flags:
  `passed: true`, exit 0, zero script errors. Two founders selectable; pairing through the Pair
  button; birth at tick 27 (`E=0.550 H=0.750 F=0.150 mem=0.0`); selection; pause held the tick;
  resume advanced; hand-feed; save; load; reset; inspector figures equal the backend's; pointer and
  camera remained usable after UI interaction; telemetry across three epochs with no duplicate
  `(epoch, tick)` keys.
- **Real bug found and fixed (#26)**: `python -m mochi.terrarium.cli --family-demo` — the family
  scenario — exited with `error: --family-demo requires --creatures 2`. That was the first command a
  new player would type. The flag now implies two founders; an explicit `--creatures 1` or `3` is
  still refused. Verified by launching the command under a virtual display: "Founders: 2",
  checkpoint `mvp-0.11` verified, client connected.
- **What actual UI problems remain**: two *wording* issues, recorded rather than changed, because
  fixing them is a UI decision and this mission forbade redesigning the UI —
  (a) the tick/model/pointer status line is deliberately hidden in normal play
  (`ui_controller.gd`), so the kit does not tell a player to read it; (b) "Hunger 8 %" is a
  percentage where a high number means hungry, which a first-time player can misread. Also worth
  knowing: the right-hand shelf icons only name themselves on hover, so the kit says so explicitly.
- Six screenshots were inspected: nothing clipped, overlapping or off-screen.
- **This is not a human playtest.** The observation sheet is unanswered.

## 3. World history — what read-only diagnostic visualisation was produced, and where are its real captures?

`PR #28` (`artefact/spatial-history-viewer`): `artifacts/spatial-history-viewer-20261028/`.

- `harness/spatial_viewer.py` turns a recorder capture into one self-contained HTML/SVG page, with a
  separate switchable layer for each recorded category: creature activity, repeated travel, food
  **appeared**, food **eaten**, object arrivals/departures, caretaker actions, shared cells, and
  unresolved attribution. Every mark carries a tooltip naming the field and value; the header's
  seed, epoch, tick range and dropped count are read from the capture.
- Two real captures with genuinely different patterns: **seed 83** (family window: pairing, birth,
  one hand-feed, one spawned toy, 20 meals in one cell) and **seed 85** (400 decisions, no
  caretaker, ten active cells in a chain, 31 meals along it). Both are real recorder output, not
  sample data.
- `harness/selftest.py` passes: mark counts equal the field rows for every layer, empty fields draw
  nothing, provenance comes from the capture, and the source contains no mutation route.
- **Ambiguity**: the `?` mark (two or more successful eaters → `actor_id: null`) and `!` (unattributed
  disappearance) are covered by a hand-built fixture labelled a rendering test, because **no real
  capture contains an ambiguous event** — two captured windows plus five further three-creature
  windows (≈6,500 events, ≈250 meals) were recorded looking for one. That absence is itself a
  finding: in these worlds every recorded meal had exactly one successful eater at its boundary.

## 4. Gemini — is there a clear, tested data contract for visualising the traces?

Yes. `docs/GEMINI-HANDOFF-20261028.md` (in #28), backed by `docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md`
(in #25) and a working reference implementation that the self-test holds to the data.

It covers: the two input shapes with a literal example and the two real capture files; coordinates,
cells and ticks (a tick is a decision, not a duration); the per-category semantics with a
"must not be used for" column; the supply-vs-consumption distinction as a hard rule; window/epoch
resets and bounded histories (`events_dropped` must be visible); the patterns actually present in the
captures (concentrated activity, meals away from initial food, 15 of 21 consumption cells shared,
occupancy shifting toward the nest with food); and the assumptions a renderer must not make —
no garden, territory, tradition, teaching, preference or remembered place, no body-state claims, no
caretaker feed drawn as the creature's meal, and no gameplay advantage attached to any visual state.

## 5. Autonomous feeding — did newborns perceive, approach and consume food that began beyond eating range?

**Yes — in 8/8 worlds, and the honest caveats matter more than the count.**

X′ (PR #27), protocol committed before the preflight, seeds 141–148, 600 decisions, no caretaker
action, frozen controller:

- Preflight passed on all eight seeds before any outcome was looked at: the berry is a real 0.40
  food, 1.60 m away (eat reach 1.4 m), perceived at distance-slot rank 7, topologically reachable,
  no obstacle on the segment, no founder in reach, no founder ate it first.
- Tick 23: 1.60 m, proposes and **executes `approach`** (raw probability 0.9909, not masked). Five
  approaches close the gap to 0.24 m; tick 28: `eat`, success, 0.40 nutrition.
- **The approach is preference-driven; the bite is mask-selected** (raw `eat` 0.0060 → post-mask
  0.8053 once `approach` is masked at contact). Two different sentences; both recorded.
- **The caveat**: the child's early decisions are byte-identical across the eight seeds (two distinct
  sequences), and four seed pairs share identical founder streams. This is one behavioural solution
  realised in eight worlds, **not eight independent behavioural draws**. The document says so.
- Arm N′ (no authored food): 3/8 seeds with any meal, 29 meals; X′: 8/8, 153 meals. That difference
  is **not skill** — it follows from one meal's nutrition, the trajectory change and a positive
  engram, which this design cannot apportion.

## 6. Memory — what can be said about later memory dependence without pretending it is a learned skill?

- **Supported (input→output)**: 232 captured X′ child eat decisions that retrieved a positive eating
  engram were replayed read-only. The `own` replay reproduces recorded probabilities to 5 × 10⁻⁵;
  flipping **only** the numeric reward field lowers `eat` in **223/232** rows, median |Δ| **0.813**.
  This is a replay, not a lesion: the organism was never touched.
- This joins the earlier matched counterfactual (reward field load-bearing, status label inert) and
  E1b's behavioural layer (more meals by count in 8/8 seeds, opportunity-adjusted in 4/8).
- **Not established**: acquired competence. There is no trajectory-matched arm, no measure of
  improved search, and X′ has *fewer* contact opportunities than its control (1,418 vs 1,694) yet
  more meals — a conversion effect, not a search effect. The missing control is the same nutrition
  delivered without the child's own `eat` action (a caretaker feed, excluded by design here).

## 7. Surprises — what happened that was not deliberately scripted?

1. **The approach problem is solved deterministically.** Not "eight newborns learned": the same
   frozen controller produces the same five-decision approach in every world, to six decimals. The
   interesting fact is architectural, not developmental.
2. **The child's first decision happens during the paused preparation phase.** Its first `approach`
   is at tick 23 while the world is stepped by the player (pause/step), which is why the running
   stream alone looks like the child starts already at 0.96 m. The analysis now includes those rows;
   excluding them would have hidden the answer.
3. **A real launch trap** in the first command a new player types (`--family-demo` demanding
   `--creatures 2`) — found by running the documented quickstart rather than trusting the smoke
   harness, which always passed the flag explicitly.
4. **No ambiguous meal exists in ≈8,400 recorded events.** The recorder has an ambiguity path that
   has never fired in a real capture; the viewer's `?` mark therefore rests on a labelled fixture.
5. **The status line is hidden in normal play.** The smoke harness reads it programmatically, so its
   "statusbar" evidence is not player-visible evidence. The kit says so.
6. **Hunger is displayed as a percentage where high means hungry** — a plausible first-play misread.

## 8. One next decision — what should the project owner decide next?

**Merge #24 → #25 → #23, then #26, #28, #29 (and #27 as research, or leave it draft).** That is the
decision that unblocks the playtest: the kit is written against the merged build, and the fix in #26
is the difference between a one-line launch and an error message.

If a research decision is wanted instead, the cheapest decisive next experiment is not another X′
seed sweep: it is the **trajectory/nutrition-matched control** named in §6 — same early energy
without the child's own eat action — which is the only arm that would separate "the engram steers
the next decision" from "a fuller body wanders differently". It needs a design decision (a
caretaker-delivered equivalent is excluded by X′'s own protocol), not more runs of the same thing.

And the playtest itself: it is the only remaining measurement of question 2.

---

## What was deliberately not done

- No merges, no force-push of `main`, no controller or checkpoint change, no training, no tuning.
- No fabricated memories, rewards, movement or feeding; no privileged information to a learned
  controller; no new default gameplay.
- No re-running of E1/E1b under the corrected replenishment code; their documents now state the
  limitation and that the runs predate the fix.
- No arm X (the inedible-object arm) implementation or run — deferred by Anna.
- No sleep/memory work — the paper is unidentified.
- No second experimental campaign; X′ ran exactly 16 runs on the declared seeds, once each, with no
  re-runs, no seed replacement and no distance tuning.

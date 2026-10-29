# Gemini handoff — visualising the traces creatures leave (2026-10-28)

One integration document for the visual layer. It says what the data is, where real examples
live, how to read it, what patterns are actually in it, and which assumptions must not be made.
The full field-by-field contract for the event stream is `docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md`
(in the recorder PR); this document is self-contained for the aggregation-level work and points
there for per-event detail.

## 1. Input: two shapes, both JSON

**(a) Snapshot** — what a diagnostic tool should read:

```json
{
  "schema": "mochi-spatial-history-v1",
  "grid": {"cell": 1.0},
  "window": {"epoch": 1, "seed": 83, "first_tick": 1, "last_tick": 204,
             "events_recorded": 633, "events_retained": 633, "events_dropped": 0,
             "max_events": 4096, "bounded": true, "previous_windows": []},
  "categories": {
    "actor_activity":        {"cells": [{"cell": [3,12], "centre": [3.5,12.5],
                                         "count": 54, "distinct_actors": 3}], "description": "..."},
    "resource_availability": {"cells": [...]},
    "resource_use":          {"cells": [...], "nutrition_consumed": 8.6},
    "object_history":        {"arrived": [...], "departed": [...]},
    "caretaker_activity":    {"cells": [...]},
    "family":                {"cells": [...]}
  },
  "routes":   [{"from_cell": [2,12], "to_cell": [3,12], "count": 6}],
  "gathering":[{"cell": [3,12], "centre": [3.5,12.5], "distinct_actors": 3,
                "actors": ["mochi-1","mochi-2","mochi-3"], "actor_decisions": 54}],
  "events":   [ ... ≤ 4096 event objects, oldest first ... ]
}
```

**(b) Sidecar** — what the runtime writes at shutdown (`logs/history/history-seed{seed}-epoch{n}.json`):
the same identity fields plus a flat `aggregate` row per cell (`cell`, `actors`, all counters
including `actor_still` and `nutrition_consumed`) and `routes` with single traversals included.

Real examples checked in with this handoff:

| file | pattern |
| --- | --- |
| `artifacts/spatial-history-viewer-20261028/captures/seed83-family.json.gz` | family window: pairing, birth, one hand-feed, one spawned toy, 150 decisions, 4 active cells |
| `artifacts/spatial-history-viewer-20261028/captures/seed85-long.json.gz` | no caretaker: 400 decisions, 10 active cells in a chain x≈2–11 m, 31 meals spread along it |

Both were recorded by the real recorder from real worlds; neither is invented sample data.

## 2. Coordinates, cells and time

- **Metres, seconds.** Positions are `{"x": float, "y": float}` in world coordinates on a layered
  side-view habitat, so content occupies a horizontal band. Preserve the aspect ratio; do not
  rescale x and y independently.
- **Cell:** `cell = (floor(x / 1.0), floor(y / 1.0))`; the centre is `(cell[0]+0.5, cell[1]+0.5)`.
  1.0 m is the recorder's default and is declared in `grid.cell`.
- **Tick:** one cognition boundary, i.e. one decision. The default cognition interval is **0.4 s of
  simulated time**, so consecutive ticks are always 0.4 simulated seconds apart; the speed setting
  changes only how fast simulated time passes per wall second, never the interval between decisions
  (at 1× a decision arrives about every 0.4 s of wall time, at 2× about every 0.2 s, at 4× about
  every 0.1 s).
- **Tick ≠ time.** A tick is a decision, not a timestamp and not an elapsed duration: `sim_time`
  stops while the world is paused, advances one interval per **Step**, and can lag wall time when
  cognition overruns its frame budget. Never render a tick as milliseconds, as wall-clock, or as a
  freely chosen duration — at most, label it as “one decision ≈ 0.4 s simulated”.
- **Window/epoch:** one continuous world. A reset or a save-load advances the epoch; the aggregate
  clears and the old window becomes a summary in `window.previous_windows` (≤ 8, spans and counts
  only, no events). Archiving or restoring a creature does **not** advance the epoch.

## 3. Semantics — every category is a separate question

| category | the question it answers | the question it must not be used for |
| --- | --- | --- |
| `actor_activity` | where bodies were, how often, how many distinct creatures | "favourite place", preference |
| `routes` | how often a body changed from one cell to a neighbour | a path-planning plan, a habit |
| `resource_availability` | food *appeared* here (spawn or regrowth) | food was eaten here |
| `resource_use` | food *was eaten* here, with the nutrition actually gained | who chose to eat, or that the creature liked it |
| `object_history` | objects arrived or left here (moved, deposited, removed) | a creature's intent to move them |
| `caretaker_activity` | a human hand acted here | the creature's own action |
| `family` | pairing/birth/departure happened here | parenting, teaching |
| `gathering` | ≥ 2 distinct creatures and ≥ 5 decisions in one cell | social grouping, a meeting |

**Supply vs consumption** is the pair most likely to be merged by accident. Draw them separately:
one hollow/dashed mark for appearance, one filled mark for a meal, and let a reader switch each
layer on its own. `nutrition_consumed` is a per-window total of nutrition *gained by creatures*, not
of food removed for other reasons.

**Attribution and ambiguity.** A meal names a creature only when exactly one creature's executed
`eat` succeeded and gained nutrition. Two or more such eaters produce `ambiguous: true`,
`actor_id: null`, `candidate_actors: [...]` — show that it is unresolved. A disappearance with no
successful eat is `object_movement` with `cause: "unattributed"`. A `resource_use` with
`source: "caretaker"` is a human hand-feed.

## 4. Timeline resets and incomplete histories

- Aggregate counters are complete for their window; the event ring is **bounded** (4096). If
  `events_dropped > 0`, the map covers the retained events only and must say so. Neither example
  capture dropped anything.
- `previous_windows` are summaries; there is no event detail behind them, and a renderer must not
  draw across an epoch boundary as if it were continuous.
- The sidecar is written once at shutdown. A visualisation is a reading of a file, not a live feed.
- An empty window (`first_tick: null`) is legitimate (nothing happened yet).

## 5. Patterns that are actually in the data, and what they could inform

These are observations from the checked-in captures and the six-seed ecology window
(`docs/SPATIAL-HISTORY-20261028.md` §7), not general laws:

- Activity concentrates: a handful of cells hold most decisions, and the same cells recur across
  seeds. *Could inform:* where the ground looks worn, where props sit.
- Meal cells and availability cells often differ: 201 of 249 measured meals happened at cells that
  held no initial food entity. The mechanism is supply geometry, not transport: per-cell
  `resource_availability` and `resource_use` counts coincide almost exactly, food arrives as a
  **new entity at a fixed spawn coordinate** (no subject id ever appears in two different cells, so
  nothing was carried across a cell boundary), and the habitat's `regrow_at_origin` rule refills an
  eaten point in place. Meals at “new” cells are therefore cells the habitat kept re-spawning into,
  and 0 of 249 meals happened at a cell with neither initial food nor any regrowth event. Nothing
  in the data shows deliberate food transport, storing, planting, or choosing a place from memory.
  *Could inform:* feeding points drawn as places the world keeps refilling, not as larders a
  creature built.
- 15 of 21 consumption cells were used by more than one creature. *Could inform:* shared feeding
  areas as a visual motif, without claiming a social meaning.
- Occupancy shifted toward the nest when an authored berry was present (7/10 seeds). *Could inform:*
  a calmer, more centred scene when food is nearby.

## 6. Assumptions the renderer must not make

- No "garden", "farm", "crop", "territory", "home range", "tradition", "culture", "teaching",
  "ritual". No field measures any of them, and repetition in space is not evidence of intent.
- No preference claim from clustering: preference requires a contrast experiment (E1b, X′), not a
  hotspot.
- No "the creature remembers this place": the decision path never reads this data, and no study has
  measured returning to a remembered food location.
- No "healthy / thriving / self-sufficient": body state is not in this data at all.
- No caretaker feed drawn as the creature's own meal.
- No new gameplay advantage, reward, spawn rule or navigation consequence attached to the visual
  state. History is passive; a renderer that changes the world is a different project.

## 7. A working reference implementation

`artifacts/spatial-history-viewer-20261028/harness/spatial_viewer.py` renders a snapshot to a
self-contained HTML/SVG map with one layer per category, `<title>` tooltips naming each mark's
field, the provenance header, and `?`/`!` ambiguity marks. `selftest.py` asserts the mark counts
against the fields, so the drawing cannot drift away from the data.

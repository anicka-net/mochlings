# Renderer contract — `mochi-spatial-history-v1` (2026-10-28)

A specification for whoever builds the visual layer (Gemini's brief). It describes the data
that exists, what may not be drawn from it, and the visual vocabulary that is traceable to a
field. It does **not** specify an implementation, and nothing here changes the runtime.

Companion: `docs/SPATIAL-HISTORY-20261028.md` (design + measured ecology),
`docs/PR24-25-RUNTIME-REVIEW-20261028.md` (the code review that shaped it).

---

## 1. What the data is

A passive record of **physical events in one world**: where bodies went, where food was eaten,
where food appeared, where objects moved, where a caretaker acted, where a family event happened.
It is written by the simulation, never read by it, and never consulted by any decision path.

It is **not** a model of meaning. There is no category for "garden", "territory", "tradition",
"farming", "teaching", "culture" or "home" in the data, and no field that would support one.
A hotspot is where events happened in a window; that is all it is.

Two real captures are checked in and referenced below:

| file | world | window |
| --- | --- | --- |
| `artifacts/spatial-history-20261028/renderer/snapshot-seed83.json` | seed 83, 2 founders + 1 newborn, layered habitat, `cozy-v2` care | epoch 1, ticks 1–68, 200 events, 5 of 6 kinds |
| `artifacts/spatial-history-20261028/renderer/snapshot-seed85.json` | seed 85, 2 founders, layered habitat | ticks 1–120, 8 meals, no object movement |
| `artifacts/spatial-history-20261028/renderer/history-seed83.json` | the sidecar written at shutdown | same window |

The `object_movement` kind is documented from the code; neither capture happened to contain one
(short windows, no successful push). Do not infer from the samples that it never occurs.

## 2. Coordinate and time contract

- **Units:** metres, seconds of simulation time. Positions are `{"x": float, "y": float}` world
  coordinates, unbounded (the habitat is a layered topology; positions are continuous).
- **Cell:** `cell = floor(x / 1.0), floor(y / 1.0)` with `cell` = 1.0 m by default. A cell's
  `centre` is `(cell[0] + 0.5, cell[1] + 0.5)`. Grid origin is world origin; cells are addressed
  by their lower-left corner in cell units.
- **Tick:** one cognition boundary, i.e. one decision. The runtime's default cognition interval is
  **0.4 s of simulated time** (`DEFAULT_COGNITION_INTERVAL = 0.4`), so consecutive ticks are always
  0.4 simulated seconds apart whatever the speed setting is. Speed scales *wall-clock* cadence only:
  the server advances simulated time per wall frame by `period × speed`, with `period = 1/20 s` at
  the default 20 Hz physics rate, so at 1× a decision arrives about every 0.4 s of wall time, at 2×
  about every 0.2 s, at 4× about every 0.1 s. The recorder still observes exactly one event per
  boundary, never one per frame.
- **Ticks are not wall-clock time.** A tick carries the simulated `sim_time` the session
  accumulated: it stops while the world is paused, advances by one interval per **Step**, and can
  lag wall time when synchronous cognition overruns its frame budget (the server deliberately does
  not burst stale frames to catch up). So a tick is neither a timestamp, nor a wall-clock moment,
  nor an arbitrary elapsed duration: it is one decision, 0.4 simulated seconds wide, and the only
  honest label is the interval plus the count.
- **Epoch:** a *window* of one continuous world. A reset or a save-load advances the epoch; the
  previous window becomes a summary in `window.previous_windows` and the aggregate starts empty.
  Archiving or restoring a creature does **not** start a new window.

## 3. Top-level shape (`snapshot()`)

```
schema                      "mochi-spatial-history-v1"
grid.cell                   1.0
window.epoch                int
window.previous_windows     [ {epoch, first_tick, last_tick, events_recorded,
                               events_dropped} ]       (at most 8, oldest first)
window.first_tick           int | null
window.last_tick            int | null
window.events_recorded      int    every event ever emitted in this window
window.events_retained      int    events still inside the ring (<= max_events)
window.events_dropped       int    events recorded but no longer retained
window.bounded              true
window.max_events           4096
categories.actor_activity   {description, cells[]}
categories.resource_availability {description, cells[]}
categories.resource_use     {description, cells[], nutrition_consumed}
categories.object_history   {description, arrived[], departed[]}
categories.caretaker_activity {description, cells[]}
categories.family           {description, cells[]}
routes                      [ {from_cell, to_cell, count} ]       (<= 512)
gathering                   [ {cell, centre, actors[], distinct_actors,
                               actor_decisions} ]
events                      [ event, ... ]                        (<= 4096, oldest first)
```

Each `cells[]` entry: `cell`, `centre`, `count`, `distinct_actors`.

The six categories are **reported separately and must stay separate on screen.** There is no
combined "activity score"; adding categories together would invent a quantity that was never
measured. `nutrition_consumed` is a total over the window, not per cell, and it is nutrition
gained by creatures, not food that disappeared for other reasons.

## 4. Event kinds and fields

Common to every event: `kind`, `epoch`, `tick`, `position`, `cell`. `actor_id` is a creature id,
`"caretaker"`, or `null`.

### `actor_activity` — a body was somewhere
`actor_id`, `verb`, `status` (`success` / `rejected`), `target_id`, `subject_id`,
`cell_changed`, `still` (true when the decision did not change the cell), `source`.

Real example (seed 83, tick 1):
`{"kind":"actor_activity","epoch":1,"tick":1,"cell":[2,12],"position":{"x":2.5,"y":12.2},
"actor_id":"mochi-1","verb":"approach","status":"success","target_id":"red_berry",
"cell_changed":false,"still":false}`

A `rejected` action means the simulation refused it; it still moved nothing. `still` is the
honest "the creature decided here but stayed in this cell" — it is *not* idleness in general.

### `resource_use` — food was actually consumed by a creature
`subject_id`, `entity_type`, `shape`, `color`, `nutrition` (nutrition actually gained),
`source` (`controller` or `caretaker`), `ambiguous`, `candidate_actors`.

Real example (seed 83, tick 12, a founder meal):
`{"kind":"resource_use","epoch":1,"tick":12,"cell":[3,12],"subject_id":"red_berry_3",
"nutrition":0.45,"source":"controller","ambiguous":false,"candidate_actors":["mochi-1"]}`

Rules a renderer must respect:
- **`ambiguous: true`** means two or more creatures ate something at that place at that boundary
  and the recorder refuses to name one. `actor_id` is `null` and `candidate_actors` lists all of
  them. Draw it as "eaten here, by one of these", never as a single creature's meal.
- **`source: "caretaker"`** means a human hand fed this creature. It must be visually distinct
  from a creature's own meal, and must never be counted in a "foraging" or "self-feeding" total.
- A zero-gain eat is not recorded here at all (it is not a meal), and a disappearance with no
  successful eat is an `object_movement` with `cause: "unattributed"`.

### `resource_availability` — food appeared
`subject_id`, `entity_type`, `shape`, `color`, `nutrition`, `arrived: true`.
Arrivals are spawns and regrowths, not discoveries: it says food *was there*, not that anyone
noticed.

### `object_movement` — something moved, arrived or left
`subject_id`, `entity_type`, `arrived` / `departed`, `cause` (the executed verb that moved it,
i.e. `"push"`, or `"unattributed"` when no single creature's successful push explains it), `ambiguous`, `candidate_actors`, `moved_from` (on arrivals that moved),
optional `shape` / `color`.
A move across a cell boundary produces an arrival event plus a departure counter bump on the cell
it left; the pair is one motion, not two.

### `caretaker_activity` — a human acted
`actor_id: "caretaker"`, `command`, `player_seq`, `target_id`.
Only recorded for commands that actually applied. Never a creature.

### `family_event` — pairing, birth, departure
`family_kind`, `parent_ids` (pairing), `subject_id` (e.g. `birth-1`).
This is the only place a child id appears before it can act; a newborn's first decision is a
later event.

## 5. Routes, gathering, occupancy

- **`routes`** are directed cell-to-cell transitions of a body: `{from_cell, to_cell, count}`,
  capped at 512 by keeping the most-travelled pairs with a deterministic tie-break. The snapshot
  reports only routes taken **at least twice** (`minimum=2`); the persisted sidecar includes
  single traversals (`minimum=1`). A renderer that needs every traversal reads the sidecar. A route is
  the count of times a body changed from one cell to another across consecutive decisions —
  it is *movement*, not preference, and a route exists even if it was an accident.
- **`gathering`** is cells where at least two distinct **creatures** were recorded **and** the
  cell counted at least five decisions (so a momentary pass-through with two bodies is not one), with the
  actor ids, their decision counts, and `actor_decisions` for the cell. The caretaker is never
  counted as a creature here, so one creature plus one hand-feed is not a gathering.
- Occupancy is derivable: `distinct_actors` per cell in `actor_activity`, and the `actors` list
  in the persisted sidecar rows.

## 6. Window semantics a renderer must show

1. Every view is **bounded to a window**. State the window on screen (`epoch`, ticks). Do not
   animate across an epoch boundary as if it were continuous.
2. `events_dropped > 0` must be visible when the ring rolled over: the view then covers the most
   recent `events_retained` events, not the whole window. Aggregate counters remain complete.
3. `previous_windows` are summaries only: they say a window existed, its span and its event
   counts. They are not event streams and must not be redrawn as detail.
4. The sidecar is written once at shutdown and never read back by the runtime. A visualisation is
   a reading of a file, not a live feed.

## 7. Visual vocabulary (each traceable to a field)

Optional, but if drawn, each mark must have a field behind it:

| mark | field | caption allowed |
| --- | --- | --- |
| density shading per cell | `categories.actor_activity.cells[].count` | "decisions in this cell" |
| still-marks | `actor_still` in the persisted cell rows | "decided here, stayed" |
| flow arrows between cells | `routes[]` (`count` as thickness, direction as arrow) | "cell-to-cell moves" |
| meal markers | `categories.resource_use.cells[]`, `nutrition_consumed` | "meals eaten here" |
| meal-by-whom | `resource_use` events with `actor_id`, or ambiguity overlay | "one of these creatures ate here" |
| availability ghosts | `resource_availability.cells[]` | "food appeared here" |
| object arrival/departure marks | `object_history.arrived/departed` | "objects arrived / left" |
| hand marks | `caretaker_activity.cells[]` | "caretaker acted here" |
| family rings | `family.cells[]` | "family event happened here" |
| timeline strip | `window` fields per epoch | "window 1: ticks 1–68, 200 events, 0 dropped" |
| ambiguity badge | `ambiguous`, `candidate_actors` | "unresolved: these candidates" |

Colour/shape of a meal mark may reuse the entity's recorded `color` and `shape` fields; nothing
in the data names a species or a plant.

## 8. Captions that must not be used

- "garden", "farm", "crop", "territory", "home range", "tradition", "culture", "teaching",
  "ritual" — none is measured; each implies a persistence and a meaning the data does not carry.
- "the creatures like this spot", "they prefer", "they remember" — the record is events, and the
  decision path never reads it; preference claims require a contrast experiment, not a hotspot.
- "self-sufficient", "thriving", "healthy" — nutrition is recorded per meal, not per creature
  condition; body state is not in this data at all.
- Anything that presents a caretaker feed as the creature's own action.

## 9. Non-interference guarantees this contract relies on

- The sidecar is never part of the game save and adds no schema to it.
- Recording changes no decision, probability, executed action, body trajectory, physics, food
  availability, regrowth, position, RNG state or save/restore behaviour (asserted by tests: world
  fingerprint equality with recording on and off, and save equality modulo two wall-clock
  telemetry fields).
- A restored session never carries a recorder; a renderer that reads a file cannot influence a
  world.
- The renderer is a read-only consumer of JSON. No new runtime dependency, no CUDA, CPU only.

## 10. Regenerating a capture

```python
from mochi.terrarium.population_session import PopulationSession
s = PopulationSession(seed=83, count=2, habitat_profile='layered_habitat',
                      family_demo=True, record_history=True)
s.runtime.family.care_profile = 'cozy-v2'
s.set_paused(True)
for _ in range(2): s.step(force_step=True)
s.dispatch_command({'command': 'pair_mochlings', 'parent_a': 'mochi-1', 'parent_b': 'mochi-2'})
for _ in range(22): s.step(force_step=True)
s.set_paused(False)
for _ in range(40): s.step(force_step=True)
snapshot = s.history.snapshot()
s.dump_history('logs/history/history-seed83-epoch1.json')
```

The command line equivalent: `--family-demo --record-history`, which writes
`logs/history/history-seed{seed}-epoch{epoch}.json` at shutdown. No research flag is needed for
ordinary play, and recording is off unless asked for.

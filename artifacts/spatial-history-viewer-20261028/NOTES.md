# Read-only spatial-history viewer — 2026-10-28

A standalone diagnostic map for `mochi-spatial-history-v1` captures. It reads a recorded file
and writes one self-contained HTML page (inline SVG, no network, no assets). It never opens a
session, never sends a command, and has no route back into a world — the self-test asserts that
the source contains none of `dispatch_command`, `session.step`, `spawn_entity`, `hand_feed`.

This is a research/debug tool. It is not the garden renderer, and nothing here is a visual
design proposal: there are no procedural plants, no new shaders, no permanent trails, no assets.

## What is in here

| file | what it is |
| --- | --- |
| `harness/spatial_viewer.py` | the viewer: capture → HTML/SVG, one layer per recorded category |
| `harness/selftest.py` | mark-count and provenance checks on the real captures, plus the ambiguity fixture |
| `captures/seed83-family.json.gz` | real capture: seed 83, pairing, birth, one hand-feed, one spawned toy, 150 decisions |
| `captures/seed85-long.json.gz` | real capture: seed 85, 400 decisions, no caretaker at all |
| `map-seed83-family.html` | rendered map for the first capture |
| `map-seed85-long.html` | rendered map for the second capture |

## Layers, each traceable to one field

| layer | field | drawn as |
| --- | --- | --- |
| creature activity | `categories.actor_activity.cells[]` | blue disc, area ∝ decision count in the cell |
| travel | `routes[]` | amber arrow between cell centres, width ∝ traversal count |
| food appeared | `categories.resource_availability.cells[]` | dashed green ring + count (supply) |
| food eaten | `categories.resource_use.cells[]` | filled red disc + meal count (consumption) |
| objects | `object_history.arrived/departed`, `family.cells` | small purple circles; hollow square + `F` for family events |
| caretaker | `categories.caretaker_activity.cells[]` | cream square + `H` (a human hand, never a creature) |
| shared cells | `gathering[]` (≥2 creatures, ≥5 decisions) | dashed ring + creature count |
| unresolved | events with `ambiguous: true`; `object_movement` with `cause: "unattributed"` | `?` and `!` marks |

Every mark carries a `<title>` naming its field and value, so a reader can trace any pixel to a
recorded number. The header shows schema, seed, window epoch, tick range, events recorded /
retained / dropped and the cell size — all read from the capture, never typed in.

Supply and consumption are deliberately *different shapes* (dashed ring vs filled disc) and are
separate layers, so "food appeared here" cannot be read as "food was eaten here".

## The two captures are genuinely different patterns

- **seed 83** — a family window: two founders and a newborn clustered near the nest, 4 active
  cells, 6 routes, 20 meals in one place, one caretaker hand-feed, one object movement.
- **seed 85** — no caretaker: a long chain of ten active cells spanning x ≈ 2–11 m, 14 routes,
  31 meals spread along the chain, no family interaction.

## Ambiguity: implemented, tested, and not present in the captures

Across these two windows plus five further three-creature windows recorded while looking for one
(≈6,500 recorded events, ~250 meals), **no event carried `ambiguous: true`**: every recorded meal
had exactly one successful eater at that boundary. The `?` mark is therefore exercised by a
hand-built fixture in `selftest.py`, whose rows use the recorder's own field names, and that test
is labelled a rendering test — it is not evidence that an ambiguous meal occurred. If ambiguity
does occur in a future capture, the viewer draws `?` at the event position and lists
`candidate_actors` in the tooltip instead of naming one creature.

## Running it

```
python harness/spatial_viewer.py captures/seed85-long.json.gz --out map.html
python harness/selftest.py
```

`--title` overrides the caption. Input may be any JSON with the `snapshot()` shape; a `.gz` is
read transparently.

## Provenance and limits

- The captures were recorded with the SpatialHistory recorder from PR #25 (unmerged at the time
  of writing); the viewer itself depends only on the JSON, and lives on a branch based on `main`
  so it can be merged independently of the recorder.
- Windows are bounded: the recorder keeps a 4096-event ring, so a long run reports
  `events_dropped > 0` and the map shows the retained events plus complete aggregate counters.
  Neither capture dropped anything (633 and 1312 events, both retained).
- The map is a side view of a layered habitat, so content sits in a horizontal band; that is the
  world's shape, not a rendering choice.
- The viewer makes no claim about preference, territory, tradition, farming or teaching. A cluster
  of meals is a cluster of meals.

## Verification

`selftest.py` passes on both captures: every layer with content in a capture draws exactly as many
marks as that field has rows; every layer with an empty field draws nothing; the provenance values
in the page come from the capture; the ambiguity fixture marks `?` and `!` and assigns no actor;
and the viewer source contains no mutation route.

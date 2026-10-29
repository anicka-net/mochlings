# Read-only diagnostic viewer for spatial history — 2026-10-28

A standalone map of a recorded world: one HTML/SVG page per capture, one layer per recorded
category, every mark traceable to a field. It opens no session, sends no command, and has no route
back into a world. It is a research/debug tool, not the garden renderer, and it contains no visual
design work: no plants, no shaders, no persistent trails, no assets.

- Code: `artifacts/spatial-history-viewer-20261028/harness/spatial_viewer.py`
- Tests: `artifacts/spatial-history-viewer-20261028/harness/selftest.py`
- Real captures and rendered maps: `artifacts/spatial-history-viewer-20261028/`
- Notes, layer table and limitations: `artifacts/spatial-history-viewer-20261028/NOTES.md`
- Integration document for the visual layer: [GEMINI-HANDOFF-20261028.md](GEMINI-HANDOFF-20261028.md)

## What it shows, in separate layers

Creature activity, repeated travel between cells, where food appeared, where food was actually
eaten, where objects arrived or left, where the caretaker acted, and where several creatures were
observed. Activity, supply and consumption are deliberately different marks in different layers so
they cannot be read as one another.

## The two captures are different patterns

- seed 83 — a family window: founders and newborn near the nest, one hand-feed, one object
  movement, 20 meals in one cell.
- seed 85 — no caretaker: ten active cells in a chain, 14 routes, 31 meals along it.

## Tested, and honest about what is not

`selftest.py` checks that every layer with content draws exactly as many marks as its field has
rows, that empty fields draw nothing, and that the page's seed/epoch/tick range/dropped count come
from the capture rather than from the viewer. The ambiguity marks (`?` for a meal with two or more
successful eaters, `!` for an unexplained disappearance) are covered by a hand-built fixture
labelled as a rendering test, because **no checked-in capture contains an ambiguous event** — two
captured windows and five further three-creature windows (≈6,500 events, ≈250 meals) were recorded
while looking for one. That absence is itself worth knowing: in these worlds every recorded meal
had exactly one successful eater at its boundary.

## Why this lives outside the recorder PR

The recorder is in PR #25 (unmerged). This viewer depends only on the JSON the recorder writes, so
it sits on its own branch based on `main` and can be merged independently. The captures were
produced with the recorder from #25.

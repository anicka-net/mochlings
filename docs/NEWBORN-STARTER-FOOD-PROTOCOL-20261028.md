# E1 — newborn starter food: predeclared protocol (2026-10-28)

**Status:** declared before any E1 run. Committed before the collection starts.

This is the protocol for the experiment recommended in
`docs/FIRST-MEAL-DESIGN-20261027.md` (approach A, experiment E1). Anna authorised
it on 2026-10-28. It is a **scenario option**, implemented behind
`--starter-food` and **off by default**; nothing about the frozen controller,
the body dynamics, the reward rule or the memory rule changes.

---

## 1. Question

The 1,500-decision continuation established that 5 of 10 newborns eventually
produce one genuinely self-selected meal after a long, hungry search (first
meals as late as decision 1,439), and the feasibility pilot established that
**food at the feet** produces a first meal immediately, on the newborn's very
first decision, with no positive eat engram retrieved. Neither answers the product question:

> Does **one genuine authored meal at birth** change what the newborn does
> afterwards — i.e. does it bootstrap self-feeding it would not otherwise find?

## 2. Intervention (exactly one change)

When a birth is delivered, **one ordinary food entity is placed at the child's
spawn position**:

- id `starter_berry_<birth_counter>` (authored provenance visible in every trace);
- `EntityType.FOOD`, `ShapeType.CIRCLE`, `ColorType.RED` — the same cue family as
  `red_berry`, the food the founders already eat;
- `nutrition = 0.40` (the standard `spawn_entity` food value, same as the founders'
  nest berries);
- created by the same `spawn_entity` factory, eaten by the same validator and the
  same `EAT` branch, removed by the same consumption rule, regrows 4 s later at its
  origin like other multi-actor layered food.

No caretaker command is issued at any point. No memory, reward, disposition,
physiology, controller, checkpoint or selection rule is touched. If the child never
chooses `eat`, the berry simply stays there and the run is a negative result.

Implementation: `FamilyState.starter_food` (default `False`) →
`SharedWorldRuntime._place_starter_food()` on birth; persisted in the save's family
scenario block with a backward-compatible default; CLI `--starter-food` requires
`--family-demo`. Pinned by `tests/terrarium/test_starter_food_scenario.py`.

## 3. Control

The already-collected continuation traces in
`artifacts/newborn-first-meal-20261027/traces/seed-{81..90}.json.gz` — **same
seeds, same length, same checkpoint `03b754aa…`, same `cozy-v2` care profile, same
habitat, no starter food, no caretaker commands**. No new control runs are needed
and none will be added, so the control cannot drift.

The E1 arm therefore differs from the control in exactly one declared way: the
presence of one food entity at the newborn's birth position.

## 4. Seeds, length and stopping rule

- **Seeds 81–90**: the matched control seeds. Disjoint from the pilot (111–118) and
  the diagnostics (97–99).
- **1,500 decisions per seed**, one run per seed, collected once.
- *Declared deviation from the design document.* `FIRST-MEAL-DESIGN-20261027.md`
  sketched a 500-decision length. The continuation then showed first meals can occur
  as late as decision 1,439, so 500 decisions cannot measure "does it bootstrap
  feeding afterwards". E1 uses 1,500 to match the control exactly; the first 500
  decisions are also reported separately so the result stays comparable with the
  original window.
- **No re-runs for better outcomes.** If a harness bug is found that changes
  decisions, the affected seeds are discarded, the bug is fixed and documented, and
  the seeds are re-collected from scratch — the same rule used in the #22
  re-collection.

## 5. Outcomes (all reported, no post-hoc exclusions)

Per seed:

1. **First meal**: tick, target id, whether the target was the starter berry, the
   executed source (`controller` required), status (`success` required), nutrition.
2. **Starter contested**: whether a founder consumed the starter berry before the
   child's first decision. Predeclared category, reported not dropped; if it
   happened, that seed's primary outcome is "starter contested" and it stays in the
   denominator.
3. **Unassisted meals**: controller-sourced edible meals on food that is **not** the
   starter berry, counted after the starter berry is consumed (or from birth
   onwards if it never is).
4. **Total meals**, energy trajectory (net = `delta_energy` + `delta_energy_expense`
   + `delta_energy_recovery`, cross-checked against observed first/last energy),
   exhaustion episodes, gated-decision share.
5. **Memory link**: `mem_eat_pos` retrieval before eat decisions; whether the
   positive engram written by the starter meal is retrieved before later meals.

## 6. Interpretation rule (fixed now, applied mechanically)

- **"Environment alone produces a first meal"** — supported if, in at least one
  seed, the child executes `eat`/success itself on the starter berry with an empty
  memory bank. This is an environmental-scaffolding statement, not a learning claim.
- **"One authored meal bootstraps feeding"** — supported only if a seed shows
  *both* (a) a genuine self-selected first meal on the starter berry **and**
  (b) at least one later controller-sourced meal on **non-starter** food; and the
  per-seed unassisted-meal count exceeds the matched control's count for that seed.
  The control reference is: 5/10 seeds with ≥1 meal, 36 meals total, first-meal
  ticks 365–1,439.
- **"No bootstrap"** — the honest negative result: the starter meal is produced,
  and afterwards the newborn feeds no better than its matched control. Reported as
  such, with no attempt to explain it away.
- **Not claimed either way**: that the starter meal is *learning*. One meal is one
  engram; the design document is explicit that a single authored meal demonstrates
  a mechanic, not consolidation.

## 7. Artefacts

`artifacts/newborn-starter-food-20261028/`

- `traces/seed-{81..90}.json.gz` per-seed decision rows (same row schema as the
  continuation, plus `starter_food: true` in the payload header);
- `starter.json` — the analysis over all ten seeds, including the matched-control
  comparison read from the existing continuation artefacts;
- `NOTES.md` — traps, deviations, and the provenance of every number.

Result document: `docs/NEWBORN-STARTER-FOOD-20261028.md`.

## 8. What this is not

- Not a default behaviour change: `starter_food` is `False` unless explicitly set,
  and the CLI flag requires the family demo.
- Not a caretaker feed: no `hand_feed`, no `care_events`, no `source=caretaker`.
- Not a memory injection: the child's bank is still empty at birth
  (`tests/terrarium/test_family.py::test_delayed_birth_fires_once_with_truly_empty_child_history`
  and the new scenario test both pin it).
- Not a player feature in this build: nothing in `terrarium/` (the Godot client)
  turns it on, and the human playtest handoff still describes the build without it.

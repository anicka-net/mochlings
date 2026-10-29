# newborn-first-meal-20261027 — notes

Overnight research block (2026-10-27), following PR #22's Hungry Mochling study. Five artefacts,
one harness, no runtime behaviour change:

| document | what it answers |
| --- | --- |
| `docs/NEWBORN-SELF-FEEDING-20261027.md` | does one lucky meal become self-feeding over 1,500 decisions? |
| `docs/FIRST-MEAL-FEASIBILITY-20261027.md` | can existing mechanics produce one genuine first meal? |
| `docs/MEMORY-MECHANISM-20261027.md` | is the memory effect outcome content or composition/attention? |
| `docs/FIRST-MEAL-DESIGN-20261027.md` | which teaching approach to investigate first (proposal only) |
| `docs/SLEEP-MEMORY-READING-NOTE-20261027.md` | the "Google sleep/memory" lead: identification unresolved |
| `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md` | the binding product decision (no fabricated autobiographical memory) |

## What was run

| run | seeds | length | command |
| --- | --- | --- | --- |
| continuation | 81–90 (all ten) | 1,500 decisions | `collect.py ... --decisions 1500` |
| pilot arm A | 111–118 | 600 decisions | `pilot.py --arm food_at_child` |
| pilot arm B | 111–118 | 600 decisions | `pilot.py --arm food_elsewhere` |
| probe capture | 86, 88 | 1,500 decisions | `memory_mechanism.py --capture` |
| diagnostics | 97–99 | 300 decisions | `pilot.py --arm move_object_at_child` / `food_at_offset` |

No caretaker command exists in the continuation. The pilot's only caretaker action is the grab-path
carry of one existing food entity; nothing is spawned, no nutrition is invented.

## Reproduce

```bash
cd <repo>
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python artifacts/hungry-mochling-20261027/harness/collect.py \
  81 82 83 84 85 86 87 88 89 90 --decisions 1500 --out artifacts/newborn-first-meal-20261027
.venv/bin/python artifacts/newborn-first-meal-20261027/harness/analyze_continuation.py
.venv/bin/python artifacts/newborn-first-meal-20261027/harness/pilot.py --arm food_at_child \
  --seeds 111 112 113 114 115 116 117 118 --decisions 600 --out artifacts/newborn-first-meal-20261027
.venv/bin/python artifacts/newborn-first-meal-20261027/harness/analyze_pilot.py
.venv/bin/python artifacts/newborn-first-meal-20261027/harness/memory_mechanism.py --capture 86 88 --decisions 1500
.venv/bin/python artifacts/newborn-first-meal-20261027/harness/memory_mechanism.py --analyse --per-cohort 40
```

Traces are stored gzipped (`traces/*.json.gz`, `probe/*.json.gz`); the harnesses write plain
`.json`, which the artifact `.gitignore` excludes, and the plain files are packed before commit.

## Traps, recorded so they are not rediscovered

- **`0.0` is falsy in Python. `r.get("d_food") or 1.0` silently turns the most important distance
  band (exactly zero) into 1.0.** It produced a bogus "11 rows at d≤0.05" reading during the
  analysis and a bogus "0 % eat at close range" conclusion. Always compare `d_food` explicitly
  against `None`.
- **`Entity.kind` does not exist; the attribute is `entity_type` (an enum).** The first pilot run
  found zero food entities and applied 0 of 40 carries — a silently empty intervention.
- **`delta_energy_expense` is recorded negative.** A "net energy" computed as
  `nutrition − expense + recovery` double-counts the sign and gave +11.7 instead of +0.28. The net
  is `nutrition + expense + recovery`, and it is cross-checked against observed first/last energy
  (agreement to 3 decimal places).
- **A caretaker-sourced `eat` must never count as a first meal.** The analysis originally counted it
  in the total and only flagged it separately; the primary outcome is now controller-only, and a
  test pins it.
- **The child's first decision is not the first collected one.** Preparation records ticks 23–24
  (birth), the collected stream starts at tick 25. In pilot arm A the first meal is at tick 25 —
  the first collected decision — which is why it looks like "instant eating": it is the first
  moment the caretaker's carried food is present.
- **Herding causes food scarcity.** Only 322–554 of 600 boundaries had any food entity to carry, so
  the world runs out of food between 4-second replenishments. That scarcity is an unintended part
  of the intervention and is one of the unexplained differences from natural history
  (`docs/FIRST-MEAL-FEASIBILITY-20261027.md` §3.5).
- **Seeds 97–99 and the `move_object`/`food_at_offset` arms are diagnostics, not pilot data.** They
  are reported separately and were run after the primary block; seed 99 was also used for a
  plumbing test of the driver and is excluded from every inference.
- **A predeclaration is only useful if it is committed before the run.** The protocol commit
  (`docs/FIRST-MEAL-PILOT-PROTOCOL-20261027.md`) precedes the pilot commits in the branch history,
  and the interpretation rule in it was followed (no arm C, because arm A did not fail).

# E1 artefact notes — newborn starter food (2026-10-28)

Companion to `docs/NEWBORN-STARTER-FOOD-20261028.md` and
`docs/NEWBORN-STARTER-FOOD-PROTOCOL-20261028.md`. Every number in those documents comes from
`starter.json` or the ten traces here.

## Layout

- `traces/seed-{81..90}.json.gz` — packed per-seed decision rows (same row schema as the
  continuation traces; payload header carries `starter_food: true`). Packed only: no plain `.json`
  traces are committed.
- `starter.json` — analysis output; includes the matched control read from
  `artifacts/newborn-first-meal-20261027/traces/`.
- `harness/analyze_starter.py` — analysis; `harness/` reuses `funnel` from the hungry-mochling
  harness and reads the control traces directly.

## Traps hit while doing this

1. **`resolve_checkpoint` resolves against `Path.cwd()`, not the repo.** Running `collect.py` from
   the harness directory fails with `FileNotFoundError: Required checkpoint 'mvp-0.11' is missing at
   …/artifacts/…`. Run from the repo root. Worse, the failure exited **0** because the process was
   piped through `grep`, so the shell reported `grep`'s status. A monitor that reports `exitCode=0`
   is not evidence the command succeeded when it is piped.
2. **A food entity at exactly the child's position is not the nearest perceived entity.** The nest
   (also at 0.0 m) occupies the near slot. At tick 23 the berry is absent from the perceived list
   entirely; at tick 24 it appears in a non-nearest slot with raw `eat` 0.0. Do not read "`d_food` =
   0.0" as "the model sees food at its feet".
3. **`push` on food succeeds and displaces it ~1.2 m.** Food is `is_movable=True`
   (`create_food`), so an exploration-firing push during the newborn's first decisions moves the
   authored berry into a founder's reach. This is what actually happened in 7/10 seeds — the
   predeclared "contested by founder" category fires, but the *cause* is the child's own push.
4. **"One berry" is not one berry.** Consumption queues replenishment at origin (4 s), so the berry
   regrows at the birth spot with a **new id** (the `starter_berry_1` id is never reused — founders
   ate a `starter`-id entity at most once per seed). The intervention therefore creates a renewable
   patch. Counts of "starter meals" are therefore *not* counts of patch meals; identify patch meals
   by position and by cue, not by id.
5. **Founders act before the child.** Actor order within a tick is founders first, child last, so
   the child always sees the world after the founders' current-tick actions. Any claim about "the
   newborn's opportunity" must use the child's own row, not the world snapshot.
6. **`raw_verb_probs` is the right field for the model's preference.** `post_mask_verb_probs` is
   renormalised after masking; quoting only the post-mask number made the pilot's mask claim look
   causal when it was not (0.969 raw → 0.9849 post-mask).
7. **`explore` is per decision.** Raw `eat` 0.0 during exploration-firing decisions is not evidence
   the model cannot eat — it is evidence that the *chosen* verb came from the exploration mechanism,
   while the model's own preference is still recorded in `raw_verb_probs`.
8. **The analysis must compare opportunities, not raw meal counts.** E1 had 2.7× the contact
   opportunities of control; raw counts therefore overstate the effect. `starter.json` reports both
   and the docs use the opportunity-adjusted rate.

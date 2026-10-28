# hungry-mochling-20261027 — artefact notes

Companion to `docs/HUNGRY-MOCHLING-20261027.md` (report) and
`docs/HUNGRY-MOCHLING-PROTOCOL-20261027.md` (frozen protocol + amendment A1).
Frozen `mvp-0.11` controller, `cozy-v2` care pacing, family scenario, no caretaker
commands, no training, no gameplay change.

## Files

| path | what it is |
| --- | --- |
| `harness/collect.py` | builds the session (pins `cozy-v2`, asserts the checkpoint), runs the prepared family for 500 decisions, writes one trace per seed |
| `harness/funnel.py` | pure functions: privileged-truth accessor, missed-meal bucketing, trip extraction, foraging episodes (A1), path efficiency, memory/opportunity metrics |
| `harness/analyze.py` | reads `traces/seed-*.json[.gz]`, writes `results.json`, `funnel-per-acting.json`, `examples.json` |
| `harness/snapshot_probe.py` | read-only fresh-brain replay: `--capture SEED`, `--analyse`, `--ablate`, `--crossover` |
| `traces/seed-{81..90}.json.gz` | raw per-decision rows, three actors per seed (1.6 MB total) |
| `probe/captured-seed-{81,82,85}.json.gz` | recorded batches + memories + raw probabilities for the probe |
| `results.json` | aggregate, per-seed, per-actor, memory mechanism, dose–response |
| `funnel-per-acting.json` | the funnel broken down by role (founder / newborn) |
| `examples.json` | one genuine self-feeding sequence and one full starvation sequence |
| `probe-replay.json` | replay check on 46 rows, 0 mismatches |
| `probe-crossover.json` | the §3.2 table recomputed from the captures |
| `probe-ablation.json` | single-channel ablations + body/working sweeps on founder rows (includes replay error per row) |
| `probe-crossover.json` (continued) | also carries the per-row composition sweep; the former ad-hoc `probe-priming.json` / `probe-composition.json` were deleted because they were computed before the memory-order fix |

## Key numbers (all from the files above)

- 10 seeds × 500 decisions × 3 actors = 15,000 decision rows; 9,940 founder and 4,970
  newborn decisions analysed after warm-up and body-gate exclusion.
- Eat opportunities (food ≤ 1.0 m, `eat` mask-valid, no gate): founders **1,932** → **329**
  meals (**17.0 %**); newborns **423** → **2** meals (**0.47 %**).
- Every actor that ate (22/30) had a positive eat engram; **none** of the 8 that never ate
  did. Newborn `eat` probability at contact with food: median **0.000014**, 0/44 above 0.001.
- Stripping memories from a founder drops `eat` from median 0.654 to median **0.000050**
  (42/43 rows below 0.01). Supplying founder-style memories to a newborn raises it to
  median **0.9982**. These are the retrieval-ranked numbers; see the trap below.
- Newborns: 3,124 exhaustion ticks (62.9 % of newborn decisions); net energy −1.25…−1.39 per seed.
  Founders: net positive in 10/10 seeds.
- The newborn's first decision is an `eat` proposal on a **sibling** (approach masked by the
  contact rule while the network preferred approach at 0.99); 29/30 first eat proposals
  across all actors fail.
- Movement (secondary): median foraging-episode length **1**, path efficiency median
  **0.004–0.09**, 1,685 of 2,299 pre-registered trips abandoned before contact.
- Mask/validator gap (secondary, irrelevant to newborns): 916 founder decisions in the
  1.0–1.4 m band; 217 with `eat` as the preferred verb; **0** such decisions for newborns.

## Reproduction

```bash
cd /home/anicka/playground/mochlings
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python artifacts/hungry-mochling-20261027/harness/collect.py 81   # ~55 s/seed
PYTHONPATH=. .venv/bin/python artifacts/hungry-mochling-20261027/harness/analyze.py
PYTHONPATH=. .venv/bin/python artifacts/hungry-mochling-20261027/harness/snapshot_probe.py --crossover
```

Determinism: re-running seed 81 produced an identical `summarize_seed` result. Logged and
unlogged sessions were shown decision-identical, so the optional decision logger added for
this study is not behavioural.

## Traps, recorded so they are not rediscovered

- **The pre-registered trip metric cannot see the sawtooth.** Splitting on any verb change
  gives a median trip length of 1 and 22 reversals across the whole study, because the
  selector alternates `approach`/`retreat` on the same target. Amendment **A1** adds
  foraging episodes holding one edible target across both verbs. Both numbers are reported.
- **Trips restart on target change, and the target changes almost every decision.** That is
  itself the movement pathology, not a bug in the extractor.
- **The memory channel is cue-keyed.** Engrams carry the target's shape and colour; retrieval
  is frequently *empty* (a founder ate at tick 139 with zero retrieved memories and
  `eat` = 0.16). "No memories" is therefore also a low-eat state, and the memory effect's
  sign depends on the retrieved set's valence.
- **`--analyse` must not read the gzipped capture after the plain one.** The glob sorts
  `.json` before `.json.gz`, so with "last wins" semantics a fresh `--capture` was always
  overwritten by the checked-in compressed original. `load_captures()` now keeps the plain
  file (`setdefault`), and a test pins it.
- **Food contact is not the nearest entity.** A peer at 0.10 m hid a berry at 0.20 m, so
  asking `nearest_entity is food` undercounted contact opportunities by ~19 %
  (508 → 603 founder opportunities). Contact must come from `d_food`.
- **The last `approach` of a trip moves the actor, and that only shows up in the next
  observation.** Measuring progress from the trip's own rows understated arrival: 62 of
  2,299 trips were scored "abandoned before contact" while the closing boundary showed food
  inside 0.25 m. Both trip and foraging-episode metrics now include it.
- **Preparation is not the birth.** The child first acts at tick 23, 22 steps before the old
  collection window opened; the old `birth_tick` was the end of preparation, and the
  newborn's first two decisions were discarded. Preparation audits are retained from the
  real first decision, which is why "first decision" claims are now supported by data.
- **The audit's epoch must be the session's epoch.** `archive_mochling`/`restore_mochling`
  bumped `PopulationSession.timeline_epoch` without touching `runtime.timeline_epoch`, so
  audits carried a stale epoch while the JSONL envelope carried the new one.
- **Registered outcomes are not ours to rename.** Protocol §2 fixes `end_reason` at six
  labels; the script substituted `abandoned_*`. The registered label is now decided on the
  closing boundary and the abandonment bucket is a separate field.
- **The audit used to store memories in insertion order.** `retrieve()` returns
  similarity-ranked engrams and the causal transformer is order-sensitive, so filtering the
  bank by membership re-ordered the memory tokens: replay error reached 0.44. Fixed in
  `mochi/terrarium/population.py` (order now follows `memory_state.engrams_retrieved`), with a
  regression test that fails unless some row's insertion and retrieval orders differ. After
  the fix the replay error is 0.00005 across 146 crossover rows and 0 of 33 ablation rows
  exceed 1e-3. Any probe artefact captured before this fix is stale.
- **Actors are not replicates.** Three actors share one world and compete for the same
  berries; the ten seeds are the unit.
- **No fallback metric.** Where a construct cannot answer the question, the report says so.

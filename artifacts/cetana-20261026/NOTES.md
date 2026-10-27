# cetanā study artefacts — 2026-10-26

Everything here is regenerable from the frozen checkpoint and the scripts in
`harness/`. No file in this directory is produced by a modified organism: the
controllers, checkpoint, perception encoder, action selector and action vocabulary
are the ones on `main`.

## Files

| path | what it is |
| --- | --- |
| `baseline-reproduction.json` | PR #19 audit re-derived from the current tree and compared decision-by-decision against `artifacts/playability-audit-20261026/baseline/approach-trace.json` (positions and statuses identical; energy within the trace's last decimal) |
| `trajectories/index.json` | per-seed scenario status: birth tick, gate counts, exploration counts, skipped scenarios |
| `trajectories/seed-*.json` | raw decision streams (200 decisions × living actors per seed). Seeds 42 and 43 are the **excluded pilot**; 50, 52–60 are the confirmatory set; 51 was skipped (authored pairing precondition unmet). 61–63 were collected by the availability sweep *after* the tenth valid seed existed and are deliberately deleted, not analysed |
| `results.json` | every metric per actor and per seed, the confirmatory/pilot split, the seed-level bootstrap, and the aggregate effect sizes |
| `causal-probes.json` | frozen-snapshot and trajectory probes plus the integrity checks that the probing did not disturb the trajectory |
| `harness/common.py` | session construction, authored family preparation, audit→record flattening, care-profile pin |
| `harness/metrics.py` | pure metric functions (run lengths, nulls, permutation tests, per-stratum switch/stay tables + Mantel–Haenszel odds ratio, Cramér's V, Wilson/Newcombe intervals, movement metrics). Unit-tested in `tests/terrarium/test_cetana_metrics.py` |
| `harness/reproduce_baseline.py` | the reproduction gate |
| `harness/collect_trajectories.py` | decision-stream collection |
| `harness/analyze.py` | metrics, categories, aggregates |
| `harness/causal_probes.py` | the six probes of protocol §6 |

## Data notes

- Records carry only observable cues (`shape`, `color`, relative position, distance).
  Simulator-semantic fields (`entity_type`, `is_edible`, `is_movable`,
  `is_inspectable`) are deliberately **not** copied into the analysis, so no metric
  can depend on affordance truth.
- The care profile is pinned to `cozy-v1`, the profile PR #19's audit used. The
  family demo's constructor default is `cozy-v2`, so the pin is explicit and
  asserted before the first decision.
- The fatigue rest reflex (`cozy-v1`) replaces the proposal with a typed WAIT on
  121–200 of 600 decisions per seed. Those decisions are excluded from the
  execution-conditional metrics and retained in the proposal-based ones.
- Sizes: trajectories ≈ 3.4 MB (12 seeds), causal probes ≈ 0.9 MB, results ≈ 0.2 MB.
  They are committed because they are the evidence; regenerate rather than trust if
  in doubt.

## Reproduction

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.
.venv/bin/python artifacts/cetana-20261026/harness/reproduce_baseline.py
.venv/bin/python artifacts/cetana-20261026/harness/collect_trajectories.py 50 52 53 54 55 56 57 58 59 60
.venv/bin/python artifacts/cetana-20261026/harness/analyze.py
.venv/bin/python artifacts/cetana-20261026/harness/causal_probes.py 50 52 53
```

Determinism: `baseline-reproduction.json` and `results.json` are byte-identical on
re-run, and the decision streams are exactly reproduced (the probe integrity check
asserts all 200 proposals per actor). `causal-probes.json` is *not* byte-identical
across runs: 448 float values differ by at most `3.6e-15` absolute / `1.8e-14`
relative, with zero non-float differences, because the CPU torch probability
reductions do not sum in a fixed order. Discrete conclusions (selection changes,
distribution equality, integrity checks) are unchanged.

## Revision r3 (post-review)

Two further findings: (a) `categorize_seed` returned A for seed 55 while its M3 was
undetermined, but §7 requires "M3 p > 0.05" — a determined null test. Seed 55 is now
`unclassified`, so **all 10 confirmatory seeds are unclassified and no category is
stable**; (b) the M3 permutation null was global rather than within-stratum, which
changes each stratum's exposure counts. It is now stratified (exposure counts preserved
per actor × stratum); null `pstdev` 1.19 → 0.88 and maximum permuted OR 9.57 → 5.44 on
the same data. No conclusion moved, because M3 was never determined in any seed, so no
M3 p-value was ever used.

## Revision r2 (post-review)

Fourteen review findings, all real, all fixed; see report §12 (and §13 for the second
round). The conclusions that
changed: M1/M4 now use the registered proposal sample (median run 2.40, not 1.91),
M4 blocks are tick deciles (per-drive hits 21/17/18/7, not 14/16/22/8), the
Mantel–Haenszel estimator is a real odds ratio, and **no registered §7 category is
assignable** (9 of 10 seeds `unclassified`, 1 `A`) because M3 is undetermined
everywhere. The r1 headline "B, stable in 30/30 streams" is withdrawn.

## Revision r3 (third review round, 5 harness findings)

- **The reproduction gate passed truncated runs.** It compared index-to-index and labelled
  any matching *prefix* `bit_identical`, so a run that lost decisions or never spawned an
  actor passed. Completeness (actor sets, per-actor row counts) is now part of the gate.
  Regenerated: `complete: true`; **600/600** position and status rows, 597 energy rows, 30
  rounding ties, 0 non-tie. The document had been reporting "443 actor-decisions" — a stale
  row that understated its own check.
- **Memory replay used bank insertion order.** Filtering `memory_bank.engrams` rebuilds the
  same set in a different sequence, and the transformer is order-sensitive, so the ablation
  path scored a different input from the baseline. Replay now follows the audited retrieval
  rank with an assertion; regeneration reproduced every published probe number exactly
  (memory KL 6.15 / 5.17 / 5.70, selected changed 59 / 58 / 56 of 60).
- **Cue-swap "raw argmax changed" counted probability changes.** It now compares target
  identity (`top_target(swapped) != top_target(baseline)`): 31 / 39 / 28 of 60 frames.
- **Replenished herbs were missing from the food filter** (§ feasibility NOTES r5).

No conclusion moved. Both regenerated artefacts were produced by re-running the harness
against the same frozen checkpoint (sha256 `03b754aa…`), not by editing the JSON.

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
| `harness/metrics.py` | pure metric functions (run lengths, nulls, permutation tests, stratified odds ratio, Cramér's V, Wilson/Newcombe intervals, movement metrics). Unit-tested in `tests/terrarium/test_cetana_metrics.py` |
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
across runs: 387 of 8,326 floats differ by at most `7.1e-15` absolute / `9.5e-15`
relative, because the CPU torch probability reductions do not sum in a fixed order.
Discrete conclusions (argmax changes, distribution equality) are unchanged.

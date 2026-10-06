# Measurement note (metric-semantics fix, 2026-10-06)

The closed-loop metrics in this directory were recorded with the MVP-0.7a-era
definitions of `exploratory_competence_rate` and `causal_memory_use_rate`.
Those definitions had known defects (fixed in `mochi/grounding/closed_loop.py`,
see `tests/test_review_fixes.py`):

- `exploratory_competence_rate` compared world entity ids against a set of
  engram ids, so it evaluated to 1.0 for every controller, including all
  random controls. It carried no information.
- `causal_memory_use_rate` could be satisfied without any real-vs-ablated
  comparison.

The MVP-0.7a checkpoints predate the working-state and caretaker prefix tokens.
Loading them into the current bridge architecture injects a seeded-init
working projector (never masked) and shifts all subsequent token positions,
so the checkpoints' behavior is not reproducible under the current code.
Re-measuring 0.7a under the fixed metric definitions would measure a
position-shifted port of the artifact, not the artifact.

Therefore the 0.7a result files are left as their native-architecture
measurements. Read `exploratory_competence_rate` and `causal_memory_use_rate`
in `closed_loop_comparison.json` as superseded (structurally 1.0 / 0.0 and
without evidential value). The other closed-loop columns (survival, reward,
nutrition, memory formation/reuse counts, latency) were computed with logic
that did not change and remain valid.

This directory is treated as immutable evidence:
`scripts/rerun_evaluations.py` defaults to the supported 0.7b re-measurement
only. An explicitly requested 0.7a layout-port evaluation
(`RERUN_ONLY=07a-port`) is written to
`research/results/mvp-0.7a-layout-port/` with seeded constructions and a
`PORT_PROVENANCE.json` recording source digests, layout, and initialization
seeds; the script refuses to write into this directory.

The MVP-0.7b results directory is the first one measured entirely under the
fixed definitions with provenance-stamped result files.

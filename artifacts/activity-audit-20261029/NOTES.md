# Activity audit — notes and file map (2026-10-29)

Bounded diagnosis of the human playtest observation "they mostly stand and stare" under the frozen
`mvp-0.11` controller and the authored `cozy-v2` care profile.

## What was run (all one run per seed, no re-runs)

| harness | seeds | decisions | purpose |
|---|---|---|---|
| `collect.py` | 151–155 | 1,200 | the audit: full per-decision trace for every actor |
| `analyze_activity.py` | 151–155 | — | per-actor activity, gates, stalls, episodes, target classes |
| `summarize_activity.py` | 151–155 | — | the tables quoted in `docs/ACTIVITY-DIAGNOSIS-20261029.md` |
| `reproduce_moment.py` | 42 (default) | 620 | the playtest frame on the shipped default world |
| `memory_cue_probe.py` | 151, 152 | 1,200 | live retrieval set per decision, resolved to engram content |
| `pacing_probe.py` | 151–155 × 5 variants | 1,200 | before/after for the authored pacing knobs |
| `cozy_v3_run.py` | 151–155 | 1,200 | the same change through the shipped `cozy-v3` profile |

`funnel.py` is the shared trace-reading helper copied from the earlier hungry-mochling audit; it is
kept for provenance and is not used by the summary tables.

## Files

- `PLAN.md` — the pre-declared protocol plus the honestly-marked post-hoc additions.
- `traces/seed-*.json.gz` — the five audit traces, packed (plain `.json` is not committed).
- `activity.json` — `analyze_activity.py` output (per actor per seed).
- `summary.json` — `summarize_activity.py` output; every table in the report comes from here.
- `moment-seed42.json` — the reproduced playtest frame.
- `memory_cue.json`, `pacing_probe.json`, `cozy_v3.json` — post-hoc probes.

## Caveats that must travel with these numbers

1. **Five seeds of one frozen policy are not five independent replicates.** Earlier work in this
   repository showed a newborn's early decisions can be byte-identical across seeds; the newborn
   shares founder RNG streams in pairs. Treat the per-seed spread as the honest uncertainty.
2. **Trace positions lag one interval.** The runtime integrates physics first and decides at the
   boundary, so row *N* records the position *before* the interval row *N*'s motor drives. A naive
   per-row displacement read makes ~11–22 % of executed approaches look motionless; that is an
   artefact. `analyze_activity.py` attributes movement to the row that started it (`shifted`).
3. **`ticks_since_action` is a brain input, not an age.** It increments only after a successfully
   executed WAIT and resets on any gated decision, so it reads 0 for a whole exhaustion episode.
   The report treats the label as the defect and leaves the value alone.
4. **The pacing probe mutated constants inside one experiment process**, not in the repository. The
   shipped `cozy-v3` numbers come from the profile path (`cozy_v3_run.py`) and are the ones to cite
   for the implemented profile; the probe's `move+rec` row is the design target it was built from.
5. **No claim about experience.** Gate, fatigue and appetite are authored body dynamics. The audit
   measures what the body did and what the controller proposed, nothing about what it is like.

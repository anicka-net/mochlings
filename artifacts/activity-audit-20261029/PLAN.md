# Activity audit — declared before looking at outcomes (2026-10-29)

Question: with the frozen `mvp-0.11` controller and the authored `cozy-v2` care profile, how much of
a creature's life is actual autonomous action, and what prevents the rest?

## Frozen configuration

- runtime: `PopulationSession(count=2, family_demo=True, habitat_profile="layered_habitat")`,
  care profile `cozy-v2`, checkpoint asserted `03b754aa…` at start and end of every run
  (`collect.py` does both assertions).
- preparation: the authored family sequence (pause, settle, pair, resume) with no caretaker action.
- **no caretaker commands after preparation**: no hand-feed, no spawning, no commands at all.
- seeds **151–155** (five), **1 200 decisions** each, run once. These seeds are disjoint from every
  earlier set (81–90, 111–118, 131–138, 141–148).
- every decision of every actor is recorded (the runtime's own audit): proposal, executed action,
  status, gate, body state, position, motor mode/target, distances to food.

## Metrics fixed in advance

Per actor per seed: proposal distribution; executed distribution; gate distribution
(exhaustion / fatigue rest / ceremony / controller); controller rows split into successes and
rejections; ticks physically moving; total distance and net displacement; successful target
interactions (eat, push, look); meals and rejected meals; energy/fatigue/hunger trajectory
(min/mean/final); tick of first exhaustion; exhaustion episode count and durations; whether each
episode ended by recovery (gate cleared) or was still open at the end; active controller ticks
between episodes; number of separate exhaustion episodes per actor; longest run of decisions with
no displacement while proposing a target; proposals whose target is at contact already
(`ALREADY_AT_TARGET`); proposals aimed at peers; nearest-food distance and whether it is inside
reach.

## Reporting rules

- Per-seed values are reported, not only pooled totals; five seeds of one creature are five
  correlated runs of one policy, not five independent replicates.
- Founder and child are reported separately: the child is born at tick 23 with an empty bank.
- A gate tick is not "inactivity by choice", a rejected action is not "no attempt", and a moving
  motor is not "progress". These three are counted separately.

---

## Post-hoc additions (recorded honestly, after the audit results were seen)

The runs above were declared and executed first. Three things were added afterwards, because the
first results pointed at them. None of them re-runs an audit seed under the audit protocol, and none
amends the audit metrics:

1. `harness/reproduce_moment.py` — the playtest frame itself, on the **default** seed 42 world (620
   decisions, one run). Purpose: verify that the reported frame is reproducible on the shipped
   default world, not only in the audit seeds. Declared metrics: gate share, raw/post-mask verb
   probabilities, executed action + status + source, `ticks_since_action`, contact state.
2. `harness/memory_cue_probe.py` — two audit seeds (151, 152), one run each, read the live retrieval
   set per decision and resolve it to engram content. Declared metrics: retrieved target kinds and
   rewards, whether the chosen target was among the retrieved targets.
3. `harness/pacing_probe.py` and `harness/cozy_v3_run.py` — the same five audit seeds, one run per
   seed per variant, under changed authored pacing constants (probe) and through the shipped
   `cozy-v3` profile (verification). Purpose: a before/after on identical seeds for the one
   world-rule change the audit pointed at. These are *new configurations*, not re-runs of the audit's
   frozen configuration; the audit's own numbers are unchanged and quoted as measured.

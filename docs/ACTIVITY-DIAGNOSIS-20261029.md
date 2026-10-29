# What the Mochlings Are Actually Doing — Activity Diagnosis (2026-10-29)

Human playtest report: *"They mostly stand and stare."* The frame that produced the report had the
newborn `Maeni`/`mochi-2` at tick ≈560 (sim 224 s = 560 × 0.4 s), a neural proposal of **APPROACH**
with probability ≈1.00, executed **WAIT** with source *physiology*, outcome *physiological
exhaustion*, and a Science panel reading `Contact: yes | Age: 0 ticks`.

This document answers what that frame is, what causes it, what is not a bug, and what one narrow
authored change actually does about it. Every number below comes from the artefacts in
`artifacts/activity-audit-20261029/` and can be recomputed with the harness in that directory.

Two companion branches carry the code this diagnosis produced, and neither is merged here:
`fix/science-panel-body-gate` (the §7 telemetry label) and `feat/care-pacing-cozy-v3` (§8). This
branch is docs and artefacts only — no runtime file is touched, so it can merge in any order.

**Headline.** The freeze is the authored nonlethal exhaustion gate doing exactly what it documents,
not a broken action path. The creatures are immobilized because they do not eat enough, and they do
not eat enough because of a frozen-controller/world mismatch: the child never forms a positive food
engram (so its eat head stays near zero), and at contact it mostly *retreats* from food or proposes
to eat a **sibling**. One genuine defect was found and is a *presentation* defect, not a gameplay
one: `Age: 0 ticks` labels a neural counter that resets on every gated decision. No mechanical bug
was found in the perception → target → action → validation → motor → physiology chain.

---

## 1. Method (bounded, declared before the runs)

`artifacts/activity-audit-20261029/PLAN.md` was written before the first run and fixes:

- frozen checkpoint `mvp-0.11` (`03b754aa…`), asserted at start **and** end of every run;
- `PopulationSession(count=2, family_demo=True, habitat_profile="layered_habitat")`, care profile
  `cozy-v2`, the authored family preparation (pause, settle, pair, resume), **no caretaker commands
  at all**;
- seeds **151–155**, **1,200 decisions** each, one run per seed, disjoint from every earlier set
  (81–90, 111–118, 131–138, 141–148);
- per-actor reporting (founders and newborn separately), gates counted separately from choices,
  rejections counted separately from attempts, a moving motor counted separately from progress.

Two additional runs were made **after** the audit, and are labelled post-hoc here:
`harness/reproduce_moment.py` (the playtest frame on the **default** seed 42 world) and the pacing
probe/verification (§8). No seed was re-run and no frozen protocol was amended.

---

## 2. The reported frame, reproduced

`harness/reproduce_moment.py`, default seed 42, two founders, no caretaker commands, 620 decisions:

| actor | name | exhaustion share | first exhausted tick | final energy |
|---|---|---|---|---|
| mochi-1 | Rezishae | 0.0 % | — | 0.938 |
| mochi-2 | Maeni | 5.0 % | 614 | 0.037 |
| mochi-3 | Zaemuzu | 66.5 % | 154 | 0.138 |

Of the 443 exhausted decisions in this run, **418 have a raw APPROACH probability ≥ 0.99**, and at
those decisions the validity mask is *all-true* (`post_mask == raw`). **112** of the 443 are at contact
with an entity, and **89** have both properties — the exact shape of the reported frame: contact, a
neural APPROACH near 1.00, an executed `WAIT` whose honest source is `physiology`, the status
`physiological_exhaustion`, and a Science panel reading `Age: 0 ticks`. A representative row
(tick 154, newborn):

```
raw   approach 0.9999  eat 0.0000  look 0.0000  push 0.0001  retreat 0.0000  wait 0.0000
mask  approach true    eat true    look true    push true    retreat true    wait true
exec  wait  source physiology  status physiological_exhaustion  energy 0.0012
Science panel: Contact ... | Age: 0 ticks   (ticks_since_action = 0)
```

(`ticks_since_action` is 0 or 1 in every gated decision of this run.) So the reported combination is
not a rare coincidence: it is the *modal* shape of an exhausted decision. The literal tick 560 / `Maeni` pairing depends on what the player did (hand-feeding
timing), which this run does not reproduce; the state itself is reproduced exactly.

---

## 3. Activity shares over the audit (5 seeds × 1,200 decisions)

Pooled per-role medians (min–max across 10 founder-seeds / 5 newborn-seeds):

| metric | founders | newborns |
|---|---|---|
| free (ordinary controller) decisions | **67.5 %** (41.7–88.9) | **23.8 %** (17.3–29.2) |
| exhausted-gate decisions | **0 %** (0–50.0) | **69.4 %** (60.4–74.1) |
| fatigue-rest decisions | 13.5 % (8.3–33.4) | 6.8 % (2.9–12.5) |
| moving body (whole life) | 41.6 % (28.9–57.2) | 16.8 % (15.3–20.8) |
| **moving body while free** | **64.9 %** (45.0–83.2) | **70.0 %** (59.7–92.8) |
| free-but-unproductive (no displacement, no outcome) | 15.5 % (4.1–30.8) | 26.0 % (3.4–37.0) |
| distance walked | 164.6 m (117–228) | 64.9 m (58.6–80.6) |
| meals | 22.5 (4–49) | **0** (0–2) |
| exhaustion episodes | 0 (0–3) | 5 (4–5) |
| meals per 100 free decisions | 2.6 (0.8–5.7) | 0.0 (0.0–0.6) |

**The key reading: when a creature is free, it moves.** Newborns move the body on 70 % of their free
decisions (up to 93 %), founders on 65 %. "Standing and staring" is not a controller that chooses to
stand: it is the body gate taking ≈70 % of a newborn's life, and 27–50 % for two of the five founder
seeds (152 and 155).

---

## 4. The gate arithmetic is exactly as documented

Measured mean energy delta per decision, by gate and executed verb (5 seeds, all actors):

| gate | verb | decisions | mean Δenergy | documented |
|---|---|---|---|---|
| exhaustion | wait | 5,899 | **+0.00125** | gross 0.0030 − basal 0.00125 − wait 0.0005 = +0.00125 |
| free | approach | 6,265 | −0.00627 | basal 0.00125 + movement 0.005 |
| free | retreat | 200 | −0.00625 | same |
| free | look | 1,047 | −0.00129 | basal + turn cost |
| free | wait | 1,674 | −0.00172 | basal + wait (outside nest) |
| free | eat | 234 | +0.15132 | nutrition gain − basal |
| fatigue rest | wait | 2,671 | −0.00169 | rest costs energy and restores none |

Exhaustion episodes (entry energy 0.0, exit 0.25) measured:

| actor | episode lengths (decisions) | active decisions after each episode |
|---|---|---|
| 151/mochi-3 | 206, 206, 206, 206, 19 | 33, 33, 33, 33 |
| 152/mochi-2 | 211, 211, 91 | 33, 33 |
| 153/mochi-3 | 206, 206, 206, 107 | 137, 33, 33 |
| 154/mochi-3 | 171, 206, 206, 206, 100 | 41, 38, 42, 68 |
| 155/mochi-3 | 171, 206, 171, 206, 79 | 55, 44, 34, 60 |

0.25 energy ÷ 0.00125 per tick = **200 decisions** for a neutral genome, 206/211 for the founder
metabolic alleles (+5 %), 171 for the fatigue-recovery allele. All three appear in the data exactly.
The gated window is therefore **5–6× the active window** that precedes it: a non-eating body spends
roughly 33 decisions acting and 200–211 decisions immobilized, forever.

The gate also does what it claims physically: in **100 %** of 5,899 exhausted decisions the motor is
`stopped` and displacement is 0.000 m. The fatigue-rest gate likewise stops the body (0.000 m over
2,671 rest decisions).

---

## 5. Where the energy actually goes

Pooled over the 5 seeds (per-role totals, energy units):

| | expense | of which movement | intake (food) | gate recovery | rest cost | net |
|---|---|---|---|---|---|---|
| founders (10 actor-seeds) | −44.8 | **−33.8 (75 %)** | +34.7 | +5.4 | −3.7 | −4.3 |
| newborns (5 actor-seeds) | −15.3 | −6.8 | **+0.7** | **+12.3** | −0.8 | −2.3 |

Two facts follow directly:

1. **A founder's life is walking.** 75 % of all energy spent goes into strides; the founder economy is
   nearly balanced (34.7 eaten vs 44.8 spent) and tips negative in the seeds that exhaust.
2. **A newborn's life is the gate.** Food contributes 0.7 energy over 1,200 decisions; the passive
   gate recovery contributes 12.3. It is not surviving on food at all — it is being carried by the
   recovery rule between freezes.

The economy demands ≈23 meals per 1,200 decisions (one meal every ≈52 decisions) to break even. The
frozen controller delivers 0.8–5.7 meals per 100 free decisions, i.e. it needs ~4× more free time than
the economy gives it before it has eaten enough.

Approach targets over all 15 actor-seeds: **62 % food, 25 % inedible objects, 13 % peers**. One single
entity, `yellow_rock_2`, attracted 2,498 approach decisions. 31 % of strides are therefore to
something that cannot feed the creature, and each of those strides is billed at the full movement
price.

---

## 6. Why they do not eat: the three measured reasons

### (a) At contact with food, the newborn mostly backs away

Free decisions made while an edible is within contact distance:

| | eat | look | wait | retreat | push | approach |
|---|---|---|---|---|---|---|
| founders (1,132 decisions) | **48 %** | 36 % | 12 % | — | — | 3 % |
| newborns (220 decisions) | 28 % | 0 % | 8 % | **42 %** | **18 %** | 4 % |

`APPROACH` is masked at contact (`can_approach` false while any contact exists), so the
soft-max renormalizes over the remaining verbs and the residual mass lands on `retreat`
(post-mask retreat 0.63–0.84 in the sampled rows). The newborn literally walks to a berry, stops,
retreats 0.32 m, walks back — an approach↔retreat oscillation that pays the movement cost each way
and never eats. The transition matrix shows it: newborn `approach→approach` 0.78, `approach→retreat`
0.16, `retreat→approach` 0.82, and `eat` is almost never the successor of anything.

### (b) The newborn's eat proposals are aimed at its siblings

Controller decisions that were not executed, by proposal and status (all actors, 5 seeds):

| proposal | status | count |
|---|---|---|
| eat | rejected_not_edible | **717** |
| push | rejected_not_movable | 163 |
| approach | rejected_unknown_target | 16 |

Of those 717 rejected eats, **689 (96 %) name a peer** (`mochi-1/2/3`), 28 name a rock or the nest.
This is the mask/validator split working as designed: `selection.py` documents EAT as valid when *any*
entity is within reach, while the validator rejects an inedible *target*. The design intends the
organism to learn "siblings are not food"; but a rejection carries reward 0.0, so the memory it writes
is valueless and the same proposal recurs 689 times in 6,000 decisions.

### (c) The newborn has no positive food memory, and its retrieval is frozen

End-of-run memory banks (seed 152): founders hold 9–45 engrams including `eat <berry>` with reward
1.7–1.9 and salience 0.455–0.7; the newborn holds 3–4 engrams whose targets are *only* peers and the
nest, every one with reward 0.0.

Per-decision retrieval (`harness/memory_cue_probe.py`, seeds 151 and 152, live retrieval state resolved
to engram content):

| actor-seed | retrieved-target kinds × reward | positive food valence in retrieval | chosen target was among retrieved |
|---|---|---|---|
| 151/mochi-1 | food 1.7 ×1,351 · 1.8 ×784 · 1.9 ×128 · food 0.0 ×166 · peer 0.0 ×2,034 · nest 0.0 ×117 | **yes** | 16.3 % |
| 151/mochi-2 | food 1.8 ×1,178 · 1.9 ×543 · food 0.0 ×987 · peer 0.0 ×893 · nest 0.0 ×1,041 | **yes** | 3.6 % |
| 152/mochi-1 | food 1.7 ×87 · 1.9 ×39 · peer 0.0 ×2,983 · nest 0.0 ×43 | **yes** | 19.5 % |
| 152/mochi-2 | food 1.8 ×527 · 1.9 ×305 · peer 0.0 ×2,286 · nest 0.0 ×204 | **yes** | 12.9 % |
| 151/mochi-3 (newborn) | peer 0.0 ×2,289 · nest 0.0 ×180 | **no** | 1.5 % |
| 152/mochi-3 (newborn) | peer 0.0 ×4,321 · nest 0.0 ×95 · food 0.0 ×84 | **no** | 9.7 % |

Two things fall out. First, the newborn's retrieval channel **never carries a positively-rewarded food
engram**: everything it recalls is a peer or the nest at reward 0.0, plus — in seed 152 — 84 *food*
engrams at reward 0.0, i.e. failed eat attempts that taught it nothing. That is the direct mechanism
behind its raw `eat` ≈ 0.006 at contact. Second, the retrieved engram's target is the target actually
chosen in only **3.6–19.5 %** (founders) and **1.5–9.7 %** (newborns) of decisions: retrieval is not
selecting the target. It is the channel through which the eat head sees valence, and for the newborn
that channel carries none.

This reproduces, at play scale and without any authored berry, what the earlier E1/E1b/X′ work
already established: a newborn's eat head stays near zero (raw `eat` ≈ 0.006 at contact) until a
positive eat engram exists, and the newborn cannot bootstrap that on its own.

---

## 7. What is *not* a bug (audited explicitly)

| suspicion | measurement | verdict |
|---|---|---|
| Approach is validated but the motor never moves | paths resolve (len ≥1); executed approaches displace 0.320 m/tick, the full `walk_speed × interval` budget | correct |
| "11–22 % of approaches produce no movement" | the trace records position at the boundary *before* the interval a motor drives, so per-decision displacement lags one interval; motor-mode counts confirm continuous walking | **trace-attribution artifact, not a defect** (the analysis was corrected) |
| Approach at contact is rejected (`ALREADY_AT_TARGET`) | count = **0** across all 90,000 recorded decisions | the mask already prevents it |
| The gate leaves the motor running | exhaustion: 5,899/5,899 rows `stopped`, 0.000 m; rest: 2,671 rows, 0.000 m | correct |
| Physiology constants drift | measured per-verb deltas match the documented constants to ≤2×10⁻⁵ | correct |
| The mask causes the WAIT | at the reproduced frame the mask is all-true, `post_mask == raw`, and APPROACH wins | gate, not mask |
| The freeze is the controller choosing to stand | 70 % of free newborn decisions move the body; the proposals during gating are 89 % `approach` | gate, not choice |
| Food is unreachable / absent | mean nearest-food distance 1.7–2.8 m, ≈2.3–2.8 edibles perceived, 5–355 free decisions *at contact with food* per actor-seed | food is present and reached |

**One genuine defect was found — a presentation defect.** The Science panel printed
`Age: %d ticks` from `working_state.ticks_since_action`. That value is a **neural input** (the LOOK
repetition suppression in `selection.py` uses `ticks_since_action <= 1`). It advances only after a
*successfully executed* WAIT: a gated decision is attributed to the proposal instead, so the counter
resets to 0 for the entire episode (**5,893 of 5,899** gated decisions read 0). It is not an age of
anything. Fixed on `fix/science-panel-body-gate` by labelling the counter for what it counts (`Since action`)
and naming the active body gate beside it (`Body gate: exhausted (N ticks)`, `Body gate: resting
(N ticks)`), which is where the elapsed inaction genuinely lives. The value itself is untouched,
because changing it would change a brain input. The headless rest/execution validator gains a case
that asserts all three frames (exhausted, resting, ungated).

**Two design gaps are recorded rather than fixed**, because fixing either changes learning or
controller semantics, which this mission explicitly protects:

1. **Rejection carries no valence.** `rejected_not_edible` yields reward 0.0, so the organism cannot
   learn "peer ≠ food" — 689 identical rejections over 6,000 decisions.
2. **Manipulation reward is food-blind.** A successful PUSH pays +0.15 and moves a round berry 1.2 m
   away from the pusher. This is rare (10 successful pushes in 6,000 decisions, 8 of them on food),
   but it rewards exactly the action that removes the creature's next meal.

---

## 8. One narrow world-rule change, measured before and after

The audit's dominant sink is movement (75 % of founder spend) and the dominant freeze is the recovery
episode. Two authored pacing knobs were therefore tested on **the same five seeds**, in a probe that
mutated constants inside one experiment process only (`harness/pacing_probe.py`):

| variant | founder free | founder exh. | founder meals | newborn free | newborn exh. | newborn meals |
|---|---|---|---|---|---|---|
| **base (cozy-v2)** | 66.8 % | 14.9 % | 23.2 | 23.7 % | 68.6 % | 0.4 |
| exit threshold 0.25 → 0.15 | 79.7 % | 5.3 % | 28.4 | 32.1 % | 64.1 % | 1.4 |
| **movement cost × 0.6** | 73.6 % | 8.9 % | 22.0 | **37.6 %** | 52.7 % | **6.2** |
| recovery 0.0030 → 0.0045 | 76.8 % | 7.7 % | 19.7 | 49.9 % | 38.4 % | 6.2 |
| **movement ×0.6 + recovery 0.0045** | 75.3 % | 3.6 % | 26.2 | **52.0 %** | **38.8 %** | 5.2 |

The movement price is the decisive knob inside the probe: repricing the stride (and nothing else)
raised the newborn's free share from 23.7 % to 37.6 % and its meals from 0.4 to 6.2 per actor-seed,
while founder meals were essentially unchanged. Adding the faster recovery raised the newborn's free
share to 52 % and cut its exhaustion to 38.8 %. A lower gate-exit threshold was *worse* than either
on every newborn metric except episode count, so it was dropped.

### Verified through the shipped profile (and one honest correction)

The probe mutated constants inside one process; the profile path is the one that ships. Re-running the
same five seeds through `PopulationSession(..., care_profile="cozy-v3")`
(`harness/cozy_v3_run.py`, one run per seed, `cozy_v3.json`) gives:

| | cozy-v2 (audit) | probe `move+rec` | **shipped cozy-v3** |
|---|---|---|---|
| founder free | 66.8 % | 75.3 % | **75.0 %** |
| founder exhausted | 14.9 % | 3.6 % | **3.6 %** |
| founder meals | 23.2 | 26.2 | **28.7** |
| newborn free | 23.7 % | 52.0 % | **43.1 %** |
| newborn exhausted | 68.6 % | 38.8 % | **44.4 %** |
| newborn meals | 0.4 | 5.2 | **1.0** |

The activity effect reproduces; the feeding effect does **not**. Founder free time and exhaustion match
the probe closely, and the two founder seeds that were stuck in the starvation cycle (152 and 155) come
out with 34–51 and 16–18 meals and 0–6 % exhaustion instead of 27–50 %. But the newborn's meals come
out at **1.0 per 1,200 decisions** rather than the probe's 5.2 — on the same seeds, with the same
numeric configuration. Two reasons, both worth stating plainly:

1. the probe and the profile compute the movement term in a different float order
   (`0.02 × 0.6 × 0.25` versus `0.02 × (0.6 × 0.25)`), so the two runs diverge at the first decision
   whose sampled verb is decided by a near-tie. The stochastic action selector then sends the runs down
   different trajectories; the seeds are shared, the run is not bit-identical.
2. newborn meals are a lottery, not a stable effect. Per seed under cozy-v3 the newborn ate
   1, 3, 1, 0, 0 times. The probe's 5.2 was one draw of that lottery.

**Safe claim for cozy-v3:** it removes most of the *freeze* (newborn gated time 68.6 % → 44.4 %,
founders 14.9 % → 3.6 %) and it lets the founders that were starving recover. It does **not**
reliably make a newborn eat; feeding remains the frozen controller's problem and its meals stay in the
0–3 range per 1,200 decisions.

This is implemented on `feat/care-pacing-cozy-v3` as **`cozy-v3`, an opt-in care profile**
(`--care-profile cozy-v3`):

- `movement_expense_scale = 0.6` — prices only the movement part of an expense; basal and wait costs
  are untouched;
- `exhaustion_recovery_energy = 0.0045` — net +0.00275/tick outside the nest, so the 0.25-energy
  episode is 91 decisions instead of 200;
- the gate, its thresholds, the fatigue reflex, the economics, the controller and every neural input
  are unchanged.

**cozy-v2 remains the default** and is numerically identical: the older profiles resolve to the
historical constants, which is asserted in `tests/terrarium/test_care_pacing.py`. The change is a
product decision left to the author of the game, not something this diagnosis applied silently.

Verification through the shipped profile path (`harness/cozy_v3_run.py`, same five seeds, one run per
seed) is recorded in `artifacts/activity-audit-20261029/cozy_v3.json`.

---

## 9. Strongest safe claim, and what would falsify it

**Safe claim.** Under the frozen `mvp-0.11` controller and `cozy-v2`, the playtest's "standing and
staring" is the authored nonlethal exhaustion gate: a newborn that never successfully eats spends
≈70 % of its decisions immobilized in 200±11-decision episodes that follow ≈33 active decisions. It
does not eat because its eat head requires a positive food engram it never forms, because at contact
it retreats rather than eats, and because almost all of its rejected eat proposals name a sibling.
The chain perception → target → action → validation → motor → physiology is mechanically correct;
the only defect found is a misleading telemetry label. Repricing the stride and shortening the recovery
(cozy-v3) cuts the newborn's gated time from 69 % to 44 % and rescues the two starving founder seeds
without touching the controller — but it does not reliably make a newborn eat.

**Not claimed.** That the controller "wants" to move; that the creatures suffer; anything about
subjective experience; that cozy-v3 makes newborns self-sufficient (it changes the price of a stride
and the recovery rate, not what the organism decides, and its newborn meals are 0–3, not a stable
improvement); that the audit's five seeds are five independent replicates of one policy (they are five
runs of the same frozen weights — earlier work showed the newborn's early decisions can be
byte-identical across seeds).

**A correction this report carries against itself.** The first draft of §8 quoted the probe's newborn
meal figure (0.4 → 6.2) as the effect of the change. The shipped-profile verification gives 1.0, and
the per-seed spread (0, 0, 1, 1, 3) shows the probe value was a lottery draw, not a repeatable gain. The
probe row is kept in the table because it is what was measured then; the verified row is the one to
cite.

**What would falsify it.** (i) A run where a newborn exhausts *while* its raw eat probability at
contact is high and its target is food — that would move the cause to motor/target geometry rather
than valence. (ii) A newborn that forms a positive food engram yet still oscillates — that would move
the cause from valence to the at-contact mask interaction. (iii) A seed where founders exhaust despite
≥23 meals — that would move the cause from feeding rate to the economy itself.

---

## 10. Reproduction

```
cd artifacts/activity-audit-20261029
HF_HUB_OFFLINE=1 PYTHONPATH=../.. python harness/collect.py          # 5 seeds × 1200, traces
python harness/analyze_activity.py                                    # activity.json
python harness/summarize_activity.py                                  # summary.json (report tables)
python harness/reproduce_moment.py                                    # moment-seed42.json
python harness/pacing_probe.py                                        # pacing_probe.json
python harness/cozy_v3_run.py                                         # cozy_v3.json
cd ../.. && python -m pytest tests/terrarium/test_care_pacing.py -q
```

Traces are stored packed (`traces/seed-*.json.gz`, 5 files, ≈1 MB total).

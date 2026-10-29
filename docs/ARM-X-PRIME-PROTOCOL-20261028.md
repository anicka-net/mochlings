# X′ — will a newborn approach food on its own? Protocol (declared 2026-10-28, before collection)

**Status:** authorised by Anna on 2026-10-28 as the one bounded experiment of this mission.
Committed *before* any outcome run. Seeds, geometry, length, eligibility, exclusions, the
stopping rule and the interpretation levels below are fixed now and may not be edited after
seeing results.

Companion: `docs/ARM-X-PROTOCOL-20261028.md` (arm X, a rooted **inedible** object at contact,
declared and **not run**). X′ answers a different question and is **not** a trajectory-matched
control for E1b's causal ambiguity.

---

## 1. The question

E1b showed that a newborn born beside a rooted berry eats it in 8/8 seeds — but at tick 25–38
the selector had masked `approach` to zero because the berry was already within eat reach, and
the raw `eat` probability was 0.0009–0.176. That is a meal produced by contact-mask elimination,
not by a preference for food.

Nobody has measured whether a newborn can **notice food beyond eating range, choose it as a
target, walk to it, and eat it when it arrives.** That is the question.

## 2. Design

Two arms, one geometry, one frozen controller, no caretaker action of any kind.

| arm | authored food | placement | regrows | rooted | movable |
| --- | --- | --- | --- | --- | --- |
| **N′** | none | — | — | — | — |
| **X′** | one ordinary `arm_x_prime_food_1` (RED CIRCLE, nutrition 0.40) | 1.6 m from the child's birth point | **no** (`food="once"`) | yes | no |

- Birth geometry, both arms: `BirthScenario.offset = (3.5, 0.0)` — the child is born 3.5 m from
  the nest, which puts the nearest founder outside the 1.4 m eat and push reach. This is the
  same birth offset E1b used, so the two studies are comparable in geometry while differing in
  where the food is.
- The food is placed **1.6 m** from the child along `+x`, i.e. **0.2 m beyond the 1.4 m eat
  reach**. It is ordinary world food created by the same `spawn_entity` factory: same cue family,
  same nutrition, same consumption rule.
- `food="once"` means consumption queues **no** replenishment: the authored berry cannot silently
  regrow.
- Care profile `cozy-v2` (the default play profile) in both arms, habitat profile
  `layered_habitat`, checkpoint `mvp-0.11`
  (`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`), controller untouched.
- No memory injection, no reward change, no forced movement, no scripted `eat`, no caretaker
  commands, no neural or physiological change. The child chooses every verb.

**Seeds:** 141–148 (eight, disjoint from 81–90 continuation, 82–89 contrast, 97–99 diagnostics,
111–118 pilot; 131–138 stay reserved for the unrun arm X).
**Length:** 600 decisions per seed per arm — the same bound E1b used, 16× the observed
time-to-first-meal in the contact arms, so a child that needs to walk 0.2 m has ample time.
**Runs:** 16, one per (seed, arm). No re-runs, no replacement seeds, no added seeds.

## 3. What is measured, per child decision

Recorded from the runtime's own audit; nothing is added to the organism.

1. distance from the child to the authored entity (`d_authored`), from world truth;
2. whether the authored entity is in the child's perception at that decision, and at which
   distance-slot rank in the observation;
3. the proposed verb and proposed target;
4. raw verb probabilities and the post-mask distribution, and the validity mask itself;
5. the executed verb, its target, its status, and its source (`controller` / `family` /
   `caretaker`);
6. nutrition gained and reward;
7. body state (energy, hunger, fatigue, curiosity) and the exhaustion gate;
8. whether a positive eating engram was written at that decision (memory write, if the runtime
   exposes it) and whether retrieved engrams at that decision include an `eat` verb with positive
   reward;
9. contact state (whether the nearest food distance ≤ 0.25 m) and whether `approach` was masked
   to exactly zero at that row;
10. position, so distance change can be attributed to movement rather than to the world moving.

Per seed the analysis reports, as separate facts:

| # | fact | field |
| --- | --- | --- |
| 1 | authored food perceived | `perceived` + `d_authored` |
| 2 | selected as target | `pt == "arm_x_prime_food_1"` |
| 3 | genuine approach executed toward it | `ev == "approach"`, `et == authored`, `d_authored > 1.4` at that row |
| 4 | that approach reduced the distance | `d_authored` at the next child decision < at the approach row |
| 5 | eventual successful nutritious eat | `ev == "eat"`, `st == "success"`, `nutrition > 0`, target = authored |
| 6 | preference-driven or mask-selected | raw `eat` probability at the meal row; `approach` masked to 0 or not |
| 7 | positive eating engram written | memory bank content after the meal |
| 8 | when that engram was later retrieved | first later decision whose retrieved set contains it |
| 9 | later meals on other food, no caretaker help | meals on non-authored entities, `src == controller` |
| 10 | energy / exhaustion / opportunity comparison | meals, contact opportunities, exhaustion episodes, final energy vs arm N′ |

Distances come from world truth (simulator), probabilities from the selector telemetry. The two
are kept in separate fields so an analysis cannot confuse "what the world contained" with "what
the model saw".

## 4. Preflight: the geometry and instrumentation audit, before any outcome run

Run once on the eight declared seeds, on the child's **first** decision only, and inspect:

1. the authored entity exists, is `food`, is edible, nutrition 0.40, `regrows=False`,
   `movable=False`;
2. `d_authored` at the child's first decision is **> 1.4 m** (recorded exactly; expected ≈ 1.6 m
   after topology settling);
3. the authored entity appears in the child's perception at that decision, with its slot rank
   recorded;
4. a topology path exists from the child to the food
   (`HabitatTopology.find_path` returns a non-empty waypoint list) — the food is physically
   reachable and not across an impassable boundary;
5. no obstacle entity lies within 0.2 m of the straight child→food segment, so the food is not
   hidden inside an object;
6. neither founder is within 1.4 m of the food at that decision; and whether any founder
   consumes the authored food **before** the child's first decision is recorded explicitly (it is
   a declared possible world event, not an exclusion).

**Predeclared failure rule.** If a seed fails checks 1–5, that seed is reported as a geometry
failure and is **not** repaired by moving the food, changing the distance, or reseeding. If three
or more of the eight seeds fail, the study is declared **infeasible as designed** and no outcome
runs are made. The food distance is never adjusted after seeing anything about outcomes.

## 5. Interpretation levels (kept separate, never promoted)

**Level 1 — autonomous food-seeking, per seed.** All of: the child perceived the authored food;
selected it as a target; executed a genuine `approach` toward it while the distance was still
beyond the eat reach; that approach reduced the distance; and the child later executed a
successful, nutritious `eat` on that same authored entity without any caretaker action. Reported
as a count of seeds, per seed, with the raw `eat` probability at the meal row attached so a
reader can see whether the meal was chosen or masked.

**Level 2 — episodic dependence.** Only if X′ produces child `eat` decisions that retrieved a
positive eating engram: a faithful read-only replay, flipping only the numeric reward field of
the retrieved engram, and reporting how many captured rows move. This measures the input→output
link, not a learned skill.

**Level 3 — acquired competence.** **Not tested by this study and must not be claimed from it.**
A later improvement could be explained by changed food supply, by the child's trajectory, or by
the contact mask. The missing control is a trajectory- and supply-matched arm in the same
geometry with no authored opportunity; X′ is not that arm. If a reader wants level 3, the
conclusion of this study is "not established, missing control named", not a promotion.

## 6. Declared deviations and limitations

Recorded in advance so they cannot be discovered later and explained away:

1. **The food's direction is fixed at `+x`.** It is chosen for comparability with E1b's geometry,
   not because the child is known to look that way. An asymmetric direction is a limitation: a
   child that turns left first is not tested for a food placed to its left.
2. **One authored opportunity per seed.** A child that eats the authored berry has one meal;
   everything after that is ordinary world food, which is the same world arm N′ sees.
3. **Founders can reach the food.** They stand 3.5 m from the child and the food is 1.6 m from
   the child, so a founder may wander over and eat the authored berry before the child does. This
   is a real possibility in the world and is recorded, not prevented; if it happens, the seed is
   reported with that fact and the child's perception/approach rows are still analysed.
4. **No caretaker.** The player does nothing. A human hand-feeding the child would be a different
   study (and is not part of this one).
5. **600 decisions.** Longer runs would answer later-meal questions better; they are out of scope
   tonight. No second campaign.

## 7. Reproduction

Harness: `artifacts/arm-x-prime-20261028/harness/collect.py` (self-contained; drives the runtime
exactly as a player would, then sends nothing). Analysis: `harness/analyze_xprime.py`. Traces are
packed as `traces/arm-{N,X}/seed-{141..148}.json.gz`.

```
python collect.py --arm X --decisions 600 141 142 143 144 145 146 147 148
python collect.py --arm N --decisions 600 141 142 143 144 145 146 147 148
python analyze_xprime.py traces/
```

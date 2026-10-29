# Memory mechanism: is the outcome content doing the work, or the token composition?

**Status:** exploratory read-only counterfactual study. No live memory injection, no training.
**Data:** `artifacts/newborn-first-meal-20261027/memory-mechanism.json`;
captures `artifacts/newborn-first-meal-20261027/probe/captured-seed-{86,88}.json.gz`;
harness `artifacts/newborn-first-meal-20261027/harness/memory_mechanism.py`.

---

## 1. The question, and why the earlier probe was not enough

The Hungry Mochling study showed a large effect when successful-eating engrams were substituted
into recorded inputs. Two explanations survive that result:

1. the system uses the **content** of positive eating experience — the fact that this action
   previously *succeeded and paid* — to influence the next eating decision;
2. the effect is carried by something else about the memory tokens: their **count**, their
   **order**, their **cue identity**, or merely the **verb token** `eat`, i.e. a composition or
   attention artefact rather than outcome-dependent use.

The earlier probe compared "own memories" against "a donor's successful set" and "no memories".
That design cannot separate the two, because every substitution changed several things at once
(count, cue, verb, outcome, order). This study holds those fixed and varies only the outcome.

## 2. Design

**Subject:** seeds 86 and 88, the two seeds where a newborn ate inside the original window and
where positive eat engrams therefore exist in the recorded stream. Model inputs were captured over
1,500 decisions per seed (`memory_mechanism.py --capture`), keeping every row with an eat-verb
memory plus every 25th of the rest.

**Rows analysed:** two cohorts of 80 rows each (40 per seed, deterministically evenly spaced — no
outcome-based selection):

- **positive** — at least one retrieved engram is `eat` with positive reward;
- **failure_only** — retrieved engrams include failed `eat` attempts and no positive `eat`.

**Arms** (each row replayed once per arm; everything not named is *byte-identical* to the
recorded input — same batch, same body state, same working state, same caretaker vector, same
memory **count**, same memory **order**, same verb, same cue vector):

| arm | what changes | what it tests |
| --- | --- | --- |
| `own` | nothing | validates the forward pass against the recorded live result |
| `reward_flip` | all outcome fields of eat engrams flipped between the real success values (`reward 1.7`, `nutrition 0.35`, `status success`, …) and the real failure values (`reward 0`, `nutrition 0`, `status rejected_not_edible`) | does outcome content do the work? |
| `status_flip` | **only** `status` flipped (`success` ↔ `rejected_not_edible`) | is it the label rather than the value? |
| `reward_only_flip` | **only** `reward` flipped (`0` ↔ `1.7`) | is the numeric reward load-bearing on its own? |
| `cue_swap` | verb and positive outcome kept, cue vector / key / target replaced by the seed's other food cue | is it cue-specific or generic? |
| `order_reverse` | same set, order reversed | attention/order sensitivity |
| `non_eat_twin` | eat engram becomes a real-pattern `look` engram (verb + outcome both changed to in-distribution values) | is the verb token itself necessary? |
| `none` | empty set | reference only |

**Validity:** the `own` arm reproduces the recorded live probabilities with maximum absolute error
**5 × 10⁻⁵** across all 160 rows, so the replay is faithful and the counterfactuals start from the
real model state.

**In-distribution check:** both directions of `reward_flip` use values that occur in the recorded
stream of the same seed — failed eats with reward 0 and status `rejected_not_edible` are common
early, and successful eats with reward 1.7 / nutrition 0.35 are what the animal actually
experienced. Nothing privileged (no edibility flag, no nutrition truth) is added to any neural
input; only the runtime's own recorded outcome fields are varied.

## 3. Result

Median raw `eat` probability across 80 rows per cohort; "> 0.5" is the share of rows where `eat`
would be the model's majority choice.

**positive cohort** (a positive eat engram was retrieved):

| arm | median `eat` | rows > 0.5 | median \\|Δ\\| vs own |
| --- | --- | --- | --- |
| `own` | **0.0423** | 20 % | — |
| `status_flip` | **0.0423** | **20 %** | **0.0000** |
| `reward_only_flip` | 0.0027 | 12.5 % | 0.111 |
| `reward_flip` | 0.0013 | 6.3 % | 0.074 |
| `cue_swap` | 0.0259 | 20 % | 0.008 |
| `order_reverse` | 0.0253 | 21.3 % | 0.002 |
| `non_eat_twin` | 0.0005 | 0 % | 0.034 |
| `none` | 0.00002 | 1.3 % | 0.045 |

**failure_only cohort** (only failed eat attempts retrieved):

| arm | median `eat` | rows > 0.5 | median \\|Δ\\| vs own |
| --- | --- | --- | --- |
| `own` | 0.00003 | 0 % | — |
| `status_flip` | **0.00003** | **0 %** | **0.0000** |
| `reward_only_flip` | 0.0349 | 20 % | 0.035 |
| `reward_flip` | 0.0569 | 26.3 % | 0.057 |
| `cue_swap` | 0.00003 | 0 % | 0.0000 |
| `order_reverse` | 0.00003 | 0 % | 0.000003 |
| `non_eat_twin` | 0.0002 | 0 % | 0.0001 |
| `none` | 0.0003 | 5 % | 0.0004 |

## 4. Reading

Four candidate explanations were tested. Three separate cleanly; the fourth does not:

1. **Outcome content is load-bearing, and the numeric reward is the part that matters.** Flipping
   only `reward` moves the eat probability about as much as flipping every outcome field together
   (positive cohort median |Δ| 0.111 vs 0.074; failure_only 0.035 vs 0.057), in both directions:
   turning recorded failures into successes raises `eat` from 3 × 10⁻⁵ to 0.035, and turning
   recorded successes into failures drops it from 0.042 to 0.003.
2. **The status label does nothing.** Flipping `status` alone changes the eat probability by
   **exactly zero** in every row of both cohorts: median |Δ| **and** maximum |Δ| are both
   `0.000000` across all 160 rows. Whatever the model reads, it is not the string.
3. **Cue identity and order are nearly irrelevant at this level.** Replacing the cue vector with the
   seed's other food cue moves the median by 0.008 and leaves the > 0.5 share unchanged (the
   maximum row-level move is 0.151, so it is small, not nil); reversing the retrieval order moves
   the median by 0.002 (positive, max 0.225) and 0.000003 (failure_only). In the
   `failure_only` cohort `cue_swap` is structurally inert — `build_arms` swaps only positive eat
   engrams, so those rows have none and the arm is byte-identical to `own` by construction; the
   cue-specificity reading rests on the positive cohort alone. So the effect is
   not a cue-matching artefact, and it is not order/attention sensitivity of the kind the earlier
   insertion-order bug produced.
4. **A `look` engram does not carry the effect — but the verb is not isolated.** Converting the
   same engrams to a real-pattern `look` engram (verb *and* outcome changed together, to the
   look-typical reward 0.05) collapses `eat` from 0.042 to 0.0005 and the > 0.5 share to 0. That
   shows the effect is not carried by memory *structure* alone. It does **not** show that the verb
   token is necessary, because the arm changes the reward at the same time, and the
   `reward_only_flip` arm shows reward magnitude alone moves `eat` across nearly the whole observed
   range (positive cohort 0.0423 → 0.0027; failure_only 3 × 10⁻⁵ → 0.035). A collapse to 0.0005 is
   therefore fully consistent with a pure reward-magnitude story. The honest claim is: **the effect
   requires an `eat`-verb engram with a high reward; whether verb identity adds anything beyond the
   reward value is not established by these arms.**

So the evidence favours explanation **(1)** — outcome-dependent use of memory content — over a
composition/attention artefact, with the sharpening that "content" here means the **numeric reward
field** of retrieved `eat` engrams, with the status label, cue identity and order all ruled out
within this design.

## 5. What this does not establish

- **Not a claim about learning.** This is a read-only input→output measurement: the model's policy
  responds to the reward field of its retrieved memories. It does not show that this dependence was
  *acquired* from the checkpoint's training data rather than being an architectural prior over a
  numeric input, and it does not show that the organism "understands" the outcome. The training
  question would need a different experiment (a checkpoint with and without outcome-conditioned
  training), which is outside this study and outside the frozen-baseline constraint.
- **Not a claim about generality.** Two seeds, 160 rows, one checkpoint, one scenario, and the rows
  are newborns at food contact — the exact population the original study was about. Founder rows
  were not included in Part 4 (the earlier study's founder cohort behaved differently: the donor
  arm barely moved them).
- **The arms are coarse.** `reward_flip` and `reward_only_flip` both flip a single scalar 0 ↔ 1.7;
  the model may treat the field as a magnitude rather than a category, which this design cannot
  distinguish. Interpolation (0, 0.4, 0.8, …, 1.7) would be the next step and is cheap.
- **One interaction was not decomposed:** `reward_only_flip` leaves the recorded `nutrition_gained`
  untouched (0 while reward is 1.7 in the flipped-failure case), so a mild OOD combination exists
  in that arm. Since `reward_flip` (all fields consistent) gives the same direction and magnitude,
  the conclusion does not rest on the inconsistent arm.
- **No live memory injection is authorised or performed.** Every arm exists only inside a replay of
  recorded inputs.

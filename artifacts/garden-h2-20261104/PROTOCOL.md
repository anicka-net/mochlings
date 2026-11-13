# H2 — Memory ablation at a persistent plant (preregistered protocol)

Written 2026-11-04 **before** any result was read. Any change after this point is a dated
amendment below, written before the affected run.

Question, from `docs/GARDEN-PROTOCOL-H0-H6-20261031.md` §H2:

> Does the creature's choice depend on its memory at all?

This protocol sharpens H2 into the version the mission asks for: a *genuine* encounter that
actually produced an engram, with the plant surviving the harvest, a later contrast between the
remembered plant and a matched plant, and the choice measured with the observation **held fixed**
while the memory set is ablated or counterfactually replaced.

## Pinned artefacts

- Checkpoint `mvp-0.11`, sha256 `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`.
  The harness refuses to run if the loaded checkpoint's `checkpoint_identity` does not match.
- Garden branch head at run time (`garden/clean-20261103`), commit hash recorded in the results
  file.
- No retraining, no constant change, no code change under `mochi/`. The harness is measurement
  only; it uses `MochiCausalBrain.get_action_probabilities`, which is the existing audit path.

## Session and encounter

- `PopulationSession(seed=42, count=2, family_demo=True, garden_mode=g1_visible)`. The founders
  sit beside the nest and the garden plants adopt the two relocated berries' positions
  (`bush_terrace` ≈ (5.0, 12.2), `bush_terrace_2` ≈ (7.0, 12.5)), so a genuine encounter is
  reachable without authored placement.
- A **valid encounter** is a decision row where: the executed action is `EAT`, the target is a
  garden plant `P`, the action status is success, and a new engram was written with
  `target_id == P` and `reward > 0`. Recorded fields, not inferred.
- The first plant harvested this way is `A`; the other garden plant is `B`. Both survive
  (depletion is implemented by portion count, not by deleting the entity).
- If no valid encounter occurs within **900 simulated seconds**, the experiment reports
  "no encounter in 900 s" and stops. An empty result is a result.

## Probe (observation held fixed)

Immediately after the encounter the session is paused. For each of five authored offsets from
`A` — 0.4, 0.6, 0.8, 1.0, 1.2 units along the axis toward the nest — the harvesting actor is
placed at `A.pos + offset`, the probe observation is rebuilt through the real pipeline
(`habitat.get_observation(creature, extra_targets=peer views)`), and the following distributions
are computed for that **same observation**:

| condition | memory the network sees | external contact gating |
|---|---|---|
| `full` | the real retrieved set, in retrieval rank order | on |
| `minus_A` | `full` with every engram whose `target_id == A` removed | on |
| `replaced` | `minus_A` plus a matched engram from `B` (count restored) | on, over the replaced set |
| `none` | zero memory prefix | off |

`replaced` is only reported when an engram for `B` exists; otherwise the row is `not_available`,
which is itself recorded. `none` uses `force_disable_memory=True` (prefix zeroed *and* gating
off), so it is the honest memory-blind baseline rather than a partly-informed one.

## Statistics

Per placement, reported **separately** for raw (pre-mask) probabilities and post-mask
probabilities, and for the executed-style selection (argmax over masked logits, plus the target
validity mask applied exactly as the acting selector applies it):

1. Total-variation distance between verb distributions, `full` vs `none`, `full` vs `minus_A`,
   `full` vs `replaced`.
2. Whether the top-1 verb changes, and whether the selected target changes.
3. Top-1 verb, selected action, selected target id per condition, so a reader can see *what*
   the distributions actually preferred.

Aggregate over the five placements: fraction with a top-1 verb change and fraction with a target
change, per contrast.

## Controls recorded per case

Slot indices for A and B as the encoder assigns them; distance and angle of each plant in the
observation; the action mask (which verbs are legal at that placement); both plants' appearance
(shape, colour) and garden state (ripe / depleted); the probing actor's body state; the full
retrieved list with ids, ranks, similarities, target ids and valences; the number of engrams in
the bank; the engram 24-d vector of A and of B, their cosine similarity and the dimensions that
differ.

## Identifiability sub-test

Because both garden plants share `perceptual_features` (ripe = CIRCLE/GREEN), the only features
that can distinguish A from B in an engram are geometry (`dx, dy, dist`) and body state at the
time. The harness reports whether the 24-d vector for A and for B differ at all, and if so on
which dimensions — i.e. whether the vector *could* identify A, as distinct from whether the
network *uses* it.

## Decision rule (fixed before the run)

- If `full` vs `none` changes the top-1 verb in **< 5 % of placements** (and no target changes),
  the conclusion is: *"in this checkpoint, the choice at a persistent plant does not depend on
  retrieved memory"*. The garden's premise — that a remembered object gives a reason to act
  differently — is then unsupported and the design is revised before any H3–H6 data collection.
- If it changes in **≥ 5 %** of placements, the honest statement is *"retrieved memory changes
  the choice distribution at this observation, in this checkpoint"* — nothing stronger. It does
  not establish learning, and it does not establish that the change is *appropriate*.
- A `minus_A`-specific effect (change when A's engram is removed, no change when the count is
  restored with B's engram) is reported as a *suggestive* memory-of-A effect, and remains an
  interpretation until repeated across seeds; the mission allows a few deterministic matched
  cases, not a sweep.

## Known confounds, stated before measuring

- **Five placements, one seed, one actor.** This is a falsification probe, not an estimate of an
  effect size. Any positive result is a *possibility*, not a rate.
- **Authored placement.** Moving the actor to a fixed offset is world-state manipulation; the
  brain only ever sees the resulting observation, but the placement is chosen by the harness.
- **The plant is depleted during the probe** (one portion eaten), so the observation carries the
  consequences of the encounter in appearance too. `g1` renders depletion visibly; that is the
  point of the contrast, but it means "memory" and "appearance" are not fully independent here.
- **Retrieval rank is itself a variable.** Removing A's engram changes the rank order of the
  remaining engrams, and the transformer is order-sensitive; `replaced` restores the count but
  not necessarily the order. The per-condition retrieved lists are recorded so this can be
  checked rather than assumed.
- **One `full` set is one sample of retrieval.** If `full` does not contain A's engram at the
  probe observation, then the `minus_A` contrast is vacuous, and that is reported plainly
  instead of being interpreted as "memory does not matter".

## Amendments

### A1 — 2026-11-04, written before the 900 s data run

**Trigger.** A 20 s wiring test (cap 20 s, output written to `/tmp/h2-smoke.json`, never treated
as a result) confirmed the pipeline works end to end and produced a valid encounter with
`bush_terrace` at t = 0.8 s. In that run the bank held exactly one engram, so `minus_A` and
`none` were identical by construction, `replaced` and the identifiability sub-test were both
`not_available`. The numeric output of that run is discarded as wiring evidence; it is recorded
here because it was seen, and no finding is drawn from it.

**Change.**
1. The encounter phase continues until **both** garden plants have been harvested by the same
   probing actor (cap unchanged at 900 simulated seconds). If only one plant is harvested within
   the cap, that is recorded, and placements are taken only around the harvested plant with
   `replaced: not_available` — the experiment still runs.
2. Probe placements are taken around **A and around B** (five offsets each), so the contrast is
   matched in kind rather than only in count.
3. `replaced` now uses the *other* plant's engram, which the extended encounter phase makes
   available.
4. Each placement additionally records the encoder's observed slot list, the top-3 target slots
   with their entity ids, and whether each plant is present in the observation at that
   placement — so a reader can see whether the verb contrast is happening with the plant actually
   perceived.

**What does not change.** The conditions, the statistics, the decision rule, the pinned
checkpoint, the confound list and the stop rule are unchanged from the pre-data protocol above.

### A2 — 2026-11-04, written before the 900 s data run

**Trigger.** A second wiring test (cap 25 s, output `/tmp/h2-smoke2.json`, again never treated as
a result) showed that with a 25 s cap the bank had already filled to its 50-engram capacity and
the genuine harvest engram `eng_00000000` was **no longer in the bank**. The other 49 engrams
were `EAT`-rejections: 43 targeted `nest`, 7 targeted the second plant, all
`rejected_not_edible`, all reward 0. The harvest engram existed at write time (success, reward
1.8) and was gone by the probe. This is a property of the checkpoint's behaviour in this world,
not of the harness, and it is exactly the kind of thing H2 must surface rather than average away.

**Change.**
1. The **primary probe** happens immediately after the first genuine harvest (as in the original
   protocol), when the bank is still small; the eviction finding forced this back to the
   original design.
2. After the primary probe the actor's natural locomotion state (position, motor mode, velocity,
   target, waypoint list and index) is **restored**, so the continuation is the run the creature
   would have had, not a run from the harness's last authored placement.
3. An **eviction trace** is recorded: whether the harvest engram is present at the primary probe,
   the tick at which it leaves the bank, how many engrams were written between the probe and the
   eviction, and the bank size at eviction.
4. A **secondary probe** runs if the second plant is harvested within the cap, with the bank now
   large, around both plants. If it is not harvested, `secondary_probe: not_run`, recorded.

### A3 — 2026-11-04, written before the 900 s data run

**Trigger.** Implementing A2 exposed a sequencing mistake: the eviction trace *stopped the run*
at the moment the harvest engram left the bank (24.0 s in `g1`, 34.4 s in `g2` in the 900 s-cap
wiring runs, output `h2-results-g1.json` / `h2-results-g2.json`, since superseded). That made the
secondary probe unreachable, because A2 only allowed it after the second plant was harvested, and
the run never got that far. The mission asks for a *later* A-versus-B contrast; with the run
stopped at eviction there is no later state to measure.

**Change.**
1. The eviction trace is recorded **without stopping the run**: the run continues to the cap
   (or until it is paused for a probe), so the later state exists.
2. The **secondary probe runs at the cap regardless of whether the second plant was harvested**,
   around both plants, with the bank in its later state. Whether B was ever harvested is recorded
   (`plants_harvested`) rather than used as a gate. A contrast where B has only rejection memories
   is the honest later state and is more informative than skipping it.
3. The results of both runs made under the earlier sequencing are **superseded**: their primary
   probes remain valid (they ran before any change), but their secondary probe is `not_run` by
   construction and they are not the data run reported. Both are preserved under
   `h2-results-g1-wiring.json` / `h2-results-g2-wiring.json` rather than deleted.

**What does not change.** Conditions, statistics, decision rule, checkpoint pin, confound list,
and the stop rule ("a few deterministic matched cases") are unchanged.

**Interpretation guard.** The eviction finding is reported as a measured behaviour, not as a bug:
the bank evicts the weakest trace, ties broken by age (`mochi/memory/bank.py`), capacity 50 in
`mochi/terrarium/population.py`, and in this checkpoint failed EAT attempts are written at
roughly one per decision. If a genuine memory of a successful harvest cannot survive to a later
revisit, then "the creature remembers the plant" cannot be the mechanism by which the garden
gives it a reason to return — that is a finding about this checkpoint and this world, and it is
stated before the data run.

### A4 — 2026-11-09, written before the corrected target-head run

**Trigger.** Review of the harness found two defects in the *measurement*, not in the checkpoint:

1. `_target_top3()` called `brain.get_action_probabilities(observation)` a second time, without
   the active memory condition. Every condition therefore printed the target ranking of whatever
   memory the brain's own bank supplied in that instant, while the verb rows beside it belonged
   to the condition. In a `none`/`minus_focus`/`replaced` row the target columns could describe a
   different condition than the row they sat in.
2. The `replaced` condition appended an engram belonging to the *other* plant at rank
   `len(minus_focus)`. When retrieval supplied four memories, the projector
   (`max_retrieved_memories = 4`) truncated the appended engram, so `replaced` was byte-identical
   to `minus_focus`. The condition measured nothing while appearing to measure a substitution.

**Change.**

1. Target rows come from the **same result object** as the verb rows for that condition, and slot
   indices are mapped exactly as the runtime selector maps them (slot 0 = padding, entity slot
   *i* = `slots[i-1]`). No second forward pass is made.
2. `replaced` is a **controlled in-place substitution**: the retrieved focus engram keeps its
   slot and rank, and only its *recorded outcome* is flipped to `rejected_not_edible`
   (`reward = 0`, zero deltas). Perceptual vector, body vector, verb one-hot, `target_id`
   metadata and therefore the retrieval key are unchanged, so a difference between `full` and
   `replaced` is attributable to the remembered outcome alone. `perceptual_vector_identical`,
   `in_retrieval_budget` and `only_outcome_changed` are recorded per placement, and
   `replacement_effective` is true only when the intervention was inside the budget and moved
   the distribution.
3. A `target_tv` (total variation over the target distribution) and `target_top1_changed` are
   added to every contrast, so the target head is measured across conditions instead of printed
   once.
4. Corrected outputs are **new, versioned evidence**:
   `h2-results-g1-targetfix.json` and `h2-results-g2-targetfix.json`, carrying
   `evidence_version = h2-targetfix-20261109/1` and naming the superseded files. The originals
   `h2-results-g1.json` / `h2-results-g2.json` are left byte-unchanged. Their selected-target
   observations and the verb-level finding (memory changes the choice distribution at a fixed
   observation; the selected target is the nest, so the proposed EAT is refused) are not
   withdrawn: they came from the per-condition verb path, which A4 does not change.

**What does not change.** Checkpoint pin, seed, cap, placements, offsets, conditions, decision
rule, eviction trace and the conclusion guard.

**Pre-registered reading.** If `replacement_effective` is false at every placement, the
counterfactual is *not available* in this checkpoint/world and the report says so instead of
reporting a zero contrast as a result. If `target_tv > 0` at fixed observation, memory reaches
the target head; if `target_tv == 0` while `tv_raw > 0`, memory reaches the verb head only — which
is what the binding problem predicts.

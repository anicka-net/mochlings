# Independent scientific-method review of PR #23 — triage (2026-10-28)

**Reviewer:** an external Mistral-hosted model via Vibe (`VIBE_ACTIVE_MODEL=glm-5-3`, agent `ask`,
tools disabled), as an external second opinion on the research package rather than on the code diff.

**Model attribution, corrected 2026-10-28.** The alias `glm-5-3` is not in this machine's Vibe model
configuration, and the harness logged `Active model 'glm-5-3' is not in your configured models;
falling back to default model 'mistral-medium-3.5'` at the start of the run. The served model is
therefore **unverified** and was probably `mistral-medium-3.5`, not GLM-5.3. The review was
recorded as "GLM-5.3" when written; that attribution was wrong. The findings below were each
checked against the files before acceptance and do not depend on which model produced them — but a
reviewer whose identity cannot be verified is weaker evidence than one whose can, and the next
review of this package should pin and verify the resolved model from generation metadata, as
`docs/PR24-25-RUNTIME-REVIEW-20261028.md` does for the runtime diff.
**Bundle:** 188 KB, 16 files (eight research documents, six harness scripts, two test files), copied
flat into `/tmp/pr23-review` with a `HASHES.txt`; the prompt asked for a two-pass review (design
first, then results against the declared protocols) and seven named failure classes, with findings
sorted into launch-blocking / methodological / optional.
**Rule applied here:** every finding was checked against the actual files before being accepted.
Findings that did not survive that check are recorded as rejected, with the reason.

---

## Accepted and fixed

| # | finding | what was wrong | fix |
| --- | --- | --- | --- |
| A1 | the withdrawn mask claim still sat in the pilot's "Established" list (and in the design doc §0.2) | §4 said "the mechanism is the `approach` mask, not a preference for food" while the §3.2 amendment had withdrawn exactly that causal attribution (raw `eat` 0.969 at the meal row) | §4 now says the mask *renormalised* a 0.969 preference to 0.9849 on those rows, and is causally important only on the other contact rows where raw `approach` ≈ 1.0; the design doc §0.2 matches |
| A2 | "the verb token is necessary" was not isolated | `non_eat_twin` changes verb **and** outcome (reward 1.7 → 0.05) together, and `reward_only_flip` alone moves `eat` across nearly the whole range | §4 now claims only "an `eat`-verb engram with a high reward is required"; verb identity beyond reward is explicitly not established. Section heading changed from "Four things separate cleanly" to "Three separate cleanly; the fourth does not" |
| A3 | E1's exploration count contradicted itself (10/10 vs five seeds at tick 24) | wrong: measured again from the ten traces, exploration fired at tick 24 in **5/10** seeds (81, 83, 84, 89, 90), not in 82, 85, 86, 87, 88 | table row corrected to 5/10; the "not the deciding factor" argument now cites the pilot's 3-of-8 exploration rows, which is where it was actually measured |
| A4 | the memory study's preregistration was cited to pilot protocol §8, which does not exist (the protocol ends at §7) | `memory_mechanism.py` docstring claimed a §8 declaration | docstring now points at `docs/MEMORY-MECHANISM-20261027.md` §2 and the harness's own commit (both predate the analysis run) and says explicitly that it is not a section of the pilot protocol |
| A5 | "empty memory bank" at the first meal | at the pilot meal row (tick 25) the bank holds the failed-`push` engrams written at ticks 23–24; `mem_count`/`mem_eat_pos` at that row are 0, i.e. *nothing retrieved*, not *nothing stored*. Tick 25 is the first **collected** decision, the child's third decision | three documents now say "no engram retrieved (`mem_count = 0`, `mem_eat_pos = 0`)" and the pilot heading reads "first collected decision"; `docs/HUNGRY-MOCHLING-20261027.md`'s "tick 23 bank holds 0 engrams" was checked and is correct |
| A6 | arm B's contact count was misstated in the Established list | §4 said "zero contact opportunities"; §3.3 measured **7** | corrected, with the conclusion kept (7 opportunities, 0 meals) |
| B3 | E1's decisive numbers had no shipped provenance | the 1,005 opportunities, 105 proposals, nest-distance statistics and per-seed rates were computed ad hoc, not by `analyze_starter.py` | the harness now emits `contact_opportunities`, `eat_proposals_at_contact`, `meals_per_opportunity`, `median_distance_from_nest`, `meals_within_2m_of_nest` and a control arm denominator; re-run reproduces every published number |
| B4 | the predeclared "contested" category was silently redefined | protocol predeclared "a founder consumes the berry **before the child's first decision**"; the analysis implemented "founder consumed it, ever" | `analyze_starter.py` now reports both; the predeclared definition measured **0/10** (the child's first decision is tick 23, founders ate at tick 25+), the broader one **8/10**. Both stated in the E1 document |
| B5 | self-feeding §3 merged two mechanisms and mis-cited a section | the 86.5 %/38.2 % figures are pilot arm-A data (feasibility §3.3, not §4) presented inside a paragraph about the naturalistic continuation | labelled as arm-A data; retrieval gating and effect magnitude are now stated as separate mechanisms, with the counterfactual's 0.008 median cue effect cited as the magnitude evidence |
| B7 | `cue_swap` is structurally inert in the `failure_only` cohort | `build_arms` swaps only positive eat engrams, so those rows have none and the arm is byte-identical to `own`; the reported 0.0000 row was tautological | the harness now emits a `cue_swap_note` saying exactly that; the doc reads cue-specificity from the positive cohort only |
| B8 | post-hoc diagnostic arms cited without their status | §3.5 used §3.4's `move_object` result to "rule out" caretaker proximity without flagging that §3.4 ran after the primary block on disjoint seeds | §3.5 now calls it a post-hoc diagnostic that bounds a candidate rather than confirming a prediction |
| B9 | the "~21×" supply multiplier was the wrong ratio | it compared 8 pilot seeds against 10 natural-history seeds; the per-seed ratio is ≈407 vs ≈15.4 = **26×** | corrected, with both numbers shown and the 21× labelled as the wrong ratio to quote |
| C1 | `summarise` misaligned the median absolute change if any row lacked an arm | `zip(values, subset)` pairs a filtered list against an unfiltered one | now pairs each arm value with the same row's own value; a `max_abs_change_vs_own` field was added and two median conventions made explicit |
| C5 | ground-truth contact and the mask's contact condition are different events | a contact-opportunity row is not guaranteed to be a mask-active row | stated in the analysis harness comments and in the ecology document's confound audit |

## Rejected after checking

| # | finding | why it was rejected |
| --- | --- | --- |
| C2 | "status_flip 'exactly zero in every row' is not supported, only the median was shipped" | the claim survives and is stronger than the reviewer could see: re-running the analysis emits max |Δ| = **0.000000** in both cohorts, all 160 rows. The document now cites both median and maximum so the claim is auditable |
| B6 | "no-leakage is asserted, not auditable" | true of the *bundle*, not of the repository: the perception/selection sources are in `mochi/brain/` and the logging tests enumerate model inputs. This is a review-scope limitation, not a defect; no change made beyond noting it here |

## Accepted as limitations, not fixed in this PR

| # | finding | why it stays |
| --- | --- | --- |
| B1 | opportunity denominators and meal definitions differ between harnesses | `analyze_pilot` requires the proposed target to be edible; `analyze_starter`/`analyze_continuation` use nutrition only, and `analyze_continuation` omits the `source == controller` check (its numbers reconcile with the stricter recount, so no contamination). A single shared helper is the right fix and belongs in a follow-up that re-derives all rates at once — changing definitions inside this PR would silently rewrite published numbers |
| B2 | pooled decision rows treated as replicates | the primary outcomes use the seed as the unit; the pooled percentages (54.6 %, 86.5 %, 38.2 %) are mechanism illustrations. Per-seed ranges are the fix and are now partly present; full clustering is a follow-up |
| B4 (second half) | the E1 verdict override is a post-hoc departure from a fixed rule | kept as a departure, deliberately: both the mechanical verdict and the override stay visible, and the rule's defect is stated in §5 rather than hidden |

## Reviewer's strongest safe claim, and where it needed editing

The reviewer's summary paragraph is close to the documents' own claims. One clause was edited before
adoption: it said "the eat decision becomes far more likely when a positive eat engram is retrieved",
which merges retrieval gating with effect magnitude; the documents now keep those separate (see B5).
The rest — "existence proof about opportunity supply, not a feeding rate and not learning", "an
input→output dependence, not evidence of acquired skill", and "the authored meal's effect was not
located in the seeds that ate it" — is what the documents already say.

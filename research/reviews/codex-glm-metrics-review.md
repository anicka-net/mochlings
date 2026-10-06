# Independent review of GLM's metrics and historical-loader changes

Reviewer: Codex  
Date: 2026-10-06  
Previously reviewed head: `661e9c17fd1de6b62ff117e5553c087bb52a506d`  
Reviewed head: `5df9abf9cb86050cb40fe76019b994469a0c437b`  
Reviewed branch: `fix/review-metrics`  
PR #4 head at review completion: `661e9c17fd1de6b62ff117e5553c087bb52a506d`  
PR #4 state at review completion: OPEN, `mergedAt: null`

## Executive verdict

**REQUEST CHANGES** — Critical 0 / High 3 / Medium 5 / Low 1 / Nit 0.

This is a review of the five commits after the previous integrity pass:
`a9d7a6a`, `3b00f00`, `267b5ff`, `54535c2`, and `5df9abf`, covering 37
changed files. These changes are on a separate branch and are not currently
part of PR #4. The findings below apply to `5df9abf`, not to an assertion that
PR #4 has already acquired these regressions. No source fixes, result-file
changes, commits, pushes, or merges were performed during this review.

Several repairs are sound. The exploratory metric now distinguishes entity
IDs from engram IDs; deterministic probability comparisons no longer accept
an unchanged distribution just because the chosen verb looks appropriate;
the canonical gate requires sampling and rejection of the unknown obstacle;
evaluation overrides preserve caretaker and working state; the MLP harmful
memory rule now receives its required outcome fields. The random-control
training path now uses the final aggregated dataset, and explicit shuffle
generators remove a source of ambient randomness. Existing checkpoint
deserialization remains restricted.

However, the new historical loader reopens incomplete and partially applied
loads and can preserve a false verified-brain identity. The causal-use
fallback still awards full success to a memory-blind stochastic controller.
New result stamps do not bind the dataset contents or live model. The
re-evaluation script can overwrite deliberately preserved historical
measurements, and several newly revised scientific interpretations exceed
the measurements. Passing tests do not close these defects.

## Findings

### 1. Historical loading preserves a previous verified brain identity

Severity: High  
Area: Checkpoint identity and exact save continuation  
File(s): [mochi/brain/causal.py](../../mochi/brain/causal.py#L1031),
[mochi/terrarium/persistence.py](../../mochi/terrarium/persistence.py#L98)

Evidence: `load_historical_bridge_checkpoint()` changes the bridge modules
without clearing or replacing `brain.checkpoint_identity`. In contrast,
`load_weights()` explicitly invalidates this identity. I reproduced this
with a real `TerrariumSession` running the verified MVP-0.10 checkpoint:

1. Save the original session.
2. Copy its checkpoint to a temporary file and add 1 to
   `body_projector.proj.bias`.
3. Apply that file using the historical loader.
4. Restore the original save into the changed brain.

The altered file has a different SHA-256, but the brain retains the original
verified identity and restore succeeds. This is an actual successful restore,
not merely an inspection of metadata.

Why it matters: The save identity check now compares a stale attestation to
another stale attestation. It can claim exact continuation with a bridge
whose weights differ from the saved brain. Normal CLI launches still use the
strict loader; this regression is in the new programmatic historical path.

Recommended fix: Invalidate production checkpoint identity on historical
loads. Record historical source digest, migration/layout version, and any
initialized-module seed in separate research provenance. Only establish an
exact-continuation identity after the complete effective brain has been
verified; a layout port must not inherit an earlier brain's trusted identity.
Add the successful cross-weight restore reproduction as a regression test.

### 2. Historical loading accepts missing essential weights and mutates before validation completes

Severity: High  
Area: Checkpoint schema, failure atomicity, and scientific integrity  
File(s): [mochi/brain/causal.py](../../mochi/brain/causal.py#L985),
[mochi/brain/causal.py](../../mochi/brain/causal.py#L1024)

Evidence: The loader applies whatever modules happen to be present. A
production payload containing only a correct `ancestor_model_name` and
`ancestor_hash` is accepted successfully. It contains no trained bridge.
Missing essential modules are reported as filled from seeded initialization,
just like genuinely absent historical caretaker/working modules.

I also supplied a payload with a changed valid body projector and an invalid
late `target_entity_proj.weight` shape. Loading raised `RuntimeError`, but
the body weights had already changed. Query tensors use `copy_()` without
the strict loader's preflight shape/dtype/finiteness checks. If a brain is
reused, missing modules retain its previous values; they do not necessarily
retain seeded initialization as the documentation claims.

Why it matters: A truncated artifact can be accepted as a trained historical
controller, or a failed load can leave a hybrid controller. This recreates
the partial/random-weights problem repaired in the previous integrity pass.
`weights_only=True` prevents an unrestricted pickle load; it does not
validate the scientific meaning or completeness of the tensors.

Recommended fix: Define supported historical schemas and require all
era-essential projectors, heads, and query parameters. Allow only the
specifically documented later additions to be absent. Preflight every key,
tensor shape, dtype, finite value, and capability before mutation. Share the
strict loader's validation/migration implementation where possible, relaxing
only historically unavailable fields. Reject contradictory historical PUSH
capabilities and substituted reserved canonical filenames. Test metadata-only
payloads and late failures, asserting that weights remain unchanged on error.

### 3. The causal-memory metric still succeeds on a memory-blind stochastic controller

Severity: High  
Area: Scientific validity of causal-use metrics  
File(s): [mochi/grounding/closed_loop.py](../../mochi/grounding/closed_loop.py#L213),
[mochi/grounding/baselines.py](../../mochi/grounding/baselines.py#L150),
[research/milestones/mvp-0.7b-working-state-exploration.md](../milestones/mvp-0.7b-working-state-exploration.md#L147)

Evidence: `SimpleMLPController` has no `get_action_probabilities()` method, so
the evaluator takes the fallback: switch `memory_enabled` off, call
`decide()` again, and compare actions. That second decision uses an advanced
selector RNG. Its RNG and telemetry are not restored. The new probability
comparison tests exercise the other branch and do not cover this fallback.

I used the actual MLP/selector path with constant forward logits that ignore
all memory inputs and a selector wrapper that explicitly disables harmful
memory gating. With both memory routes absent, five 30-step episodes still
returned:

```text
causal_memory_use_rate: 1.0
causal_memory_use_count: 35
self_generated_memory_retrieval_count: 91
```

This fallback predates GLM's changes; it is an unresolved defect in the
updated metric and its new claim of rigorous comparisons across controllers.

Why it matters: Independent stochastic draws are being counted as causal
effects of memory. Counterfactual evaluation also changes future on-policy
behavior by consuming extra RNG draws. The revised MLP causal-use counts
cannot be interpreted as directional probability evidence. For Transformer
controllers, the aggregate uses full-versus-none post-mask probabilities,
which also include authored gating and must not be labeled purely neural
learning.

Recommended fix: Provide an MLP probability replay with explicit neural and
gating ablations, or compare decisions with matched pre-decision RNG/state
and restore all state afterward. Require the memory-blind stochastic control
to score zero. Recompute affected metrics after repair, and report neural
prefix effects separately from external gating effects.

### 4. Result stamps verify file bytes and sample counts, not the actual evaluation inputs

Severity: Medium  
Area: Cache correctness and reproducibility  
File(s): [mochi/experiments/mvp07b_pipeline.py](../../mochi/experiments/mvp07b_pipeline.py#L216),
[mochi/experiments/learned_mochling_acceptance.py](../../mochi/experiments/learned_mochling_acceptance.py#L186),
[mochi/checkpoints.py](../../mochi/checkpoints.py#L86)

Evidence: `suite_fingerprint` is just `{split: len(samples)}`. Model identity
comes from a hardcoded checkpoint filename, even though evaluation receives
an independent live `mod` object. There is no comparison between that
object's weights/configuration and the file being hashed.

In a temporary directory, I ran the actual `evaluate_offline_holdouts()` cache
flow with an evaluator spy. After the first evaluation, I changed the live
model and the sample's target label, leaving the checkpoint file and sample
count unchanged. The second call printed `stamp verified` and returned the
first result. The evaluator had been called only once.

Why it matters: Regenerating equal-sized datasets, changing working/caretaker
features, or evaluating retrained in-memory weights can silently reuse old
results while presenting them as verified. This is better than unversioned
caching, but does not establish that the reported metrics belong to the
current evaluated inputs.

Recommended fix: Hash canonical serialized sample contents, including
observations, memories, dialogue, and labels. Bind stamps to the evaluated
model's verified effective identity and evaluation configuration, rather
than merely hashing a neighboring file. Include historical layout/seed when
that changes effective weights. Test equal-size content changes and differing
live models with the same checkpoint file.

### 5. The default re-evaluation command overwrites preserved native-era evidence with an unseeded layout port

Severity: Medium  
Area: Historical evidence preservation and reproducibility  
File(s): [scripts/rerun_evaluations.py](../../scripts/rerun_evaluations.py#L54),
[scripts/rerun_evaluations.py](../../scripts/rerun_evaluations.py#L92),
[research/results/mvp-0.7a/MEASUREMENT_NOTE.md](../results/mvp-0.7a/MEASUREMENT_NOTE.md#L19)

Evidence: The measurement note explicitly preserves MVP-0.7a results as
native-architecture evidence because loading them into the present layout
changes behavior. Nevertheless, the new script defaults `RERUN_ONLY` to
`all`, calls `rerun_07a()`, and forces recomputation into those same historical
result paths. It does not recreate the native architecture.

The Childes and baseline constructors in `rerun_07a()` also omit an
initialization seed, although missing working projectors remain active. I
loaded the same actual `childes_mvp07a_bridge.pt` under two ambient Torch
seeds and observed a maximum verb-probability difference of **0.2122** over
eight test samples. The current result stamps do not record this seed or
layout. The corresponding MVP-0.7b baseline did not show this seed dependence
in the checked absent-caretaker observations; its missing caretaker token is
masked, so that distinction matters.

Why it matters: Following the new documented remeasurement workflow can
destroy the distinction that the preservation note was added to protect, and
replace it with results dependent on ambient initialization.

Recommended fix: Keep native-era result directories immutable. Write
explicitly requested layout-port evaluations to a separate directory, with
source SHA, architecture/layout, initialized modules, and explicit seed in
the provenance. Default the script to supported current-layout evaluations,
and test that native-era files remain byte-for-byte unchanged.

### 6. Zero contact states in Round 2 reflect distant LOOK loops, not demonstrated deadlock recovery

Severity: Medium  
Area: Scientific interpretation of distribution-shift recovery  
File(s): [research/milestones/mvp-0.7-online-experience.md](../milestones/mvp-0.7-online-experience.md#L133),
[mochi/grounding/rollout.py](../../mochi/grounding/rollout.py#L439)

Evidence: The updated report says zero Round-2 contact states demonstrate
that the policy learned to transition out of zero distance before teacher
disagreement. I replayed the actual Round-1 checkpoints through the collector
at seed 600 for 40 steps, the beginning of the reported Round-2 collection.
Both controllers performed one APPROACH followed by 39 LOOK actions:

| Controller | Nearest distance after initial APPROACH | Contact states | Loop states | Teacher disagreements |
| --- | ---: | ---: | ---: | ---: |
| Childes Round 1 | 2.8883 m | 0 | 38 | 40/40 |
| MLP Round 1 | 1.3284 m | 0 | 38 | 39/40 |

They did not encounter and escape contact in this replay. The report's
97.5–100% disagreement rates also contradict the explanation that the refined
policies rarely revisit disagreement states.

Why it matters: Avoiding a state through a distant stationary loop is not
evidence of learning a useful transition from that state. Contact-state
counts alone can make a degenerate controller look improved.

Recommended fix: Describe the observed distant LOOK loops and remove the
causal recovery inference. If claiming contact recovery, evaluate policies
from matched contact starting states and measure subsequent escape, useful
interaction, nutrition, and looping. Until then, the defensible claim is
reduced observed contact exposure, plus the separately measured final
controller survival rates.

### 7. The revised online report still mixes current measurements, historical geometry, and an unlabeled teacher trace

Severity: Medium  
Area: Scientific attribution and result-document consistency  
File(s): [research/milestones/mvp-0.7-online-experience.md](../milestones/mvp-0.7-online-experience.md#L31),
[research/milestones/mvp-0.7-online-experience.md](../milestones/mvp-0.7-online-experience.md#L66),
[mochi/experiments/online_learning.py](../../mochi/experiments/online_learning.py#L65)

Evidence: The new note says all pipeline numbers below were remeasured.
The geometry table still reports 244 Round-1 samples and 308 Round-2 samples;
the newly committed pipeline summary reports 308 and 316. The introductory
contact counts say 152–156, while the new table/summary say 152 and 148.
The Round-0 reward row says 0.0–0.1 although current summary values include
2.35 and 2.40 per episode.

Section 3 retains the old canonical trace with successful berry consumption
at ticks 6 and 10. Its source experiment constructs
`InformationLimitedTeacherBrain`, both in the current source and at the
original `a05ace4` commit. The final online pipeline does not regenerate that
trace. It is not identified as a teacher demonstration in this section.

As a separate diagnostic, I ran the current saved online Childes controller
through the current neural MVP-0.7b acceptance protocol: the gate failed and
nutrition was 0.0. This protocol differs from the historical teacher protocol;
it is not a matched replication of that historical trace. The attribution
finding follows directly from the source controller and unchanged artifact,
not from treating the two protocols as identical.

Why it matters: Readers can attribute a historical rule-based teacher's
foraging success to the newly trained neural controller, and cannot tell
which geometry and reward numbers describe the current experiment. This
undermines the new remeasurement and provenance claims.

Recommended fix: Label the old canonical trace as a historical teacher
reference, including source commit/controller identity. Mark historical
geometry separately or regenerate it from the new collected data. Generate
current tables from committed JSON and correct the claim that every number
below was remeasured. Preserve the historical artifacts with honest labels.

### 8. Matching the final dataset does not isolate pretraining as the cause of the survival difference

Severity: Medium  
Area: Pretraining-control design and causal wording  
File(s): [mochi/experiments/online_experience_pipeline.py](../../mochi/experiments/online_experience_pipeline.py#L157),
[research/milestones/mvp-0.7-online-experience.md](../milestones/mvp-0.7-online-experience.md#L54)

Evidence: Moving the random control onto `train_r2` fixes a real dataset
confound. But the pretrained controllers are constructed with seed 42 and the
single random control with seed 123. In the constructor, that seed controls
the bridge as well as the random ancestor, so bridge initialization differs
too. The random configuration also uses vocabulary size 50,257 versus the
actual Childes ancestor's 16,000; the six-layer/512-wide attention stack
matches. Vocabulary is not directly exercised by these text-free decisions,
so this is chiefly a configuration/provenance mismatch, not a demonstrated
behavioral cause.

The code comment says any gap is attributable to the random backbone, and
the revised report says language pretraining produces the dynamic policy.
One training initialization per condition and world seeds that reuse the
fixed ToyWorld layout do not identify that causal effect. The pretrained
baseline's survival failure is already acknowledged correctly.

Why it matters: Dataset parity supports a fairer observed comparison, but
does not establish that pretraining caused it. Training seeds and effective
initial weights remain alternative explanations.

Recommended fix: For this integrity pass, narrow the wording to the observed
Childes-checkpoint versus one random-control run under matched data. A causal
pretraining claim requires matching architecture/bridge initial weights and
training seeds, then replicated training runs. Do not add that experiment as
unrequested feature work merely to preserve a strong claim.

### 9. Rollout memory-bank restoration only runs on successful collection

Severity: Low  
Area: Exception-safe state management  
File(s): [mochi/grounding/rollout.py](../../mochi/grounding/rollout.py#L387),
[mochi/grounding/rollout.py](../../mochi/grounding/rollout.py#L529)

Evidence: The new prior-bank restoration is after the loops, without
`finally`. I attached a capacity-7 bank to an MLP and injected an inference
failure on the first rollout decision. After the exception, the brain still
owned the collector's capacity-50 bank, rather than the original bank.

Why it matters: A failed collection silently detaches the caller's episodic
state if the caller catches the error and continues. The successful-path
test does not cover the failure path.

Recommended fix: Restore the previous bank in `finally`, and add a one-step
injected-failure test. Scope the comment's side-effect claim to the bank;
collection also intentionally resets context, selector state, and telemetry.

## Scientific claim table

| Claim | Supported? | Strongest defensible wording |
| --- | --- | --- |
| 20 Hz continuous physics | Architecture preserved; this pass did not repeat scheduler timing | Fixed physics substeps remain in place. Prior server measurements support approximately 20 Hz under the measured workload; synchronous heavy cognition can reduce wall-clock cadence. The current Godot displacement check is a smoke test, not a scheduler measurement. |
| Episodic-memory causal influence | Yes for a demonstrated neural replay; aggregate metrics need repair and route separation | The pinned 0.7b rejection prefix changes raw neural probabilities in the canonical matched replay. Full-versus-none controller effects also include authored gating. MLP fallback causal-use counts are not valid evidence. |
| Caretaker perception | Preserved | Structured caretaker inputs remain neural sensory inputs. This delta correctly retains caretaker/working state during evaluation overrides. |
| Pointing responsiveness | Prior evidence unchanged | Controlled pointing changes target bias in sampled scenes. This pass added no reserved compositional holdout or new pointing measurement. |
| Language-conditioned motor grounding | Prior evidence unchanged | Matched-length prompt controls support trained colour-conditioned target routing in generated scenes. This pass did not establish broader language understanding or a new held-out split. |
| Grounded speech | No | Speech remains experimental ancestral generation conditioned on the trained sensory prefix, without next-token speech supervision. Godot's terminology is appropriately limited. |
| Hugging Face reproducibility | Yes for unchanged strict catalogue path; not established for historical ports/cached evaluations | Catalogue artifacts remain pinned to immutable revision and trusted expected digests. Historical loader state and metric stamps need the repairs above before claiming equivalent integrity. |
| Strict six-criterion 0.7b canonical gate | Yes for the actual pinned Childes trace | The current neural canonical trace samples/rejects the obstacle, forms/retrieves an engram, exhibits a raw neural probability effect, and gains 0.45 nutrition in Phase 1. Phase-2 novel-berry consumption remains absent. |
| Distribution-shift recovery from zero Round-2 contact states | No | Round-2 collection has zero contact states, including replayed policies stuck in distant LOOK loops. Final survival is a separate observation. |
| Pretraining advantage | Suggestive comparison, not identified causal effect | This final Childes run survives the fixed-layout window while this random-control run fails under matched training data. Bridge initialization and training-seed replication remain uncontrolled. |

## Executed verification and meaningful test gaps

Executed on CPU:

- Full pytest with local sockets permitted: **213 passed, 4 xfailed, 1 warning
  in 33.84 seconds**. The warning comes from converting a requires-grad tensor
  to a Python scalar in the new migration test; use `detach()`/`.item()`.
  An initial sandboxed run had six socket `PermissionError` failures; the
  unrestricted rerun above distinguishes these from code failures.
- Godot isolated validator: **tests 1–9 passed**; max observed displacement
  **0.0806 m**. Software-display V-Sync warning remains environmental.
- Recomputed 0.7b closed-loop comparison, 10 episodes × 50 steps for Childes,
  baseline, MLP, and teacher: **every committed non-latency metric reproduced
  exactly**. The stricter neural acceptance gate passed, gaining 0.45 nutrition.
- Recomputed the online final Childes closed loop, 5 episodes × 50 steps:
  **every committed non-latency metric reproduced exactly**.
- Ran the targeted identity, incomplete/late-load, cache, stochastic-memory,
  historical-seed, Round-2 distant-loop, and exceptional-bank reproductions
  described in the findings. All outputs went to temporary review locations.
- Searched repository Python loaders: the new and existing `torch.load()`
  call sites explicitly use `weights_only=True`; no unrestricted pickle
  loader was introduced.

The four xfails remain strict historical MVP-0.7a trace markers. They are not
newly hidden gameplay failures. Several acceptance/provenance tests still
validate committed JSON rather than executing the corresponding policy; the
independent policy replays above are separate evidence.

Meaningful missing regression coverage:

1. Historical loading after an already verified load, followed by save/restore.
2. Missing era-essential tensors, malformed late tensors, and zero mutation
   on a failed historical load.
3. Memory-blind stochastic controls and no RNG/telemetry mutation during
   counterfactual evaluation.
4. Equal-size but different dataset contents, different live models, and
   differing historical-layout initialization seeds in cache identity.
5. Default rerun behavior preserving native-era result bytes.
6. Matched contact starts that distinguish useful recovery from avoiding
   contact through distant stationary loops.
7. Collection failures preserving the caller's memory-bank attachment.

The complete training pipeline was not retrained during this review, and
offline comprehensive accuracy tables were not independently rerun in full.
Seed/configuration/training-data routing was inspected, and saved artifacts
were replayed as specified above. HF was not republished; its card,
catalogue, and release bytes were unchanged by this delta. Previously stated
limits on language/pointing generalization and synchronous cognition remain.

## Merge gate and handoff

Before incorporating `fix/review-metrics` into PR #4:

1. Make historical loading schema-specific, atomic, and incapable of retaining
   a stale verified identity. Keep deliberate layout-port provenance separate
   from production exact-continuation identity.
2. Fix the MLP counterfactual path, require a memory-blind stochastic controller
   to score zero, and recompute affected causal-use/trajectory results with
   neural versus external gating attribution.
3. Bind cached evaluations to actual sample contents and effective model
   identity/configuration.
4. Protect native historical result directories; make port measurements
   explicitly seeded and separately labeled.
5. Correct the zero-contact recovery and pretraining causal claims, label the
   teacher trace, and reconcile all tables with their declared source results.
6. Put rollout bank restoration in `finally` and exercise the failure path.
7. Run the new focused regressions, full CPU pytest, and isolated Godot checks
   on the resulting head; independently review that exact head.

No new features or HF republication are required by these findings. The
normal strict launch path and prior PR #4 repairs should remain intact.
Do not merge PR #4 as part of this handoff.

Local executed evidence at review time:
`/tmp/mochi-glm-review-pytest-unrestricted.txt`,
`/tmp/mochi-glm-review-godot.txt`, `/tmp/mochi-glm-review-repros.txt`,
`/tmp/mochi-glm-review-metric-repros.txt`, and
`/tmp/mochi-glm-review-remeasure.txt`. Temporary evidence may expire; the
reproduction inputs, outcomes, and repair requirements are curated above.

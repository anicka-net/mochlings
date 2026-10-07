# Independent re-review of GLM Phase 2

Reviewer: Codex  
Date: 2026-10-06  
Review input: `5df9abf9cb86050cb40fe76019b994469a0c437b`  
Reviewed head: `3d65e680cf6f2692f5380286dc1e1e55b22fd031`  
Branch: `fix/review-metrics`  
Scope: Phase 2 commit, its changed code, tests, documents and results, checked
against all nine findings in [the original metrics review](codex-glm-metrics-review.md).  
PR #4 remains a separate branch at `661e9c17fd1de6b62ff117e5553c087bb52a506d`, OPEN and UNMERGED.

## Executive verdict

**REQUEST CHANGES** — Critical 0 / High 2 / Medium 3 / Low 0 / Nit 0.

Phase 2 closes the originally reproduced successful-load identity loophole,
metadata-only acceptance, late tensor-shape mutation, stochastic causal-use
fallback, equal-size dataset/live-weight cache collision, default historical
result overwrite, and exceptional rollout-bank detachment. The revised
teacher attribution and the contact-recovery/pretraining caveats are materially
more honest. The stochastic negative control independently changed from 35
false causal events to zero, with 91 self-generated retrieval steps in both
checks. This is an actual correction, not a renamed metric.

However, malformed action capabilities still fail after loading weights and
before invalidating the previous identity. I reproduced a successful restore
of the original save into that altered brain. The historical loader also
checks, loads and records hashes from separate reads of a mutable path. Cache
configuration and policy-target replay remain incomplete, and the updated
closed-loop result disagrees with the retained pipeline summary. The fix log's
claim that all nine findings are completely closed is therefore premature.

No source repairs, result modifications, commits, pushes, PR changes or merges
were performed in this re-review. This new report is left uncommitted. The
original Sol audit and the previous Codex metrics review are preserved.

## Findings

### 1. Invalid action capabilities fail after mutation and preserve a false verified identity

Severity: High  
Area: Failure atomicity and save continuation identity  
File(s): [mochi/brain/causal.py](../../mochi/brain/causal.py#L1099),
[mochi/brain/causal.py](../../mochi/brain/causal.py#L1108)

Evidence: Tensor checks run before module application, but conversion of
`supported_verbs` into `ActionVerb` instances runs after every module/query
parameter has been applied. Identity is invalidated still later. The prior
identity remains intact when conversion raises.

Executed reproduction with a real MVP-0.10 `TerrariumSession`:

1. Save the verified session.
2. Copy its payload, add 1 to `body_projector.proj.bias`, and set
   `supported_verbs = ["look", "not-an-action"]`.
3. Load the copy through `load_historical_bridge_checkpoint()` and catch the
   resulting `ValueError`.
4. Verify that the body weights changed and the old checkpoint identity
   remains; restore the original save.

The restore succeeds. The successful-load regression test added by GLM is
valid and passes; it does not cover this failure path. Empty capability lists
are also not rejected before applying weights.

Why it matters: A failed loader can still leave a hybrid brain attested as the
previous verified artifact. This is the same exact-continuation violation as
the earlier findings, through an untested metadata failure instead of a
successful load.

Recommended fix: Convert and validate capabilities before all mutation;
reject unknown/empty/incompatible capability sets. Prepare other potentially
failing metadata and provenance before applying weights as well. Assert that
every failed load preserves weights, capabilities, identity and provenance,
including malformed capabilities. Re-run the original save/restore test with
this failure injected.

### 2. Historical digest verification and deserialization still operate on different byte snapshots

Severity: High  
Area: Checkpoint identity and provenance consistency  
File(s): [mochi/brain/causal.py](../../mochi/brain/causal.py#L1003),
[mochi/brain/causal.py](../../mochi/brain/causal.py#L1116)

Evidence: The helper calls `checkpoint_identity(path)`, then
`torch.load(path, ...)`, then `sha256_file(path)` after applying the weights.
These are three independent reads. The strict production loader already
captures one byte buffer and uses it for both identity and deserialization.

I copied the genuine MVP-0.10 artifact to a temporary reserved canonical
filename. A deterministic interleaving checked its valid digest, replaced
that path with a modified valid payload before `torch.load()`, and let the
historical loader continue. It accepted the replacement and applied its
modified body weights under the reserved filename. No repository checkpoint
was changed by this experiment.

Why it matters: The new canonical-filename guard can verify bytes A and load
bytes B. A further replacement can make provenance describe bytes C. A
post-load hash/read failure can also occur after state application, contrary
to the failure-atomicity claim. The usual strict gameplay launcher retains
its existing one-buffer protection; this finding concerns the historical
research path.

Recommended fix: Capture the file once. Derive its identity/digest from that
captured content and deserialize the same buffer with `weights_only=True`.
Construct provenance before mutation, without another filesystem read.
Regression-test atomic path replacement between verification and loading.

### 3. Effective-model stamps still omit selector settings that change closed-loop behavior

Severity: Medium  
Area: Cache correctness and reproducibility  
File(s): [mochi/checkpoints.py](../../mochi/checkpoints.py#L140),
[mochi/experiments/mvp07b_pipeline.py](../../mochi/experiments/mvp07b_pipeline.py#L257)

Evidence: Dataset contents and live weights are now hashed correctly, but
`model_config_fingerprint()` records only a small set of memory fields,
device and supported verbs. It omits the action selector's contact/reach
thresholds, `p_base`, curiosity/hunger/harmful weights, exploration cap, and
the ancestor's forward configuration.

I exercised the actual closed-loop cache with a spy evaluator and live MLP
objects. After storing results with `action_selector.p_max = 0.4`, I changed
it to 0.0. The effective digest stayed identical; the second evaluation
printed `stamp verified` and returned results for 0.4. Four controller
evaluations including the teacher occurred rather than the eight required
for two different configurations.

Why it matters: These stamps still allow stale behavioral and causal-use
metrics after changing the organism's selection policy. The new content and
live-weight regression tests close their specific collisions, but do not
cover the configuration claimed by the digest's documentation.

Recommended fix: Fingerprint all evaluation-relevant controller/selector and
ancestor forward settings. Reuse an explicit stable configuration serializer
where possible. Test that changing exploration and contact/reach parameters
invalidates the cache. Use the same configuration for actual decisions and
diagnostic probability masks.

### 4. Raw target changes can receive directional causal credit even when both policies still eat the same rejected object

Severity: Medium  
Area: Scientific validity and fidelity of policy replay  
File(s): [mochi/grounding/baselines.py](../../mochi/grounding/baselines.py#L273),
[mochi/brain/causal.py](../../mochi/brain/causal.py#L555),
[mochi/grounding/closed_loop.py](../../mochi/grounding/closed_loop.py#L53)

Evidence: The new MLP probability API, like the existing causal API, returns
`selected_target_id` from the raw pointer argmax. Actual selection applies
verb-specific reach/contact and null-target masks. The extracted directional
checker credits any target-ID change for a rejected memory.

Executed counterexample through the actual MLP selector:

- One rejected object is at 0.1 m; two other objects are at 3 and 4 m.
- EAT logits remain constant across memory conditions.
- Memory changes the raw pointer winner between the two out-of-reach objects.
- Probability replay reports `far_a` versus `far_b`; the directional checker
  returns true.
- Actual greedy selection proposes **EAT near in both conditions**, because
  both far objects are masked out. Neither condition avoids the rejected
  object. Bank and RNG state remained unchanged in the reproduction.

Why it matters: A change in an unused or invalid raw pointer choice is not a
directional change in the valid motor policy. The deterministic fix removes
stochastic false positives, but does not make raw-pointer target changes
faithful motor counterfactuals.

Recommended fix: Distinguish raw pointer outputs from final deterministic
policy selections. Apply the same target validity/null masking in replay as
in actual selection, without consuming exploration RNG. Give target-based
directional credit only for a valid policy effect consistent with the
retrieved outcome. Test out-of-reach pointer changes and unused WAIT targets.
Raw neural representation/probability effects can be reported separately.

Scope limit: I independently replayed the actual historical MLP checkpoint
for the committed 10 × 50-step benchmark. All non-latency metrics reproduced
exactly, including 280 aggregate/neural directional steps. The checked
masked-target counterexample did **not** occur in that recorded run. This
finding identifies a reachable invalid-input-pattern classification, not a
claim that its published 280 events have all been disproven.

### 5. Recomputed closed-loop metrics are not propagated to the pipeline summary

Severity: Medium  
Area: Scientific result consistency  
File(s): [scripts/rerun_evaluations.py](../../scripts/rerun_evaluations.py#L119),
[research/results/mvp-0.7/pipeline_summary.json](../results/mvp-0.7/pipeline_summary.json#L251),
[research/results/mvp-0.7/closed_loop_comparison.json](../results/mvp-0.7/closed_loop_comparison.json#L41)

Evidence: `rerun_07_closed_loop()` replaces only the comparison file.
`pipeline_summary.json.final_closed_loop_comparison` still contains the old
stochastic MLP count, **66**, while the new comparison and report say **144**.
The summary also lacks the new neural/gating attribution columns. These
files are presented as outputs of the same pipeline, without a distinct
historical-schema label on the summary snapshot.

Why it matters: Independent consumers get conflicting answers depending on
which committed result artifact they read. Removing the old stochastic
metric from one file does not remove it from the claimed pipeline evidence.

Recommended fix: Refresh the summary's closed-loop section from the same
recomputed results, or explicitly archive/version it as an older measurement.
Add a consistency check across the current summary, comparison and report.
No retraining is needed for this synchronization.

## Status of the nine previous findings

| Previous finding | Re-review status | Independently checked evidence / remaining limitation |
| --- | --- | --- |
| 1. Historical identity invalidation | Partial | Successful loads now clear identity and refuse old saves; malformed capabilities still allow failed loads to preserve a false identity. |
| 2. Essential schema and atomic loading | Partial | Metadata-only, malformed tensor and contradictory PUSH tests pass; capability parsing and filesystem reads still occur outside a complete pre-mutation preflight. |
| 3. Stochastic causal-use fallback | Original RNG defect fixed; replay semantics need work | The same real stochastic memory-blind control scores 0 instead of 35 false events, with 91 retrieval steps. Diagnostic bank reads are pure by default. Raw-pointer motor attribution has the counterexample above. |
| 4. Cache identity | Partial | Equal-size changed samples and changed live weights invalidate caches; selector configuration still collides. |
| 5. Historical preservation and seeds | Fixed in the reviewed script | Default runs only 0.7b; 0.7a port is opt-in, separately seeded, writes elsewhere and rejects the native directory. The full expensive 0.7a-port numeric evaluation was not run. |
| 6. Contact-recovery interpretation | Fixed by qualification | Distant LOOK loops and reduced contact exposure are explicitly distinguished from learned escape; no new escape experiment is claimed. |
| 7. Mixed eras and teacher attribution | Original labeling fixes confirmed; one derived artifact remains stale | Teacher trace and historical geometry are now labeled, corrected tables match their declared comparison inputs. The pipeline-summary snapshot still retains old causal metrics. |
| 8. Pretraining attribution | Fixed by qualification | Code/report explicitly call this a single-run comparison, with initialization/vocabulary/replication confounds. |
| 9. Exceptional bank restoration | Fixed | `finally` restores the caller's bank on injected inference failure; focused and full-suite checks pass. |

## Scientific claim table

| Claim | Supported? | Strongest defensible wording |
| --- | --- | --- |
| 20 Hz continuous physics | Architecture unchanged; no fresh scheduler measurement here | Fixed substeps and earlier scheduler evidence remain. Godot displacement is a smoke check and does not establish unconditional wall-clock cadence under heavy cognition. |
| Episodic-memory causal influence | Neural probability effects supported; motor target attribution needs correction | Memory prefixes change neural outputs; authored gating is now reported separately. Credit for raw invalid pointer changes is not proof of a valid motor-policy effect. |
| Caretaker perception | Preserved | Structured caretaker perception remains in the neural prefix; this phase adds no new embodiment claim. |
| Pointing responsiveness | Earlier evidence unchanged | Controlled pointing target bias is supported within previously tested generated scenes, without a new compositional holdout. |
| Language-conditioned motor grounding | Earlier evidence unchanged | Matched-length prompt controls support colour-conditioned routing; this phase adds no speech supervision or broader language result. |
| Grounded speech | No | Experimental sensory-prefix-conditioned ancestral continuation, with no next-token speech objective. |
| HF reproducibility | Strict catalogue path preserved; historical loader still has a byte-snapshot defect | Named gameplay artifacts remain pinned and checked. Historical guard/provenance must hash the actual captured bytes that are deserialized. |
| Stochastic memory-blind causal-use null | Supported | The original false-positive control now scores zero with both memory routes disabled and self-generated retrievals present. |
| Contact recovery | Not established | Reduced contact exposure and final survival are observations; distant LOOK loops do not demonstrate learned escape. The revised report now says this. |
| Pretraining advantage | Suggestive only | One Childes run outperforms one random-control run under matched data, with named remaining confounds. The revised report now says this. |

## Executed checks and meaningful gaps

- **Full CPU pytest:** 227 passed, 4 historical xfailed, no warnings,
  32.94 seconds, with local sockets allowed. The first sandboxed run failed
  only six socket-creation cases with `PermissionError`; those passed in
  the unrestricted run.
- **Godot:** framing/reconnect/bounds checks and all nine in-engine tests
  passed. Maximum observed client-snapshot displacement was **0.1209 m**,
  below the unchanged threshold. This run included concurrent CPU validation;
  it is not a new measurement of authoritative tick-start intervals. The
  software-display V-Sync warning remains environmental.
- **Actual MLP artifact replay:** all committed non-latency MVP-0.7b
  closed-loop metrics reproduced exactly, including aggregate/neural count
  280 and gating count 10. A probe checked the pointer-mask counterexample
  against this recorded trajectory and did not find it there.
- **Independent negative control:** 5 episodes × 30 steps using the real
  stochastic MLP/selector path with neural and gating routes disabled:
  91 self-generated retrieval steps; aggregate/neural/gating causal-use
  rates and counts all zero.
- **Targeted reproductions:** invalid capabilities caused changed weights
  plus retained identity and successful old-save restore; replacement after
  digest verification bypassed the historical canonical guard; changing
  exploration cap reused the stale cache; invalid raw target changes received
  directional credit despite identical actual greedy EAT actions.
- **Deserialization search:** changed/new and existing Python `torch.load()`
  paths remain explicit `weights_only=True`. No unrestricted pickle path was
  introduced. Restricted deserialization does not substitute for schema and
  identity validation.

Meaningful missing checks:

1. Unknown/empty capabilities and all metadata failures before zero mutation,
   including preserving the previous identity on a genuinely unchanged error.
2. One captured-byte snapshot across hash, deserialize and provenance, with
   path replacement/error injection.
3. Selector/ancestor configuration changes invalidating cached results.
4. Raw versus valid final target selection in counterfactual replay, including
   unreachable candidates and WAIT's unused target head.
5. Current result-summary/comparison consistency after remeasurement.

The new test named `test_mlp_causal_evaluation_is_deterministic` uses a
`ScriptedBrain`, so its name overstates the actual controller coverage; the
independent actual-MLP probes above provide additional evidence. No training,
HF publication, complete offline remeasurement, full 0.7a-port evaluation or
new wall-clock scheduler benchmark was performed in this pass.

## Merge gate

Before incorporating this branch into PR #4:

1. Move capability and provenance preparation into a complete preflight;
   assert zero mutation for all failed historical loads.
2. Hash and deserialize one captured checkpoint byte buffer.
3. Include effective selection/forward configuration in cache identities.
4. Make replay target selection faithful to valid motor policy and narrow
   target-direction attribution accordingly; retain raw effects separately.
5. Synchronize or explicitly version the pipeline summary and comparison.
6. Add the counterexample regressions above, then run CPU pytest and the
   isolated Godot validator on the resulting exact head for independent review.

These repairs require no new Mochling feature, speech training, or HF
republication. PR #4 remains open and unmerged; its branch was not altered.

Local execution evidence at review completion:
`/tmp/mochi-glm-phase2-pytest-unrestricted.txt`,
`/tmp/mochi-glm-phase2-godot.txt`, `/tmp/mochi-glm-phase2-repros.txt`,
`/tmp/mochi-glm-phase2-metric-check.txt`,
`/tmp/mochi-glm-phase2-real-mlp-trace.txt`, and
`/tmp/mochi-glm-phase2-negative-control.txt`. Temporary files may expire;
inputs, measured outcomes and recommendations are curated in this report.

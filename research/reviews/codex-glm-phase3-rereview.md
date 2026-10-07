# GLM third-pass independent re-review

Reviewer: Codex

Date: 2026-10-07

Previous reviewed head: `3d65e680cf6f2692f5380286dc1e1e55b22fd031`

Reviewed head: `c2152188bed3a69b9b2aa123925f5145326e4940`

Reviewed branch: `fix/review-metrics`

Review scope: the complete new commit and closure of the five findings in
[the phase-2 review](codex-glm-phase2-rereview.md), including independent
checkpoint, cache, probability-replay, result-consistency and runtime smoke checks.

PR #4 is a separate branch, `fix/mvp-0.10.1-integrity`, still at
`661e9c17fd1de6b62ff117e5553c087bb52a506d`. GitHub reports it OPEN,
non-draft, and UNMERGED (`mergedAt: null`). It is the only open PR.
The GLM changes have not been incorporated into that PR. This review applies
to `c2152188...`, not to a hypothetical combined PR head.

## Executive verdict

**REQUEST CHANGES** — **Critical 0 / High 0 / Medium 2 / Low 1 / Nit 0**.

The two High checkpoint-loading defects from the previous review are closed.
Malformed capabilities now fail before weights or identity change, and the
historical loader verifies, deserializes and records provenance from one
captured byte snapshot. The exact old raw-pointer false-positive example is
also fixed, selector settings now invalidate cached results, and the pipeline
summary agrees with the comparison JSON. Independent execution produced
**235 passed, 4 xfailed** and a passing isolated Godot validation.

The remaining issues concern research integrity under supported nondefault
configurations. Equal tensor weights still share a cache identity despite
different Transformer forward configuration and measurably different policy
outputs. Probability replay also applies different verb-validity thresholds
from the acting selector when those thresholds are configured. These are
concrete gaps in the previous cache/replay findings, not evidence that the
recorded default-configuration MLP metrics are false: those reproduced in this
pass. One report still contains numbers contradicted by the newly committed
results. No new training, feature work or HF publication is needed to close
these findings.

## Findings

### 1. Transformer forward configuration is still absent from cache identity

Severity: Medium

Area: Cache correctness and scientific reproducibility

File(s): [mochi/checkpoints.py:140](../../mochi/checkpoints.py#L140),
[mochi/experiments/mvp07b_pipeline.py:260](../../mochi/experiments/mvp07b_pipeline.py#L260)

Evidence:

`model_effective_digest` hashes the live state dictionary and the supplied
configuration fingerprint. The latter now includes selector settings, but
does not include `MochiCausalBrain.model.config`. Forward configuration such
as GPT-2's `layer_norm_epsilon` is not a tensor in the state dictionary.

Independent reproduction used two CPU brains built through the supported
`config=GPT2Config(...)` constructor, identical architecture and seed 42,
then explicitly copied all of A's tensor state into B:

```python
common = dict(vocab_size=32, n_positions=64, n_ctx=64, n_embd=32,
              n_layer=1, n_head=2, resid_pdrop=0, embd_pdrop=0,
              attn_pdrop=0, bos_token_id=0, eos_token_id=1)
a = MochiCausalBrain(config=GPT2Config(**common, layer_norm_epsilon=1e-5), seed=42)
b = MochiCausalBrain(config=GPT2Config(**common, layer_norm_epsilon=1e-2), seed=42)
b.load_state_dict(a.state_dict())
```

Observed:

- Every state-dictionary tensor was equal.
- `model_config_fingerprint(a) == model_config_fingerprint(b)`.
- Their `model_effective_digest(..., extra=model_config_fingerprint(...))`
  values were equal.
- On the same observation, maximum reported verb-probability difference was
  **0.0772**.
- Through the actual `evaluate_closed_loop_comparison` cache path, a counting
  evaluator ran four times for A (three controllers and teacher), then zero
  times for B. B's call returned A's cached `layer_norm_epsilon=1e-5` result
  while B actually used `1e-2`.

The counting evaluator establishes cache reuse; the independent forward
passes establish that this is a behavior-changing configuration difference.
The existing selector-change test does not cover it. The fingerprint also
looks for a top-level `context_max_tokens`, whereas this brain stores the
limit at `context.max_tokens`; no separate dialogue-cache failure is claimed
here because the current closed-loop evaluator resets text context.

Why it matters:

The stamp can call results "verified" while returning measurements from a
different forward computation. This matters for the custom-config/random
Transformer research pathway even though strict named-checkpoint gameplay
does not normally vary this setting. The function's claim to include
prefix/forward configuration is broader than its implementation.

Recommended fix:

Include the ancestor's forward configuration in a canonical fingerprint,
alongside the existing selector and encoder settings. Add a cache regression
using two legitimate configurations with equal tensor state: unchanged
configuration must reuse the cache; changed forward configuration must
recompute. Read the actual context-limit field if it is intended to be part
of the fingerprint, and invalidate old stamps when changing their schema.

### 2. Probability replay still uses default verb thresholds instead of the acting configuration

Severity: Medium

Area: Fidelity of policy replay and memory-effect attribution

File(s): [mochi/brain/causal.py:550](../../mochi/brain/causal.py#L550),
[mochi/grounding/baselines.py:269](../../mochi/grounding/baselines.py#L269),
[mochi/brain/selection.py:202](../../mochi/brain/selection.py#L202)

Evidence:

Both `get_action_probabilities` implementations call
`compute_valid_action_mask` without passing the selector's configured
`contact_threshold` or `reach_distance`. Actual selection supplies both.
The new target-mask helper does receive those configured values. Thus replay
can choose a verb using one physical rule and choose its target using another.

The independent reproduction used one entity `near` at distance **0.1**,
`reach_distance=0.05`, `p_max=0`, constant EAT logit 20 and LOOK logit 10,
with the other logits -20. The target head favored `near`. In **both** the
MLP and causal brain:

| Output | Verb | Target | EAT valid? |
| :--- | :--- | :--- | :--- |
| `get_action_probabilities` | EAT | null | true |
| Actual greedy `decide` | LOOK | `near` | false |

Replay used the default 1.0 reach for its verb mask, then the configured 0.05
reach for its target mask. This is an actual action mismatch, independent
of stochastic exploration. Changing the contact threshold has the analogous
source-level discrepancy.

Why it matters:

The scientific harness consumes the replay's post-mask probabilities and
selected target as evidence about the valid motor policy. Under a supported
configured selector, that replay describes a different policy. The default
recordings do not exercise this difference, so their passing replay tests
do not establish configuration-independent fidelity.

Recommended fix:

Pass the acting selector's contact and reach settings into the verb mask in
both replay implementations. Add regression tests comparing replay with
actual greedy selection under nondefault thresholds while proving that
replay leaves RNG and memory state unchanged. Keep WAIT's null-target
behavior and the raw-pointer diagnostic separate. Prefer sharing the same
deterministic selection logic where necessary to prevent further divergence.

### 3. The online-experience report still contradicts the refreshed results

Severity: Low

Area: Scientific reporting consistency

File(s): [research/milestones/mvp-0.7-online-experience.md:203](../milestones/mvp-0.7-online-experience.md#L203),
[research/reviews/FIXES.md:284](FIXES.md#L284),
[research/results/mvp-0.7/closed_loop_comparison.json](../results/mvp-0.7/closed_loop_comparison.json),
[mochi/reporting/provenance.py:101](../../mochi/reporting/provenance.py#L101)

Evidence:

The newly committed comparison and synchronized summary record
`baseline_final.causal_memory_use_count=72`. The report's explanation still
says **66**. The fix log says the 0.7 report numbers are unchanged despite
this change in the comparison.

The report presents its sections 4–6 as re-measured, yet its latency row
still says childes **45.09 ms**, baseline **46.67 ms**, random control
**84.86 ms**, and teacher **0.05 ms**. The current comparison records
**37.83 / 38.85 / 72.36 / 0.08 ms**, respectively; its MLP value is
**0.70 ms**, versus **0.68 ms** in the report. The runtime discussion
repeats the old childes/baseline numbers without identifying a separate
measurement run. Latency naturally varies between runs; the problem is
attributing old measurements to a table linked to different authoritative
results.

`verify_mvp_07` checks whether several formatted accuracy strings and a
survival string occur anywhere in the document. It does not validate these
causal counts or latency rows. Thus `test_mvp_07_report_provenance` passes
while these contradictions remain.

Why it matters:

Synchronizing two JSON artifacts is useful, but it does not finish the
reporting-integrity repair while the published interpretation cites a
different aggregate count and unlabeled older measurements.

Recommended fix:

Refresh the affected table, footnote and runtime discussion from the same
comparison artifact, or explicitly preserve and label a distinct historical
measurement. Correct the fix log's "unchanged" claim. Extend the provenance
check to validate the specific model/metric entries affected here rather
than merely finding their formatted values anywhere in the report.

## Closure of the five previous findings

| Previous finding | Status at this head | Independent evidence |
| :--- | :--- | :--- |
| Malformed capabilities mutate before failure | Closed | Actual MVP-0.10 session; checkpoint copy with body bias +1 and invalid capability; load raises, every brain tensor and verified identity unchanged, original save restores legitimately. |
| Historical loader reads a mutable path repeatedly | Closed | Canonical MVP-0.10 filename replaced with modified weights after capture; exactly one capture, original weights applied, provenance SHA `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922`, successful historical load clears gameplay identity. |
| Cache lacks selector configuration | Concrete selector case closed; forward-configuration coverage incomplete | Matching settings reused cache; p_max 0.40 → 0 forced eight total controller evaluations across the initial and changed runs. Equal-weight/different-ancestor-config cache collision remains finding 1. |
| Raw invalid-pointer changes receive directional credit | Exact counterexample closed; configured replay remains incomplete | Memory flips the raw pointer between two far objects; both replay and actual greedy policy select EAT-near, directional credit false, bank/RNG unchanged. Configured verb-threshold mismatch remains finding 2. |
| Pipeline summary retains obsolete causal metrics | Closed | `final_closed_loop_comparison` is exactly equal to the current comparison JSON, including attribution fields; re-measurement marker present. Script updates both from the same result object. Report inconsistency is finding 3. |

The earlier historical-loader protections remain: required-era schema,
tensor preflight, rejection of contradictory historical PUSH capability,
and separation of layout-port provenance from strict gameplay identity.
No unrestricted deserialization was introduced in this delta:
the changed historical path uses `torch.load(BytesIO(content),
map_location="cpu", weights_only=True)`.

## Independent test and measurement evidence

- Full CPU suite: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v` →
  **235 passed, 4 xfailed in 29.37 s**, no pytest warnings.
- The four strict xfails remain historical MVP-0.7a acceptance failures:
  formation/retrieval, causal replay, physiological consequence, and novel-ID
  generalization. They were not broadened in this commit. They preserve a
  failed old baseline, rather than waive the current MVP-0.7b gate.
- Isolated Godot wrapper:
  `HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh` → exit 0,
  framing/reconnect/frame-bound/drag-cleanup check passed and **all nine
  playtests passed**. Software-display V-Sync warning was environmental.
- Godot's maximum observed snapshot displacement was **0.0806 m**. This is
  a movement smoke check, not a new scheduler-cadence measurement or proof
  of trained speech grounding.
- Actual historical MVP-0.7b MLP: **10 episodes × at most 50 steps**,
  seeds 100–109, existing checkpoint, no retraining. All non-latency metrics
  exactly matched the committed JSON. Independently traced aggregate and
  neural directional counts were **300 / 300**. Target-only credited
  changes with identical final greedy actions: **0 / 0** in that replay.
- A stochastic but memory-blind MLP negative control, with both memory
  influence routes explicitly disabled, had **91 self-generated retrievals**
  and **zero aggregate, neural or gating causal-use events**. The null test
  is therefore non-vacuous.
- The canonical path replacement, malformed-capability/save restore,
  selector-cache, forward-configuration-cache, configured replay, and JSON
  synchronization reproductions were executed separately from the suite.

Local execution logs are under `/tmp/mochi-glm-phase3-*`; they are not
durable repository artifacts. The reproduction procedures and decisive
outputs are recorded above so this report does not depend on those logs.

## Scientific claim table

| Claim | Supported? | Strongest defensible wording |
| :--- | :--- | :--- |
| 20 Hz continuous physics | Existing architecture preserved; no new wall-clock benchmark in this pass | Runtime uses fixed physics substeps. The previous actual-server scheduler measurements remain the cadence evidence; synchronous heavy cognition can reduce wall-clock progress. Snapshot displacement alone does not establish 20 Hz. |
| Episodic-memory causal influence | Supported for tested deterministic replays, with route attribution and configuration caveat | Retrieved content changes neural-prefix policy outputs; authored rejection gating also changes valid action probabilities. The aggregate metric includes both. The tested MLP default replay reproduces; finding 2 limits claims across selector configurations. |
| Caretaker perception | Existing implementation preserved | Structured caretaker percept is an input to a trained prefix projector; no new embodiment mechanism was added here. |
| Pointing responsiveness | Existing narrow evidence preserved | Learned target bias can respond to pointing; this pass adds no evidence of a distinct attention mechanism or held-out compositional generalization. |
| Language-conditioned motor grounding | Existing constrained routing result preserved | Matched text interventions can bias motor target probabilities in the evaluated synthetic task; no new language-generalization experiment was run here. |
| Grounded speech | Not established | Godot confirms dialogue delivery and nonempty ancestral generation conditioned on the multimodal prefix. There is no supervised speech objective or semantic grounded-speech validation. |
| Hugging Face reproducibility | Strict named gameplay path preserved; historical byte-snapshot flaw now closed | Named artifacts use pinned release/expected digests. The research loader now binds identity, payload and provenance to the same captured bytes. This pass did not republish HF or re-audit the remote card. |
| Cache proves same evaluated computation | Incomplete | It now binds live weights, sample contents and selector settings, but still omits ancestor forward configuration. |
| Pretraining establishes the closed-loop advantage causally | Not established | Existing wording appropriately treats it as a single-run comparison with seed/vocabulary and other control limitations. No additional training/control experiment was performed here. |

## Meaningful test gaps

1. Equal live tensor state with different legitimate ancestor forward
   configuration must invalidate the actual evaluation cache.
2. Replay must agree with greedy acting policy under nondefault contact/reach
   settings in both causal and MLP controllers; assert RNG/bank purity too.
3. Provenance checks must cover the changed model-specific causal counts and
   latency rows, not just occurrence of number strings.

The actual Childes/baseline 0.7b multi-episode benchmark, complete online
training, and full opt-in 0.7a layout-port experiment were not repeated in
this pass. No new claim about their training or generalization follows from
the test count. No new real-time heavy-cognition cadence measurement was
performed; the limitations in the earlier runtime report still apply.

## Exact merge gate and repository handoff

1. Close findings 1 and 2 with focused executed regressions, and reconcile
   the reporting inconsistency in finding 3. Preserve this review and the
   previous reviews as historical evidence.
2. Run the full CPU suite and isolated Godot wrapper on the resulting head.
   Recompute only measurements affected by the repaired behavior, and bind
   any reused results to a matching complete stamp. No retraining or HF
   publication is required by these findings.
3. Incorporate the accepted repair commits into the existing PR #4 branch
   through the authorized repository workflow; review and test the actual
   combined PR head. A review of this separate branch cannot approve an
   unseen combined head.
4. Keep PR #4 **OPEN and UNMERGED** for the requested independent final
   re-review. Do not start MVP-0.11 or add features.

This pass changed no source, test, milestone, checkpoint or prior review
file. Only this new review file is left uncommitted. No commit, push, PR
comment, branch incorporation or merge was performed.

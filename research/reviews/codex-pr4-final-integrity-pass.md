# Codex PR #4 final integrity pass

Reviewer: Codex
Date: 2026-10-05
Reviewed input head: `c85bb64a567a83716b90323a43235ee39a9f5e02`
Resulting code head: `9a31dce5060ada7ca7619024d691fea9c6670d39`
Branch: `fix/mvp-0.10.1-integrity`

The following documentation commit carries this report and evidence; it changes no executable code. Its final SHA is recorded in the PR #4 follow-up comment. PR #4 remains the repair vehicle and must remain open and unmerged for independent Sol 6.1 re-review. This report does not issue a replacement merge approval or repeat Gemini's “19/19 resolved” assertion. The original [Sol review](sol61-pr4-mvp0101-review.md) is unchanged.

## Reproduction and repair record

I read the original review, Gemini milestone and re-review handoff before inspecting the current implementation. The checkout matched the expected input head, was clean, and #4 was the only open PR. Executed failure cases contradicted the closure assertion.

The first reproduction on the input code produced:

```text
cross_brain_restore ok tick 17
future_schema_restore ok
stale_end False held None
legacy_step_max_dt 0.4 cognitions 1
partial_flat_accepted True
spectator_moved_owner_object True
owner_disconnect_held_with_spectator red_berry
12_slow_broadcast_seconds 0.243 timeout_mutated 0.02
```

The initial focused regression run produced:

```text
22 failed, 3 passed in 4.12s
```

The individual before-fix logs preserved with this report provide the authoritative durations and failed cases. Additional reproduced errors included teacher target changes when only an unencoded held ID changed, dialogue context erased after a diagnostic failure, digest/load disagreement after path replacement, and accepting substituted canonical filenames outside the repository working directory. The existing MVP-0.10 training initializer also inherited the legacy PUSH mask/sentinel; its regression stops before training or writing a checkpoint.

| Item | Status | Repair and executed verification |
|---|---|---|
| 1. Save identity and unsupported versions | FIXED | Save format 1.2 records a canonical checkpoint ID where recognized, the exact bridge SHA-256, ancestor repo/name/hash/revision, and runtime configuration. Restore checks identity and schema before changing sequence counters or live state. Decode uses staged habitat, bank, context and selector objects; invalid decoding restores global RNGs and discards the staged state. Tests cover actual 0.7b → 0.10 rejection, forged ancestor fields, unsupported 1.0/1.1/future schemas, invalid entity data without partial mutation, same-brain continuation, hand position, habitat settings and memory capacity. |
| 2. Concurrent socket writes | FIXED | `_Client._write` is the sole socket write site. ACKs and snapshots enter its queue. A forced split-write race checks intact JSON and one simultaneous writer. Structural commands receive ACKs too. |
| 3. Cumulative slow-client stalls | FIXED | Simulation broadcasts enqueue one replaceable snapshot per client and release the client registry lock before enqueueing. No network write runs on the simulation thread. ACK FIFO is bounded at 32; overflow or a writer timeout disconnects the consumer. Twelve blocked writers and 100 broadcasts stay below the 50 ms broadcast regression budget; real twelve-client timing is below. |
| 4. Unbounded receive buffers | FIXED | Python rejects/disconnects commands larger than 16 KiB, including unterminated frames. Complete frames are decoded as UTF-8. Both oversized and no-newline cases are tested. Godot buffers complete byte frames with a 2 MiB limit for server messages. |
| 5. Stale end-grab | FIXED | A stale release returns before mutation; releasing an unheld entity fails. Tests cover newer begin → stale end and newer end → stale move. The common dispatcher also rejects stale legacy structural mutations; a stale `move_object` previously returned `ok` and changed position. |
| 6. Multi-client ownership | FIXED | Option A: one interactive caretaker connection, all others read-only spectators. The first connection owns commands; a spectator may claim ownership after the owner leaves. Owner disconnect clears grab/touch/point regardless of spectators. New ownership resets connection sequence counters. Disconnected sockets cannot reclaim ownership through already-buffered commands. Tests exercise spectator denial, owner cleanup and low-sequence takeover. |
| 7. Socket-wide timeout mutation | FIXED | Timeout is set once at admission to 0.5 s; writers never alter read-thread socket state. Live socket checks verify the timeout remains fixed across broadcasts. A partial send timeout closes the connection instead of appending another frame to truncated JSON. |
| 8. All timing routes | FIXED | One `_advance_simulation` helper serves server physics, headless `step`, manual paused Step and speed multipliers. Every integration is at most 0.05 simulated seconds; cognition runs at each 0.4-second boundary. Tests at 1×/3×/5×/8× check integration duration, simulated total, cognition count and boundary times. The former backlog clamp discarded time; it is removed. |
| 9. Wall-clock claim and measurement | FIXED | Replaced processing-latency claims with public-server scheduler measurements. The deadline scheduler avoids accumulating ordinary processing-time drift. Normal inference meets the target on this host; long synchronous cognition still slows wall time, as measured below. No unconditional continuous-20-Hz claim is made. |
| Complete checkpoint validation | FIXED | Reject missing ancestor identity, incomplete flat or nested modules, incompatible tensor keys/shapes/dtypes and nonfinite values before applying modules. Trusted catalogue identity supplies missing revision for exact historical published artifacts; unknown production artifacts require explicit revision metadata. Tests cover actual artifact substitution, corrupt/empty/partial data, missing identity, different ancestor revision, false hash, and late incompatible dimensions without earlier-module mutation. Hash and deserialize one captured byte snapshot. Reserved canonical filenames are verified regardless of working directory, in resolver and loader. |
| Legacy capability round trips | FIXED | Real historical rows migrate LOOK/APPROACH/RETREAT/EAT unchanged and WAIT row 4 → 5. PUSH is zero/-10000 and excluded from greedy/exploratory masks. Capability metadata survives resaving a migrated bridge. The existing explicitly supervised MVP-0.10 initializer resets PUSH for training; it does not enable it for old runtime sessions. No training run or release was performed. |
| Teacher/policy parity | FIXED | Holding teacher uses observable hand/entity geometry, not audit-only `held_entity_id`. Changing that ID with identical encoded input no longer changes teacher action. This repairs current data generation; it does not retroactively certify the published artifacts' historical teacher/data provenance. |
| Evaluation honesty and controls | FIXED | Counterpoint input ordering is randomized; hidden-label checks compare encoded tensors rather than only checking attribute names. Evaluation reports identify fresh-seed same-generator sampling instead of claiming a reserved compositional holdout. Language evaluation randomizes shapes, side/order, and compares four equal-length prompts, including nonsense controls. Existing quantitative gates remain unchanged. |
| Audit completeness and dialogue context | FIXED | `scientific_audit_v2` stores pre-decision world/configuration/RNG state, observation, before/after body and working state, exact encoded tensors and slot mappings, context, ordered full retrieved engrams, checkpoint/ancestor identity, selection telemetry, proposed/executed actions and status/outcome/deltas. A replay test reconstructs inputs and reproduces selected actions across eight logged decisions, including memory retrieval. Diagnostic text ablation restores context in `finally` after injected failure. |
| Godot framing/reconnect and verification isolation | FIXED | Reproduced split UTF-8 corruption in Godot. Client now decodes complete frames, clears partial data on reconnect and resets optimistic drag/touch/point state on disconnect or error ACK. Headless framing tests and all nine in-engine tests pass. The test wrapper uses its own temporary project, port and Xvfb display and no longer kills unrelated services. |
| Scientific wording and small maintenance issues | FIXED | Corrected stale speech-grounding report/comment/test wording, memory-vector layout comments, missing `Collection` import and an overbroad demo fidelity message. Historical Sol review stays untouched; Gemini milestone/handoff retain their earlier evidence and explicitly acknowledge surviving defects. |

## Confirmed Gemini repairs and disproved concerns

The default named resolver already pinned the HF release and expected trusted hashes, verified local files, rejected wrong downloaded bytes, and installed through atomic replacement. It does not silently fall back to 0.7b or random weights. The defects above concerned remaining bypasses, completeness, continuation identity and transport, not a failure of the basic default digest gate.

Production ancestor/model/tokenizer loading is pinned to `46b523640cdf264b18f0683d71ca9fd8dd40a064`; the live fingerprint is `a46ef8a6c119f733`. False production fingerprints and cross-loading production/mock ancestors fail. Caching removes snapshot rehash overhead. Canonical trainer serialization contains all projectors and action/target heads.

All 15 explicit repository `torch.load` call sites use `weights_only=True`; the dependency floor is `torch>=2.10.0`. This restricts unpickling and is supplemented by digest/schema validation. It is not a general resource-exhaustion sandbox for arbitrary user-supplied local model files. No alternative unrestricted loader was found.

Direct historical 0.7b loading already disabled PUSH; the surviving defect was resave metadata and the existing training initializer. Current regression deliberately makes PUSH logits dominant and forces exploration to verify that runtime masking still excludes it. Memory migration is semantically correct: columns 0–10 are observable cues, 11–14 body values, 15–18 LOOK/APPROACH/RETREAT/EAT, inserted PUSH at 19, WAIT moves 19 → 20, and outcome values move 20–22 → 21–23. The synthetic historical test fixture now removes the actual PUSH column/row instead of truncating the last one.

Live nest WAIT recovery is 3× outside-nest recovery, verified through `TerrariumSession.step_cognition`. Memory ablation tests show full = neural_only in raw neural probabilities and none = gating_only in raw probabilities; full/gating_only share the external mask and none/neural_only share it. The strengthened two-entity scene actually changes APPROACH validity under harmful-memory gating. Authored mask/exploration effects must remain distinct from learned neural memory influence.

At the immutable [HF commit](https://huggingface.co/anicka/mochlings/tree/d93f05159c57d62368168e39810e050cde55eff7), the card identifies Project Mochi bridges, has no `library_name: transformers` metadata, and cautions about heterogeneous upstream corpus terms. Both manifests agree with the actual downloaded digest, ancestor fingerprint and 5/6-action vocabularies. They omit ancestor revision; the pinned source catalogue supplies it. Publication stages card/checkpoints/manifests in one `HfApi.create_commit`. No HF republishing was necessary or performed. No explicit Mochi bridge/source licence was found; upstream licensing should not be inferred to license the bridge release.

Fresh immutable HF downloads were independently loaded:

```text
fresh-HF mvp-0.7b e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235 ancestor a46ef8a6c119f733 supported ['look', 'approach', 'retreat', 'eat', 'wait']
fresh-HF mvp-0.10 768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922 ancestor a46ef8a6c119f733 supported ['look', 'approach', 'retreat', 'eat', 'push', 'wait']
```

## Actual scheduler timing

Public `TerrariumServer.start()` / background `_simulation_loop`, real 0.10 brain, CPU with four Torch threads, 1× speed, twelve seconds per scenario. Slow clients have small OS send/receive buffers and do not read; all twelve eventually disconnect according to the policy. Heavy cognition adds 80 ms to every real decision. The JSON stores every unique update's start time, simulated time and cognitive tick. WorldState `tick` is a cognition counter, so distinct physics updates are measured separately rather than counting repeated snapshots as unique ticks.

| Scenario | Real s | Sim s | Sim/real | Physics updates | Cognitions | Mean ms | p95 ms | Max ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No client | 12.026907 | 12.0 | 0.997763 | 240 | 30 | 49.999968 | 50.196513 | 50.335390 |
| Reading client | 12.022555 | 12.0 | 0.998124 | 240 | 30 | 50.000040 | 50.235480 | 50.448255 |
| Twelve slow clients | 12.019127 | 12.0 | 0.998409 | 240 | 30 | 50.000958 | 50.233006 | 50.436032 |
| Heavy cognition | 12.000119 | 10.5 | 0.874991 | 210 | 26 | 57.131116 | 107.177497 | 110.222962 |

Evidence: [cadence samples](../results/mvp-0.10.2/codex-final-server-cadence.json). Reproduce with `HF_HUB_OFFLINE=1 .venv/bin/python scripts/measure_server_cadence.py --seconds 12 --output /tmp/cadence.json`. These host measurements establish scheduler behavior under the tested workloads, not laptop-wide guarantees or immunity to arbitrarily long inference. The retained `<0.18 m` Godot threshold checks sampled displacement; a stationary or stalled organism can pass it, and missed snapshots can double a sampled displacement.

## Scientific claims after this pass

Forty-trial controls, seed `20261005`, actual published 0.10 bridge: red/green effects both +0.4854, 100% directional shift, target accuracy 90%/85%; matched 10-token nonsense-pair absolute red-target shift 0.0944. Pointing mean target delta +0.3871, directional responsiveness 82.5%, pointed-target selection 87.5%, matched control nearest-target selection 55%. See [science controls](../results/mvp-0.10.2/codex-final-science-controls.json).

| Claim | Supported? | Strongest defensible wording |
|---|---|---|
| 20 Hz continuous physics | Conditional | Fixed simulated substeps, measured ~20 wall updates/s at 1× under normal cognition and tested consumers; long synchronous cognition slows wall time. |
| Episodic-memory causal influence | Yes, with route distinction | Retrieved prefixes affect neural probabilities; authored harmful-memory rules separately alter validity/exploration. Neither route establishes subjective episodic experience. |
| Caretaker perception | Yes | Geometry, gesture, pointed-slot and tactile contact enter structured neural inputs; holding supplies geometry/gesture. Teacher labels now use observable geometry. |
| Pointing responsiveness | Narrowly | A learned target bias in matched synthetic fresh-seed scenes; no reserved compositional split or mechanistic attention-localization result. |
| Language-conditioned motor grounding | Narrowly | Matched colour tokens cause colour-directed pointer changes across randomized shapes, sides and order. Nonsense also shifts probabilities; this supports small supervised routing, not broad language comprehension. |
| Grounded speech | No | Experimental ancestral continuation conditioned on motor-trained sensory prefixes, context and an unsupervised speech query. No next-token speech loss; speech query is excluded from the supervised optimizer. |
| HF reproducibility | Yes for named byte identity | Trusted digests and immutable revisions identify bridge bytes and pin ancestry; save identity is checked. This is not a guarantee of bit-identical execution across hardware/library versions. |
| Touch soothing | Authored + supervised | Simulation changes physiology on touch; the measured learned behavior is WAIT selection, not evidence of felt soothing or emotion. |

## Test evidence and remaining limits

Final executed commands:

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
======================= 197 passed, 4 xfailed in 29.90s ========================

HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
PASS: split UTF-8, reconnect framing, frame bound, local drag cleanup
    Max observed single-step displacement: 0.0806 m
    [PASS] Caretaker dialogue input and prefix-conditioned Mochling response verified.
 ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY

15 torch.load call sites: all weights_only=True
changed module import smoke: PASS
```

The four xfails read fixed historical MVP-0.7a trace evidence: failure to form rejection memory, causal replay without memory, autonomous nutrition failure, and cross-phase memory generalization failure. They are strict historical markers; current historical-artifact migration/runtime tests execute separately and pass. Forty-three additional parametrized regression cases were added. Existing numerical gates were not weakened. Godot uses software llvmpipe and reports an unsupported V-Sync warning; all assertions pass.

Full [pytest output](../results/mvp-0.10.2/codex-final-pytest.txt), [Godot output](../results/mvp-0.10.2/codex-final-godot.txt), and [before-fix failures](../results/mvp-0.10.2/codex-final-before.txt) are retained (trailing whitespace normalized in the text logs). Code fixes: `5956434eb2c864e2b787f7be56f37435061d3959`, `cbe9fd16e679dc4d356a32960127efc6c2aa302d`, `9a31dce5060ada7ca7619024d691fea9c6670d39`.

Remaining limits: synchronous cognition/`say` and manual commands run under the session lock and can delay wall-clock physics. There is no demonstrated reserved compositional holdout or speech-grounding result. Teacher repair does not regenerate historical training evidence. Format 1.0/1.1 saves deliberately fail rather than invent missing brain identity. Exact continuation is tested within this runtime, not across library/hardware changes. Transport is for trusted local use, not an authenticated remote service; authorized caretaker commands include filesystem save/load. Slow-consumer isolation bounds queued output and disconnects writers but does not cap admitted connection/thread count. Bridge release licensing remains a maintainer decision. No new training, HF publishing, feature work, or merge was performed.

Before merge, independent Sol 6.1 must inspect the final PR head, reproduce the critical failure paths and assess these disclosed limits. This pass claims repaired concrete defects and narrower supported claims, not automatic merge eligibility.

## Fix-log self-check

1. **Unverified items:** No repaired failure case is marked changed-unverified. NOT DONE: proving compositional holdouts, training/validating speech grounding, decoupling long cognition from wall-clock scheduling, and cross-machine exact continuation; these exceed this repair scope. No such capability is claimed. Bridge licence choice is also NOT DONE.
2. **Claim-to-evidence check:** Repair claims correspond to the code diff and the named executed tests/logs. Original Gemini measurements are identified as historical rather than reused as new measurements. Final documentation changes do not change the tested executable code.
3. **Smoke-test coverage:** The user's nine suspects map to rows 1–9 and the timing table; checkpoint substitution/schema/revision, PUSH, nest, memory routes, language/pointing controls and audit replay map to the additional rows, artifact tests and science JSON. Security/module imports are quoted above; required full pytest and Godot runs are retained as full outputs. Pinned HF card/manifests and fresh bytes were read independently. The unchanged original review is verified with `git diff --quiet c85bb64a..HEAD -- research/reviews/sol61-pr4-mvp0101-review.md`.

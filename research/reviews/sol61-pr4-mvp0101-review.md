Reviewer: Sol 6.1

Review target: PR #4

Reviewed head SHA: 633003e17e2d23dc5d3e53a1075e4620a7cc9dfc

Date: 2026-10-05

Repository: `anicka-net/mochlings`

Branch: `fix/mvp-0.10.1-integrity`

Base: `25ee1bdfb1d8081d13facb4cd646031334ee23fe` (`main`, MVP-0.10)

The local checkout and live PR head still matched the reviewed SHA immediately before this report was persisted. The findings apply to source at **633003e17e2d23dc5d3e53a1075e4620a7cc9dfc**. The subsequent publication commit adds this report only; it does not re-review or fix the implementation. No merge was authorized or performed.

## Executive verdict

**REQUEST CHANGES**

Reviewed the clean checkout at `633003e17e2d23dc5d3e53a1075e4620a7cc9dfc`, which matched the live PR head. I independently reproduced **138 passed, 4 xfailed**, Godot validator tests **1–9 passing**, the **0.0403 m** movement measurement, and the reported language probability shifts. Fresh downloads from HF commit `78bc621bf9897785cd3391fd2fc13183a0df9682` match both published digests and load with `weights_only=True`.

Those results do not establish the proposed integrity guarantees. I successfully started a real `TerrariumSession` with an **empty bridge checkpoint**, loaded the published **MVP-0.7b bytes through the named MVP-0.10 path**, and loaded a bridge with a **false ancestor hash**. The physics loop also does not maintain its advertised wall-clock cadence on this machine, and several scientific evaluations or descriptions overstate what they establish.

The restricted production loader, speech-training qualification, matched red/green contrast, and historical row/column migrations are sound improvements. Findings below include inherited defects relevant to the requested whole-system review; they are not all regressions introduced by PR #4. The review itself made no repository changes or PR actions.

## Findings

### 1. Named checkpoints do not identify immutable, validated artifacts

Severity: High

Area: Checkpoint identity and reproducibility

File(s): [mochi/checkpoints.py:15](../../mochi/checkpoints.py#L15), [mochi/terrarium/session.py:71](../../mochi/terrarium/session.py#L71)

Evidence: The catalogue contains neither an immutable revision nor an expected digest. Existing files return immediately at line 108; downloads are hashed only after copying. Neither manifests nor provenance sidecars are checked. Changing `repo_id` or `revision` still reuses the same existing local file. I placed the published five-action MVP-0.7b artifact at the MVP-0.10 catalogue path; resolution and loading succeeded. Direct `TerrariumSession()` construction also retains the old automatic fallback.

Why it matters: “MVP-0.10” currently identifies a filename, not particular bytes. Post-download hashing records provenance but detects no substitution without a trusted comparison value.

Recommended fix: Pin catalogue entries to immutable HF commits and expected SHA-256 values; verify every named resolution, including existing files and offline launches. Record requested and resolved revisions separately. Install verified downloads through a temporary file and atomic replacement. Route session defaults through the same resolver.

### 2. The loader accepts empty or incomplete checkpoints as successful loads

Severity: High

Area: Checkpoint schema and serialization

File(s): [mochi/brain/causal.py:753](../../mochi/brain/causal.py#L753), [mochi/grounding/trainer.py:268](../../mochi/grounding/trainer.py#L268)

Evidence: The flat-state branch loads only whichever recognized keys happen to exist. `torch.save({})` passes loading and allows a real terrarium session to start with random bridge weights. The trainer’s separate save implementation omits its trained caretaker and working projectors; I reproduced those omissions. The loader silently retains initialized modules when these fields are absent.

Why it matters: A successful startup does not establish that a trained, complete bridge was loaded. A legitimate trainer save/reload can also lose learned parameters.

Recommended fix: Validate an explicit checkpoint schema and required modules before mutation. Accept only declared legacy formats with documented migrations. Reject empty/unrecognized payloads. Use one canonical bridge serializer and test complete parameter round trips.

### 3. Ancestor identity is checked by name, not by weights

Severity: High

Area: Ancestor compatibility

File(s): [mochi/brain/causal.py:174](../../mochi/brain/causal.py#L174), [ancestor guard:744](../../mochi/brain/causal.py#L744)

Evidence: `ancestor_hash` is saved but never compared during loading. Replacing the actual published bridge’s hash with zeros still loads against the real ancestor. Ancestor model and tokenizer downloads are unpinned. Checkpoints declaring `custom-config` bypass the name guard even against a production ancestor.

Why it matters: Updated or different same-shaped ancestor weights can silently change the effective brain. Matching dimensions and repository names is insufficient.

Recommended fix: Pin ancestor and tokenizer revisions; validate the saved fingerprint and relevant configuration. Restrict mock-config exceptions to explicitly requested test/research paths.

### 4. Restricted deserialization is not enforced throughout the repository

Severity: High

Area: Deserialization security

File(s): [mochi/grounding/baselines.py:354](../../mochi/grounding/baselines.py#L354), [published-artifact test:151](../../tests/test_learned_mochling_mvp07b.py#L151), [pyproject.toml:13](../../pyproject.toml#L13)

Evidence: The MLP loader and three tests still use `weights_only=False`. One test opens the same published MVP-0.7b artifact. The MLP CLI accepts caller-supplied checkpoint paths and deserializes before checking format. Requirements permit PyTorch versions affected by the known `weights_only=True` RCE vulnerability. [PyTorch advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6).

Why it matters: The normal bridge path is improved, but other verification/loading routes still permit arbitrary pickle execution. The declared dependency floor does not guarantee the restricted loader’s security fix.

Recommended fix: Remove unnecessary unrestricted loads, including tests. Require at least the patched PyTorch version for this advisory. Keep format and integrity validation in addition to restricted deserialization.

The actual published payloads contain tensors and primitive metadata and loaded successfully under restricted deserialization. I found no generated-text execution path.

### 5. Small physics increments do not establish 20 Hz continuous execution

Severity: High

Area: Runtime scheduling and CPU performance

File(s): [mochi/terrarium/server.py:178](../../mochi/terrarium/server.py#L178), [mochi/terrarium/session.py:455](../../mochi/terrarium/session.py#L455), [snapshot construction:580](../../mochi/terrarium/session.py#L580), [terrarium/scripts/playtest_validator.gd:388](../../terrarium/scripts/playtest_validator.gd#L388)

Evidence: Cognition executes synchronously inside the physics step and session lock. Every telemetry-bearing snapshot rehashes the entire ancestor. With four Torch threads and no clients, 40 production-loop steps advanced **2.0 simulation seconds in approximately 3.15 real seconds**; the maximum interval between step starts was approximately **192 ms**. Snapshot construction averaged **64 ms**. An injected 300 ms cognitive delay produced a 305 ms physics gap.

The validator accepts zero movement, repeated stale samples, stalled physics, and intermediate rates such as 5 Hz: `0.8 / 5 = 0.16 m`, below its 0.18 m threshold.

Why it matters: The default `dt` is correct, but cognition and networking still block physics scheduling. The measured 0.0403 m establishes an observed increment consistent with 0.05 s integration, not its wall-clock frequency.

Recommended fix: First cache the immutable ancestor fingerprint and remove redundant snapshot work; benchmark again before broader architectural changes. Define and test an overrun policy for slow inference. Validate elapsed time, unique authoritative updates, positive movement, and cognition count—not displacement alone.

### 6. Legacy checkpoints retain an untrained, unseeded PUSH output

Severity: Medium

Area: Backwards compatibility and determinism

File(s): [mochi/brain/causal.py:781](../../mochi/brain/causal.py#L781), [initialization:191](../../mochi/brain/causal.py#L191), [mochi/brain/selection.py:85](../../mochi/brain/selection.py#L85)

Evidence: Migration copies the four initial verbs and WAIT correctly, but retains the current initializer’s PUSH row. Constructor seeding occurs after module initialization. Two brains constructed with the same requested seed and loaded from MVP-0.7b had different PUSH rows. PUSH remains available to greedy selection and exploration. A controlled high retained PUSH row survived loading and was selected.

In twelve ordinary initializations on one contact scene, PUSH had small nonzero probabilities; I observed **no PUSH selections in 1,200 decisions** there. That limits the evidence for frequent disruption.

Why it matters: Legacy compatibility does not preserve the old action capabilities or exact effective weights. Dominance depends on observation and competing masked logits; it is not prevented.

Recommended fix: Mask unsupported verbs for legacy checkpoints, or reject their gameplay use until explicitly migrated and trained. Seed before initialization. Report supported capabilities, including absence of a saved speech query.

The historical mappings themselves are correct: memory columns preserve perception `0–10`, body `11–14`, verbs `15–18`, insert zero PUSH at `19`, move WAIT to `20`, and move outcomes to `21–23`. Executed checks preserved old projection outputs within approximately `1.2e-7`.

### 7. Cognition accumulation discards residual time

Severity: Medium

Area: Speed controls and timing

File(s): [mochi/terrarium/session.py:463](../../mochi/terrarium/session.py#L463)

Evidence: After triggering cognition, the accumulator resets to zero. Across 160 physics calls:

| Speed | Simulation seconds | Decisions | Expected at 0.4 s |
|---|---:|---:|---:|
| 1× | 8 | 20 | 20 |
| 1.5× | 12 | 26 | 30 |
| 3× | 24 | 53 | 60 |
| 5× | 40 | 80 | 100 |
| 8× | 64 | 160 | 160 |

Increasing speed also increases each physics integration step; 8× restores approximately 0.32 m increments.

Why it matters: Physiology and decisions advance inconsistently relative to simulated movement and environmental timers.

Recommended fix: Subtract elapsed cognition intervals while preserving remainder; define bounded processing of multiple due decisions and physics substeps. Test non-integral speed multipliers and explicit stepping.

Default-speed accumulation and ordinary pause/resume state preservation are otherwise coherent.

### 8. Save/load does not provide exact continuation

Severity: Medium

Area: Persistence and reproducibility

File(s): [mochi/terrarium/persistence.py:78](../../mochi/terrarium/persistence.py#L78), [session load:281](../../mochi/terrarium/session.py#L281), [claimed guarantee:249](../../docs/playable_terrarium.md#L249)

Evidence: Saves omit motor state, cognition remainder, replenishment state, novelty/inspection sets, mote velocity, caretaker state, and Torch sampling state. Saved checkpoint and ancestor identities are returned as metadata but not enforced. My restoration changed walking to stopped, eight seen entities to zero, and reversed mote velocity back to its default. Loading into an existing session can retain unrelated unsaved state.

Why it matters: Position and RNG restoration alone cannot reproduce the trajectory, physiological evolution, dialogue sampling, or pending respawns.

Recommended fix: Serialize and restore continuation-relevant state and validate brain identity, or explicitly describe this as partial restoration and withdraw the exact-continuation guarantee.

### 9. Socket handling can block simulation and lose valid Unicode commands

Severity: Medium

Area: Transport correctness and backpressure

File(s): [mochi/terrarium/server.py:119](../../mochi/terrarium/server.py#L119), [socket writes:200](../../mochi/terrarium/server.py#L200), [terrarium/scripts/network_client.gd:36](../../terrarium/scripts/network_client.gd#L36)

Evidence: Broadcast uses blocking `sendall()` while holding the client-set lock. A non-reading socket demonstrably blocked broadcast. Direct acknowledgements and broadcasts can write to the same socket without a shared write lock. Both endpoints decode individual TCP chunks instead of complete UTF-8 frames; splitting `ž` across server receives caused an entire valid command to disappear. Receive buffers have no size bound.

Why it matters: TCP preserves bytes and ordering, not JSON-message boundaries or UTF-8 character boundaries. One slow client can stop the authoritative clock; concurrent writers lack a framing guarantee.

Recommended fix: Buffer bytes until complete bounded frames, serialize per-client writes, and bound or disconnect slow consumers without blocking physics. Clear partial receive state when reconnecting.

### 10. Grab recovery and stale-command rejection are incomplete

Severity: Medium

Area: Caretaker lifecycle and reconciliation

File(s): [mochi/terrarium/habitat.py:274](../../mochi/terrarium/habitat.py#L274), [disconnect cleanup:141](../../mochi/terrarium/server.py#L141), [terrarium/scripts/terrarium_view.gd:360](../../terrarium/scripts/terrarium_view.gd#L360)

Evidence: Sequence values are made monotonic but stale commands are still applied. Sending `end_grab(seq=12)` followed by `move_grabbed(seq=11)` re-grabbed and moved the object while the acknowledged sequence remained 12. Disconnect cleanup left both authoritative grab and touch active. The frontend drops commands while disconnected, ignores send errors, and provides no recovery for a lost release. Its purported 20 Hz throttle uses distance **or** elapsed time, allowing rapid movements through every event.

Why it matters: Disconnect/reconnect and release outside the window can leave persistent interaction state. The existing stale-sequence test checks only the counter, not whether stale mutation was rejected.

Recommended fix: Define connection/session sequence ownership, reject stale mutations, enforce grab ownership, clear or reconcile interactions on disconnect/focus loss, and confirm terminal release commands. TCP itself does not reorder commands on one connection; reconnects, multiple clients, and stale application traffic need separate treatment.

### 11. Memory affects both neural computation and external selection rules

Severity: Medium

Area: Causal attribution and ablation correctness

File(s): [mochi/brain/causal.py:430](../../mochi/brain/causal.py#L430), [ablation path:493](../../mochi/brain/causal.py#L493), [mochi/brain/selection.py:66](../../mochi/brain/selection.py#L66), [research/claims.md:138](../claims.md#L138)

Evidence: Retrieved rejection/negative-reward memories set `is_known_harmful`, which permits APPROACH from contact and suppresses exploration. This does **not** directly mask EAT. Moreover, `force_disable_memory=True` still inspects supplied explicit memories for external gating. I reproduced identical raw neural probabilities with different validity masks under that combination.

Why it matters: Behavioural avoidance is a combined neural/controller result. The ablation API can leave a causal memory route active while claiming memory is disabled.

Recommended fix: Make ablation flags consistent across every memory-dependent route. Report raw neural effects separately from masking/exploration effects, and compare neural-only, gating-only, combined, and absent memory conditions.

The archived replay’s raw EAT probabilities—`0.0198` with rejection memory versus `0.3581` absent and `0.7571` counterfactual—support a neural prefix effect in that recorded experiment. They do not attribute the entire closed-loop behavioural change to learned memory processing.

### 12. Pointing “40-trial” evaluation repeats a training scene

Severity: Medium

Area: Scientific evaluation validity

File(s): [mochi/grounding/caretaker_curriculum.py:154](../../mochi/grounding/caretaker_curriculum.py#L154), [evaluation:424](../../mochi/grounding/caretaker_curriculum.py#L424), [language evaluation:319](../../mochi/grounding/social_curriculum.py#L319)

Evidence: Every counterpoint pair has the same objects, positions, body state, and pointing input. Only unused bookkeeping varies. I verified identical encoded inputs across all forty trials; the same pair occurs in training. Control versus pointing also changes caretaker presence and geometry. `zero_semantic_leakage=True` is assigned rather than measured.

The language evaluator randomizes ordering and geometry, but always pairs red circles with green triangles.

Why it matters: The pointing percentage is repeated performance on one trained scene, not forty independent holdouts or an isolated pointing intervention.

Recommended fix: Use independently varied held-out scenes and change only the intended cue in matched pairs. Separate colour from shape and report target accuracy alongside directional probability changes.

The language contrast remains credible: red and green prompts both contain ten tokens. I reproduced `+0.4310`; an additional 80-scene structured-input check with randomized shapes retained positive directional shifts throughout. This supports small supervised referential routing, without establishing general language understanding or an advantage from ancestral language pretraining.

### 13. Holding training supplies a reference absent from ordinary runtime grabs

Severity: Medium

Area: Training/inference information parity

File(s): [holding curriculum:276](../../mochi/grounding/caretaker_curriculum.py#L276), [runtime grab:263](../../mochi/terrarium/habitat.py#L263), [caretaker encoding:168](../../mochi/perception/observation.py#L168)

Evidence: Holding examples set both `held_entity_id` and `pointed_entity_id` to the held object. Runtime grabs set the held ID and gesture but do not supply the same pointing reference. The neural vector ignores held identity. Changing only which entity is held produces identical neural vectors.

Why it matters: HOLD_OBJECT is a real sensory gesture, but training’s object-reference route differs from gameplay.

Recommended fix: Train using the actual runtime representation. Describe current holding support as gesture/geometry perception unless held-object identity is deliberately represented and evaluated.

POINT and TOUCH otherwise travel through the authoritative percept and neural projector. I found no hidden pointing override of target selection or action logits.

### 14. The live cognition path omits the nest bonus

Severity: Medium

Area: Gameplay physiology and claim accuracy

File(s): [mochi/terrarium/session.py:377](../../mochi/terrarium/session.py#L377), [mochi/core/physiology.py:76](../../mochi/core/physiology.py#L76)

Evidence: `step_cognition()` does not pass `in_nest`; its default is false. Forced WAIT at the nest centre changed fatigue from `0.80` to `0.74`, rather than `0.62` with the implemented 3× bonus. Existing tests exercise the physiology helper and nest detection separately. Documentation also uses stale recovery values.

Why it matters: A headline MVP-0.10 gameplay consequence is absent from the authoritative session.

Recommended fix: Pass actual nest occupancy in the live path and verify the session-level physiological outcome. Update quantitative documentation.

### 15. Publication can expose inconsistent checkpoint/card/manifest combinations

Severity: Medium

Area: Release integrity

File(s): [scripts/publish_checkpoint.py:38](../../scripts/publish_checkpoint.py#L38)

Evidence: README, checkpoint, and manifest are uploaded separately. An interrupted publication can leave a new card with old bytes, or new bytes with an old manifest. The manifest hardcodes the ancestor without validating the payload.

Why it matters: Consumers of mutable `main` can observe inconsistent releases. A sidecar’s existence does not establish its correctness.

Recommended fix: Validate the artifact first, derive metadata from its validated schema, and publish all release files in one `HfApi.create_commit()` operation. Pin consumers to the resulting immutable commit.

### 16. Speech verification still claims grounding from nonempty output

Severity: Medium

Area: Scientific language and test interpretation

File(s): [validator:414](../../terrarium/scripts/playtest_validator.gd#L414), [integrity report:59](../milestones/mvp-0.10.1-integrity.md#L59), [mochi/terrarium/session.py:318](../../mochi/terrarium/session.py#L318)

Evidence: TEST 9 checks only nonempty `last_utterance`, then declares grounded response verification. The session substitutes `"..."` for empty generation. The PR comment and handoff retain similar language. No matched-state speech-grounding evaluation exists.

Why it matters: Successful generation/plumbing does not establish semantic dependence on perception or trained speech behaviour.

Recommended fix: Describe the result as **ancestral BabyLM continuation conditioned on motor-trained sensory prefixes and dialogue context**. Rename assertions and reports to generation/protocol checks; correlate responses with the submitted request.

I verified that SPEECH_QUERY is excluded from the optimizer and has `requires_grad=False`. The frozen ancestor and verb-plus-pointer loss are correctly implemented. “Touch soothing” should likewise mean authored physiology plus trained WAIT responses, without implying measured emotion.

### 17. Terrarium logs omit required scientific audit dimensions

Severity: Medium

Area: Telemetry and reproducibility

File(s): [mochi/terrarium/session.py:433](../../mochi/terrarium/session.py#L433)

Evidence: Session logs omit complete world state, sensory observation, model input representations/context, and physiological deltas. They retain selected summaries and memory IDs.

Why it matters: The live experimental path cannot reconstruct the stipulated seven-dimensional audit record or independently replay dialogue-conditioned decisions from its logs.

Recommended fix: Use the existing scientific logging contract for terrarium sessions, or explicitly qualify these files as partial gameplay telemetry.

### 18. HF metadata and source-licence attribution are misleading

Severity: Low

Area: Distribution metadata and provenance

File(s): [huggingface/README.md:8](../../huggingface/README.md#L8), [licensing statement:81](../../huggingface/README.md#L81)

Evidence: Live Hub metadata infers `AutoModel` and endpoint compatibility from `library_name: transformers`, although the repository contains bridge payloads rather than a standalone model. The prose correctly explains that distinction. Its assertion that Mochi source is documented as MIT-licensed is unsupported by the cited third-party note, and I found no repository licence file. [Published model card](https://huggingface.co/anicka/mochlings/blob/78bc621bf9897785cd3391fd2fc13183a0df9682/README.md).

Why it matters: Automated discovery presents incompatible loading expectations; upstream model licensing does not establish Mochi’s own licence.

Recommended fix: Remove the Transformers library declaration or use accurate custom-library metadata. Specify the bridge/source licence only after establishing it. Preserve the cautious upstream-data provenance wording.

### 19. Literal newline escapes remain in the requested docstring

Severity: Nit

Area: Code presentation

File(s): [mochi/brain/causal.py:231](../../mochi/brain/causal.py#L231)

Evidence: `trainable_parameter_count()` still contains literal `\n` escapes within its docstring source.

Why it matters: Cosmetic; the repaired `torch.load()` assignment is executable and no longer commented out.

Recommended fix: Format the docstring with ordinary source newlines.

## Scientific claim table

| Claim | Supported? | Strongest defensible wording |
|---|---|---|
| 20 Hz continuous physics | Partly | Default integration uses 0.05 s steps; wall-clock 20 Hz is not guaranteed or demonstrated by the validator. |
| Episodic-memory causal influence | Yes, qualified | Memory prefixes affect raw neural probabilities; external masking and exploration also depend on retrieved outcomes. |
| Caretaker perception | Yes | Structured gesture, geometry, pointing reference, and contact inputs enter the neural prefix without hidden target overrides. |
| Pointing responsiveness | Narrowly | Strong response on the tested counterpoint scene; reported repeated trials do not establish held-out generalization. |
| Language-conditioned motor grounding | Yes, narrowly | Matched colour tokens causally shift pointer probabilities in a small supervised visual-reference task. |
| Grounded speech | Not established | Experimental ancestral generation conditioned on motor-trained sensory prefixes and dialogue context. |
| Touch soothing | Qualified | Authored physiological adjustments and trained pausing under touch inputs. |
| Held-object reference | Incomplete | Holding gesture and geometry are encoded; held identity is not independently encoded. |
| Hugging Face reproducibility | No system guarantee | Current published bytes match declared hashes; runtime records post-hoc provenance without enforcing artifact identity. |
| Exact save continuation | No | Selected world, memory, context, and RNG fields survive partial restoration. |
| Historical migration mappings | Yes | Existing verb rows and memory columns migrate correctly; added capabilities remain unsupported/untrained. |

## Test gaps

- Trusted-digest rejection for existing local files and downloaded files; immutable revision/source selection; interrupted/concurrent installation.
- Empty/incomplete payload rejection, complete trainer save/reload equality, actual ancestor fingerprint mismatch, unsupported legacy capabilities.
- Wall-clock cadence, long inference, slow consumers, speed multipliers, pause/resume under load, and validators that fail on no movement or stale snapshots.
- Fragmented Unicode frames, simultaneous acknowledgement/broadcast writes, reconnect/focus loss during drag, lost release, and stale mutation rejection.
- Mid-motion/mid-cognition saves, pending replenishment, novelty state, mote direction, dialogue sampling state, and wrong-checkpoint restoration.
- Independently varied pointing holdouts and runtime-compatible holding examples. General `MochiCausalBrain.evaluate()` also passes `text_ids=None`, ignoring samples’ dialogue.
- Separate neural-memory and external-gating ablations; session-level nest recovery; speech semantic conditioning distinct from nonempty output.
- Recomputed current scientific acceptance results: several MVP-0.7b tests assert archived JSON rather than execute current policies. Historical artifact tests depend on ignored local files, so this successful suite is not clean-checkout evidence.

The four strict xfails preserve known MVP-0.7a historical failures. They are reasonable archival checks, but provide no protection against current product failures.

## Merge gate

Before PR #4 merges:

1. **Enforce checkpoint identity:** trusted expected digests, immutable bridge/ancestor revisions, validation of existing files, complete schemas, ancestor fingerprint checks, canonical serialization, and removal of the remaining session fallback.
2. **Close deserialization gaps:** restricted loading throughout relevant paths and a patched PyTorch dependency floor.
3. **Make legacy execution explicit:** deterministic initialization and masking/rejection of capabilities absent from historical checkpoints.
4. **Validate timing honestly:** remove repeated fingerprint work, preserve cognition remainder, define slow-inference/backpressure behaviour, and replace the displacement-only cadence gate.
5. **Fix protocol correctness:** byte framing, serialized bounded writes, and reliable interaction cleanup/reconciliation.
6. **Repair or withdraw unsupported guarantees:** exact continuation, useful-nest behaviour, held-object reference, independent pointing trials, complete audit logging, and grounded-speech verification. Memory ablations must disable the intended routes consistently.
7. **Publish releases atomically and correct metadata**, then rerun meaningful regression tests, pinned-artifact integration checks, and Godot validation against the revised head.

No new organism features or speech-training milestone are required for these corrections.

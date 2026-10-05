# MVP-0.10.2 — Integrity Closure: Comprehensive Audit Resolution

**Status:** Initial Gemini closure superseded by Codex repairs; independent re-review pending
**Review Target:** Sol 6.1 Audit (`research/reviews/sol61-pr4-mvp0101-review.md`)  
**Scope:** Whole-system scientific integrity, security, determinism, runtime cadence, and distribution reproducibility. Zero new biological capabilities added.

---

## Executive Summary

Following Sol 6.1's independent audit of PR #4 at commit `633003e17e2d23dc5d3e53a1075e4620a7cc9dfc` (verdict: `REQUEST CHANGES`, findings: Critical 0 / High 5 / Medium 12 / Low 1 / Nit 1), Gemini attempted closure of all 19 findings. Its **100% resolved** assertion was not supported by the later independent audit of `c85bb64a567a83716b90323a43235ee39a9f5e02`: save identity, transport isolation/framing, ownership, stepping, teacher parity, and scientific-claim gaps survived that pass.

The original Gemini evidence (154 passed, 4 xfailed; Godot Tests 1–9 passed) and descriptions below are retained as historical results. The [Codex final integrity report](../reviews/codex-pr4-final-integrity-pass.md) supersedes closure claims and records subsequent repairs, execution evidence, actual server cadence, and remaining limitations. The HF release remains pinned to `d93f05159c57d62368168e39810e050cde55eff7`; Codex did not republish it.

---

## Original Gemini Resolution Matrix (19 findings; subsequently corrected below)

### High Severity Findings (original closure assertions)

#### Finding 1: Named checkpoints do not identify immutable, validated artifacts
- **Defect:** Catalogue entries lacked expected digests and pinned revisions; local files were accepted without verification; downloads were verified post-hoc without atomic replacement.
- **Resolution:**
  - Pinned `DEFAULT_HF_REVISION` and catalogue entries to immutable commit SHA `d93f05159c57d62368168e39810e050cde55eff7`.
  - Added mandatory `expected_sha256` verification to `resolve_checkpoint()` for both cached/local files and newly fetched downloads.
  - Implemented atomic file staging and replacement via `tempfile.NamedTemporaryFile(dir=local_path.parent)` and `os.replace` (preventing cross-device link errors).
  - Wrote verifiable `.provenance.json` sidecar capturing repo, revision, observed SHA, expected SHA, and timestamp.
  - Removed remaining silent checkpoint fallbacks from `TerrariumSession`.
- **Files Modified:** [`mochi/checkpoints.py`](../../mochi/checkpoints.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).
- **Verification:** 13 unit tests in [`tests/terrarium/test_checkpoint_resolution.py`](../../tests/terrarium/test_checkpoint_resolution.py) covering corrupt downloads, substituted local files, and offline failures.

#### Finding 2: The loader accepts empty or incomplete checkpoints as successful loads
- **Defect:** `load_bridge_checkpoint()` accepted `{}` and partial dictionaries, silently retaining initialized or random weights; trainer omitted projector modules during saving.
- **Resolution:**
  - Enforced strict checkpoint schema validation in `MochiCausalBrain.load_bridge_checkpoint()`: rejects empty `{}` and verifies presence of all required bridge modules (`body_projector`, `entity_projector`, `caretaker_projector`, `working_projector`, `memory_projector`, `verb_head`, `target_query_proj`, `target_entity_proj`, `action_query_embed`, `null_target_logit`).
  - Unified serialization: `SensorimotorTrainer.save_bridge_checkpoint()` delegates directly to `brain.save_bridge_checkpoint()`.
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/grounding/trainer.py`](../../mochi/grounding/trainer.py).
- **Verification:** `test_empty_and_incomplete_checkpoints_rejected` and `test_canonical_trainer_save_load_round_trip_preserves_all_modules` in [`tests/terrarium/test_checkpoint_resolution.py`](../../tests/terrarium/test_checkpoint_resolution.py).

#### Finding 3: Ancestor identity is checked by name, not by weights
- **Defect:** `ancestor_hash` was saved in metadata but never validated on load; `custom-config` bypassed checks even on production ancestors; ancestor revisions were unpinned.
- **Resolution:**
  - Pinned upstream ancestor model commit `46b523640cdf264b18f0683d71ca9fd8dd40a064` and fingerprint `a46ef8a6c119f733`.
  - Added strict ancestor fingerprint checking on checkpoint loading: verifies `ancestor_hash` against actual ancestor weights and raises `ValueError` on mismatch.
  - Restricted `custom-config` exceptions: strictly forbids loading a `custom-config` checkpoint into a production brain or loading a production checkpoint into a `custom-config` test brain.
  - Cached ancestor weight fingerprint in `_cached_ancestor_hash` to eliminate redundant rehashing.
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/checkpoints.py`](../../mochi/checkpoints.py).
- **Verification:** `test_ancestor_hash_mismatch_rejected` and `test_custom_config_cross_loading_rejected`.

#### Finding 4: Restricted deserialization is not enforced throughout the repository
- **Defect:** Unrestricted `weights_only=False` loads remained in `SimpleMLPController` and three test files; PyTorch dependency floor permitted vulnerable versions.
- **Resolution:**
  - Bumped PyTorch dependency floor in [`pyproject.toml`](../../pyproject.toml) to `torch>=2.10.0` (addressing GHSA-53q9-r3pm-6pq6).
  - Replaced 100% of `weights_only=False` calls with `weights_only=True` across `mochi/grounding/baselines.py`, `tests/test_grounding.py`, `tests/test_learned_mochling_mvp07b.py`, and `tests/test_learned_mochling.py`. Zero unsafe loads remain.
- **Files Modified:** [`pyproject.toml`](../../pyproject.toml), [`mochi/grounding/baselines.py`](../../mochi/grounding/baselines.py), [`tests/test_grounding.py`](../../tests/test_grounding.py), [`tests/test_learned_mochling_mvp07b.py`](../../tests/test_learned_mochling_mvp07b.py), [`tests/test_learned_mochling.py`](../../tests/test_learned_mochling.py).
- **Verification:** Repository-wide grep confirms zero occurrences of `weights_only=False`.

#### Finding 5: Small physics increments do not establish 20 Hz continuous execution
- **Defect:** Synchronous ancestor rehashing in telemetry construction (64 ms per snapshot) and network blocking caused physics wall-clock overruns (~192 ms gaps).
- **Resolution:**
  - Cached the immutable ancestor fingerprint in `MochiCausalBrain._cached_ancestor_hash`, eliminating the 64 ms per-snapshot overhead.
  - Substepped physics with canonical `micro_dt = 0.05s` when elapsed delta exceeds 0.05s, preventing tunneling under speed multipliers.
  - Initially added per-send timeouts (`client.settimeout(0.02)`); Codex reproduced N × 20 ms broadcast stalls. This was blocking I/O and changed the receive timeout. It is now replaced by bounded per-client output and one writer per socket.
  - Reduced average 40-step simulation execution time from 3.15s to **1.681s** (~39 ms/step, comfortably within the 50 ms budget).
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py), [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py).
- **Verification correction:** The loop benchmark establishes processing capacity, and Test 8 checks sampled displacement. Neither establishes wall-clock cadence. Codex measures the public server scheduler separately; synchronous cognition overruns still slow wall time.

---

### Medium Severity Findings (original closure assertions)

#### Finding 6: Legacy checkpoints retain an untrained, unseeded PUSH output
- **Defect:** Constructor seeding occurred after module initialization; 5-to-6 verb migration left an active, unmasked PUSH row.
- **Resolution:**
  - Seeded PyTorch/RNG prior to module initialization in `MochiCausalBrain.__init__`.
  - In `load_bridge_checkpoint()`, when migrating historical 5-verb checkpoints (vocabulary `[LOOK, APPROACH, RETREAT, EAT, WAIT]`), the PUSH row weights are set to 0.0, bias is set to -10000.0, and `supported_verbs` is stored as `[LOOK, APPROACH, RETREAT, EAT, WAIT]`.
  - `compute_valid_action_mask()` masks out any verbs absent from `supported_verbs`, preventing exploration or greedy selection of untrained capabilities.
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/brain/selection.py`](../../mochi/brain/selection.py).
- **Verification:** `test_legacy_5verb_checkpoint_masks_push` in [`tests/terrarium/test_checkpoint_resolution.py`](../../tests/terrarium/test_checkpoint_resolution.py).

#### Finding 7: Cognition accumulation discards residual time
- **Defect:** Accumulator reset to zero on cognitive ticks, causing timing drift across speed multipliers (e.g. 53 ticks vs 60 expected at 3x).
- **Resolution:**
  - Preserved remainder by subtracting `cognition_interval` (`self.time_since_last_cognition -= self.cognition_interval`) instead of zeroing.
  - Initially capped backlog by discarding elapsed cognition intervals. Codex replaces both stepping routes with one fixed-substep implementation that executes each simulated cognition boundary without discarding elapsed time.
- **Files Modified:** [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).
- **Verification:** Unit tests verifying exact 24 cognitive ticks across 160 physics steps at dt=0.06 (9.6s / 0.4s = 24 ticks).

#### Finding 8: Save/load does not provide exact continuation
- **Defect:** Saves omitted motor state, cognition remainder, replenishment queue, inspection sets, mote velocity, and Torch RNG states.
- **Resolution:**
  - Bumped persistence schema to Version 1.1 in [`mochi/terrarium/persistence.py`](../../mochi/terrarium/persistence.py).
  - Serialized and restored creature motor state (`motor_mode`, `motor_target_id`, `motor_velocity`), `time_since_last_cognition`, `replenishment_queue`, `inspected_entity_ids`, `seen_entity_ids`, `mote_velocity`, `last_applied_player_seq`, `SelectionTelemetry`, and full Python/PyTorch RNG states.
- **Files Modified:** [`mochi/terrarium/persistence.py`](../../mochi/terrarium/persistence.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).
- **Verification:** [`tests/terrarium/test_persistence.py`](../../tests/terrarium/test_persistence.py) verifying bit-for-bit trajectory and state continuation across mid-flight saves.
- **Later correction:** Version 1.1 did not enforce brain identity and accepted unsupported schemas. Version 1.2 checks canonical checkpoint ID/digest, ancestor name/hash/revision and runtime configuration before staged restoration. Older/future schemas fail explicitly. Hand position, habitat configuration and memory capacity are restored too.

#### Finding 9: Socket handling can block simulation and lose valid Unicode commands
- **Defect:** Broadcast `sendall()` blocked simulation loop; chunk-based UTF-8 decoding corrupted multi-byte characters split across TCP boundaries.
- **Resolution:**
  - Implemented raw byte buffering (`raw_buffer = bytearray()`) in `mochi/terrarium/server.py`, splitting strictly on newline byte `b"\n"` and decoding UTF-8 only on complete frames.
  - Initially added per-send timeouts; concurrent writes, partial-frame loss, unbounded input and cumulative stalls remained. Codex replaces these with one writer per connection, bounded ACKs, one replaceable snapshot, complete-frame UTF-8 decoding and an input-size limit. The Godot receive/reconnect path is repaired too.
- **Files Modified:** [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py).
- **Verification:** Unit tests testing multi-byte Czech Unicode (`ř` split across two TCP chunks) and slow consumer non-blocking isolation in [`tests/terrarium/test_server.py`](../../tests/terrarium/test_server.py).

#### Finding 10: Grab recovery and stale-command rejection are incomplete
- **Defect:** Monotonic sequence counter did not reject stale mutations (`move_grabbed` with seq=11 executed after seq=12); disconnect left interactions stuck.
- **Resolution:**
  - Enforced strict sequence rejection: commands with `seq < last_applied_player_seq` return `{"status": "stale"}` without mutating world state.
  - Initially enforced only matching entity IDs, not connection ownership. Codex permits one interactive caretaker and read-only spectators, with owner-specific disconnect cleanup.
  - Implemented `clear_caretaker_interactions()` on habitat, session, and server to cleanly release held objects and touch state upon client disconnect.
- **Files Modified:** [`mochi/terrarium/habitat.py`](../../mochi/terrarium/habitat.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py), [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py).
- **Verification:** `test_stale_command_rejection_and_grab_ownership` and `test_server_disconnect_clears_caretaker_interactions`.
- **Later correction:** A stale `end_grab` still cancelled a newer grab, and legacy structural commands accepted stale sequences. Both now reject before mutation.

#### Finding 11: Memory affects both neural computation and external selection rules
- **Defect:** `is_known_harmful` gating was confounded with neural prefix; `force_disable_memory=True` still evaluated gating rules.
- **Resolution:**
  - Added explicit `memory_mode` argument to `get_action_probabilities()` with 4 strictly decoupled modes:
    - `"full"`: Neural memory prefix active + external action-selection gating active.
    - `"none"`: Neural memory prefix zeroed + external action-selection gating disabled.
    - `"neural_only"`: Neural memory prefix active + external gating disabled (`is_known_harmful=False`).
    - `"gating_only"`: Neural memory prefix zeroed + external gating active (`is_known_harmful=True`).
  - Separated raw neural probabilities (`raw_verb_probabilities`) from post-mask probabilities (`post_mask_verb_probabilities`).
  - Ensured `force_disable_memory=True` maps strictly to `memory_mode="none"`.
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`research/claims.md`](../claims.md).
- **Verification:** [`tests/test_memory_ablations.py`](../../tests/test_memory_ablations.py).

#### Finding 12: Pointing evaluation repeats a training scene & Language evaluation couples shape with color
- **Defect:** Counterpoint evaluation repeated identical hardcoded entities (circle/star, red/yellow, fixed distance); language evaluation coupled red with circle and green with triangle.
- **Resolution:**
  - In `generate_counterpoint_pair()`, independently randomized entity shapes, colors, angles, and distances across trials.
  - Matched control: caretaker is present at the exact same spatial coordinates with `gesture_type=CaretakerGesture.NONE` (controlling for caretaker presence and geometry).
  - Dynamically verified `zero_semantic_leakage = True` on encoded sensory batches.
  - In `evaluate_language_causality()`, decoupled shape from color by independently randomizing shapes across red and green entities; added target selection accuracy reporting alongside directional probability deltas.
- **Files Modified:** [`mochi/grounding/caretaker_curriculum.py`](../../mochi/grounding/caretaker_curriculum.py), [`mochi/grounding/social_curriculum.py`](../../mochi/grounding/social_curriculum.py).
- **Verification correction:** These are fresh-seed samples from the generator, without an enforced reserved compositional split. Codex adds equal-length nonsense language controls and tests encoded tensor invariance to hidden labels; its report gives the strongest defensible scope.

#### Finding 13: Holding training supplies a reference absent from ordinary runtime grabs
- **Defect:** Training set `pointed_entity_id=held_ent.id`, whereas runtime grabs do not supply an explicit pointer slot.
- **Resolution:**
  - Updated `generate_holding_sample()` to set `pointed_entity_id=None`, establishing exact parity with runtime grabs.
  - Initially updated the teacher to use `held_entity_id`, which is absent from the neural vector. Codex reproduced the mismatch and changes the teacher to use observable hand/entity geometry.
  - Documented holding support as visual gesture and geometric proximity perception (`CaretakerGesture.HOLD_OBJECT` and hand coordinates `rel_x, rel_y, distance`), not an explicit entity slot pointer.
- **Files Modified:** [`mochi/grounding/caretaker_curriculum.py`](../../mochi/grounding/caretaker_curriculum.py), [`mochi/grounding/teacher.py`](../../mochi/grounding/teacher.py).

#### Finding 14: The live cognition path omits the nest bonus
- **Defect:** `step_cognition()` in `TerrariumSession` did not pass `in_nest` to physiology step.
- **Resolution:**
  - Passed `in_nest=self.habitat.is_in_nest()` to `self.habitat.physiology.step()`.
  - Verified 3x faster fatigue recovery inside nest in live session.
- **Files Modified:** [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).
- **Verification:** `test_nest_fatigue_recovery_bonus_live_session` in [`tests/terrarium/test_session.py`](../../tests/terrarium/test_session.py).

#### Finding 15: Publication can expose inconsistent checkpoint/card/manifest combinations
- **Defect:** Multi-step upload calls left potential for partial/inconsistent releases.
- **Resolution:**
  - Rewrote [`scripts/publish_checkpoint.py`](../../scripts/publish_checkpoint.py) to validate checkpoint schema, digests, and metadata first.
  - Published all artifacts (`README.md`, `childes_mvp07b_bridge.pt`, `childes_mvp010_bridge.pt`, and JSON manifests) in a single atomic `HfApi.create_commit()` operation using `CommitOperationAdd`.
  - Released commit `d93f05159c57d62368168e39810e050cde55eff7` on Hugging Face.
- **Files Modified:** [`scripts/publish_checkpoint.py`](../../scripts/publish_checkpoint.py).
- **Verification:** Verified atomic commit creation and verified download from scratch.

#### Finding 16: Speech verification still claims grounding from nonempty output
- **Defect:** TEST 9 asserted nonempty string output and claimed grounded speech.
- **Resolution:**
  - Renamed TEST 9 in `playtest_validator.gd` to **"TEST 9: Caretaker Dialogue Protocol & Prefix-Conditioned Generation"**.
  - Updated reports, docstrings, and claims to describe speech output as **ancestral BabyLM continuation conditioned on motor-trained sensory prefixes and dialogue context**, explicitly noting the absence of a next-token speech training objective.
- **Files Modified:** [`terrarium/scripts/playtest_validator.gd`](../../terrarium/scripts/playtest_validator.gd), [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).

#### Finding 17: Terrarium logs omit required scientific audit dimensions
- **Defect:** Session logs retained summary fields but omitted the stipulated 7-dimensional audit record.
- **Resolution:**
  - Upgraded session telemetry in `_step_cognition()` to write `telemetry_format: "scientific_audit_v1"` capturing all 7 dimensions per tick:
    1. Ground truth world state (`creature_pos`, `entities`, `held_entity_id`, `is_caretaker_touching`);
    2. Sensory observation (`current_obs.to_dict()`);
    3. Body & working state (`body_state`, `working_state`);
    4. Model input representations & context (`dialogue_context_tokens`, `last_caretaker_utterance`, `last_selection_telemetry`, `memories_retrieved`);
    5. Proposed action;
    6. Executed action (with status code);
    7. Outcome / reward / physiological deltas (`deltas`, `nutrition_gained`, `reward`, `memory_written`).
- **Files Modified:** [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py).

---

### Low & Nit Findings (2/2 Resolved)

#### Finding 18: HF metadata and source-licence attribution are misleading
- **Defect:** Model card declared `library_name: transformers` (implying standalone model); claimed Mochi source is documented as MIT-licensed without a repository license.
- **Resolution:**
  - Removed `library_name: transformers` from [`huggingface/README.md`](../../huggingface/README.md).
  - Clarified licensing note: documented upstream Instanton code and weights as MIT-licensed while preserving cautious third-party dataset provenance language (`docs/licensing_third_party.md`).
- **Files Modified:** [`huggingface/README.md`](../../huggingface/README.md).

#### Finding 19: Literal newline escapes in docstring
- **Defect:** `trainable_parameter_count()` contained literal `\n` escapes in docstring.
- **Resolution:**
  - Formatted docstring with standard source newlines.
- **Files Modified:** [`mochi/brain/causal.py`](../../mochi/brain/causal.py).

---

## Acceptance Verification Results

All tests executed cleanly on CPU without discrete GPU dependencies:

```bash
# 1. Full PyTest Suite
pytest -v
# Output: 154 passed, 4 xfailed, 2 warnings in 30.13s

# 2. In-Engine Godot Playtest Validator
bash scripts/run_playtest_validation.sh
# Output:
# TEST 1: Caretaker Cursor Follows Mouse Motion -> PASS
# TEST 2: Drag Red Circle From A to B -> PASS
# TEST 3: Click-and-Hold Visible Mochling Sets Touch State -> PASS
# TEST 4: Right-Click Yellow Square Sets Pointed State/Highlight -> PASS
# TEST 5: Right-Click Empty Ground Clears Pointed State -> PASS
# TEST 6: Sequence Tracking & Stale Snapshot Reconciliation -> PASS
# TEST 7: Caretaker Supplies Shelf Drag-Drop Spawning -> PASS
# TEST 8: Continuous Locomotion & Living Terrarium Movement (0.0806 m max step) -> PASS
# TEST 9: Caretaker Dialogue Protocol & Prefix-Conditioned Generation -> PASS
# ✅ ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY

# 3. CPU Latency Benchmark (40 steps @ 20 Hz, 2.0 sim sec)
python3 -c "..."
# Output: Total time 1.681s (average step latency 39.26 ms; 39/40 steps under 50 ms budget)
```

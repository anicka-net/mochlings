# Sol 6.1 Re-Review Handoff: PR #4 (MVP-0.10.2 Integrity Closure)

**Target Reviewer:** Sol 6.1  
**Pull Request:** PR #4 (`fix/mvp-0.10.1-integrity`)  
**Branch:** `fix/mvp-0.10.1-integrity`  
**Base:** `main`  
**Date:** 2026-10-05  
**PR State:** **OPEN & UNMERGED** (Awaiting Sol 6.1 Independent Re-Review)

---

## Superseding handoff

The subsequent Codex audit of `c85bb64a567a83716b90323a43235ee39a9f5e02` found surviving defects. Use [codex-pr4-final-integrity-pass.md](codex-pr4-final-integrity-pass.md) and the resulting PR head for re-review. The earlier matrix and counts below are historical Gemini assertions, not independently confirmed closure.

## Overview

In response to the independent audit by Sol 6.1 ([`research/reviews/sol61-pr4-mvp0101-review.md`](sol61-pr4-mvp0101-review.md), reviewed head SHA: `633003e17e2d23dc5d3e53a1075e4620a7cc9dfc`, verdict: `REQUEST CHANGES`), Gemini initially claimed all **19 findings** (5 High, 12 Medium, 1 Low, 1 Nit) were repaired, systematically tested on CPU, and documented. The superseding Codex handoff above records which defects survived and their later repairs.

The review report `sol61-pr4-mvp0101-review.md` has been preserved completely unchanged as authoritative historical audit evidence.

---

## Resolution Index by Finding

| Finding | Severity | Topic | Primary Repair Commits / Files | Verification Evidence |
|---|---|---|---|---|
| **1. Named Checkpoints** | High | Checkpoint identity & immutability | [`mochi/checkpoints.py`](../../mochi/checkpoints.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | Pin to immutable HF commit `d93f05159c57d62368168e39810e050cde55eff7`, SHA-256 pre-check, atomic replace via `dir=local_path.parent`, `.provenance.json` sidecar. 13 tests pass in `test_checkpoint_resolution.py`. |
| **2. Empty/Incomplete Load** | High | Checkpoint schema & serialization | [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/grounding/trainer.py`](../../mochi/grounding/trainer.py) | `load_bridge_checkpoint()` enforces required module keys and rejects `{}`; `SensorimotorTrainer` delegates directly to canonical serializer. |
| **3. Ancestor Identity** | High | Ancestor model & tokenizer integrity | [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/checkpoints.py`](../../mochi/checkpoints.py) | Pinned ancestor revision `46b523640cdf264b18f0683d71ca9fd8dd40a064`, ancestor hash `a46ef8a6c119f733`, verified during bridge load; `custom-config` restricted from production cross-loads. |
| **4. Restricted Deserialization** | High | Security (GHSA-53q9-r3pm-6pq6) | [`pyproject.toml`](../../pyproject.toml), [`mochi/grounding/baselines.py`](../../mochi/grounding/baselines.py), tests | PyTorch floor bumped to `torch>=2.10.0`. All `weights_only=False` calls replaced with `weights_only=True`. Zero unsafe loads remain. |
| **5. Runtime Cadence** | High | Scheduling & CPU wall-clock | [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py), [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py) | Cached ancestor hash eliminates 64 ms snapshot overhead; non-blocking broadcast with 20 ms timeout; 40 steps executed in 1.681s (~39 ms/step, 39/40 < 50 ms budget); Godot test 8 passes at 0.0806 m max displacement (<0.18 m). |
| **6. Legacy 5-Verb Head** | Medium | Backward compatibility & seeding | [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/brain/selection.py`](../../mochi/brain/selection.py) | Seed before initialization; PUSH masked with weight 0, bias -10000.0, and `supported_verbs` masking in `compute_valid_action_mask()`. |
| **7. Cognition Remainder** | Medium | Cadence & speed multipliers | [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | Deducts `cognition_interval` while preserving remainder; verified 24 decisions across 160 steps at dt=0.06 (9.6s / 0.4s). |
| **8. Save/Load Continuation** | Medium | Persistence fidelity | [`mochi/terrarium/persistence.py`](../../mochi/terrarium/persistence.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | Schema bumped to 1.1; restores motor velocity/target/mode, timers, replenishment queue, inspection sets, mote velocity, seq, telemetry, and PyTorch RNG. Bit-for-bit trajectory continuation verified. |
| **9. Socket Transport** | Medium | TCP framing & backpressure | [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py) | Bytearray buffering on `b"\n"` before UTF-8 decode prevents character corruption; client write timeouts isolate slow consumers. Tested on fragmented Czech characters (`ř`). |
| **10. Interaction Lifecycle** | Medium | Stale sequence & grab ownership | [`mochi/terrarium/habitat.py`](../../mochi/terrarium/habitat.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py), [`mochi/terrarium/server.py`](../../mochi/terrarium/server.py) | Stale sequence mutations rejected (`status: "stale"`); grab ownership enforced; `clear_caretaker_interactions()` called on disconnect. |
| **11. Memory Ablations** | Medium | Causal attribution & selection rules | [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`research/claims.md`](../claims.md) | `memory_mode` decouples neural memory from external action gating (`"full"`, `"none"`, `"neural_only"`, `"gating_only"`). Tested in `tests/test_memory_ablations.py`. |
| **12. Holdout Evaluations** | Medium | Pointing & language evaluations | [`mochi/grounding/caretaker_curriculum.py`](../../mochi/grounding/caretaker_curriculum.py), [`mochi/grounding/social_curriculum.py`](../../mochi/grounding/social_curriculum.py) | Independently randomized shapes, colors, angles, distances for counterpoint holdouts with matched idle-caretaker controls; dynamic `zero_semantic_leakage` verification; shape-color decoupling in language tests. |
| **13. Holding Parity** | Medium | Information parity | [`mochi/grounding/caretaker_curriculum.py`](../../mochi/grounding/caretaker_curriculum.py), [`mochi/grounding/teacher.py`](../../mochi/grounding/teacher.py) | Holding samples set `pointed_entity_id=None` matching runtime grab; documented as gesture/proximity perception (`HOLD_OBJECT` + coordinates). |
| **14. Live Nest Bonus** | Medium | Physiology & game consequences | [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | `step_cognition()` passes `in_nest=self.habitat.is_in_nest()`; live session 3x fatigue recovery verified. |
| **15. Atomic HF Release** | Medium | Release consistency | [`scripts/publish_checkpoint.py`](../../scripts/publish_checkpoint.py) | Pre-validated artifacts, payloads, and digests published atomically via `HfApi.create_commit()` with `CommitOperationAdd`. Released commit `d93f05159c57d62368168e39810e050cde55eff7`. |
| **16. Speech Terminology** | Medium | Scientific qualification | [`terrarium/scripts/playtest_validator.gd`](../../terrarium/scripts/playtest_validator.gd), [`mochi/brain/causal.py`](../../mochi/brain/causal.py), [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | TEST 9 renamed to "Caretaker Dialogue Protocol & Prefix-Conditioned Generation"; documented as ancestral continuation without next-token speech loss. |
| **17. Audit Logging** | Medium | Scientific telemetry contract | [`mochi/terrarium/session.py`](../../mochi/terrarium/session.py) | `log_entry` records complete 7 dimensions (world state, observation, body state, model inputs/tokens/telemetry, proposed action, executed action, outcome/deltas). |
| **18. HF Model Card** | Low | Distribution metadata & license | [`huggingface/README.md`](../../huggingface/README.md) | Removed `library_name: transformers`; corrected licensing statement to cite upstream Instanton code/weights without ungrounded Mochi licence assertion. |
| **19. Docstring Formatting** | Nit | Code presentation | [`mochi/brain/causal.py`](../../mochi/brain/causal.py) | Formatted `trainable_parameter_count()` with clean source newlines. |

---

## Atomic HF Distribution Verification

The complete set of release files was published in a single atomic commit:

- **Repository:** `anicka/mochlings`
- **Immutable Commit SHA:** `d93f05159c57d62368168e39810e050cde55eff7`
- **Published Artifacts & Digests:**
  - `childes_mvp07b_bridge.pt` (SHA-256: `e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235`)
  - `childes_mvp07b_bridge.pt.manifest.json`
  - `childes_mvp010_bridge.pt` (SHA-256: `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922`)
  - `childes_mvp010_bridge.pt.manifest.json`
  - `README.md` (clean frontmatter without `library_name: transformers`)

Fresh download and verification from this commit succeeded without warnings, installing atomically and verifying SHA-256 digests.

---

## Local Test Suite & In-Engine Validation

```bash
# 1. Full PyTest Suite
pytest -v
# Result: 154 passed, 4 xfailed (historical MVP-0.7a gate markers), 2 warnings in 30.13s

# 2. In-Engine Godot Playtest Validator
bash scripts/run_playtest_validation.sh
# Result: All 9 in-engine tests PASSED (locomotion max step 0.0806 m; dialogue protocol verified)

# 3. CPU Latency Benchmark
# Result: 40 steps advanced 2.0 sim sec in 1.681 real sec (~39.26 ms avg latency, 39/40 < 50 ms)
```

---

## Status of PR #4

PR #4 remains **OPEN** and **UNMERGED**, containing all commits from this integrity pass. Ready for Sol 6.1's re-review.

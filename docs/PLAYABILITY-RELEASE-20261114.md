# Default Game Playability Release (`--family-demo --offline`) — 2026-11-14

This document records the engineering fixes, architecture, pre-committed evaluation results, causal memory verification, and integrated Godot playtest verification making a fresh launch of:

```bash
python -m mochi.terrarium.cli --family-demo --offline
```

genuinely playable end-to-end on CPU:

**Explore -> find food -> eat -> retain useful experience -> recover -> interact -> nest -> reproduce -> care for a newborn -> continue playing.**

---

## 1. Root Causes Diagnosed

1. **Unadapted `mvp-0.11` newborn bootstrapping failure (`baseline_dev_fixed.json`):**
   - Founders (`mochi-1`, `mochi-2`) benefitted from memory bias + `cozy-v2`, reaching `5/5` autonomous feeding on dev seeds `[42, 101, 102, 103, 104]` (mean `10.5` meals), but `0/5` paired legitimately without caretaker guidance/nest assistance, and newborns (`mochi-3`, seeded with `0` engrams) suffered `0/5` autonomous meals (`0.0` mean meals, `53.85%` ticks exhausted, `28.6%` meaningful decisions, `0.155` mean energy, `0.960` mean hunger).
2. **Motor controller OOD regressions on live terrarium transitions (diagnosed & resolved while building `MotorForagingAdapter`):**
   - `CaretakerPercept` (present idle caretaker cursor normalized into room-scale coordinates `[-18..18, -14..14]`) was absent from synthetic terrarium counterfactual training scenarios, shifting `global_proj` activations OOD during live terrarium ticks.
   - `WorkingInteractionState` rejection and post-look/post-eat transitions (`EAT + REJECTED_NOT_EDIBLE`, `EAT + SUCCESS`, `PUSH + REJECTED_NOT_MOVABLE`, satiated conservation, and harmful-only retreat) were underrepresented in counterfactual training, causing `LOOK -> EAT rock` loops and pointless long chases after wandering stimuli while low-energy/satiated.
3. **Memory-lab channels disabled in default non-legacy sessions:**
   - Memory-target pointer bias (`memory_target_bias_enabled`), reconsolidation (`memory_reconsolidation_enabled`), and target-aware engram deduplication (`merge_requires_target_match`) were previously gated to narrower garden-lab configurations instead of active in non-legacy (`cozy-v2`) play.
4. **Player-assisted nesting workflow & UI clarity:**
   - Adults far across the 36x14 layered habitat lacked an explicit, honest player-assistance interaction to walk into the nest, and `FamilyUI` did not keep `"use Hand Feed below"` visible while guiding already-nested adults that still needed energy or hunger care.

---

## 2. Implemented Changes

- **Cue-invariant CPU motor controller adapter (`mochi/brain/motor_adapter.py`, `mochi/adapters/motor_foraging_v1.pt`, `scripts/train_motor_adapter.py`):**
  - Trained offline CPU-only (`114,404` bytes) with zero privileged labels (`EntityType`, `is_edible`, `nutrition`, `is_movable` never enter adapter features).
  - Auto-resolved by `mochi/terrarium/cli.py` via `--motor-adapter auto` (`mochi/adapters/motor_foraging_v1.pt`), loaded cleanly with `map_location="cpu"` in `TerrariumSession`, `PopulationSession`, `SharedWorldRuntime`, and `PopulationSaveManager`, alongside `--speech-adapter auto` (`artifacts/language-l1-20261107/adapter-grounded.pt`).
  - Integrated into `MochiCausalBrain.forward_prefix_and_text` (`mochi/brain/causal.py`): applies bounded cue-relational `delta_v` / `delta_t` residuals, compresses noisy base slot logits (`target_logits * 0.3 + delta_t`), and uses `_motor_context_memories()` to keep distinct `(visible_cue, verb, polarity)` engrams available without truncating or altering the `max_retrieved_memories` telemetry/prefix list.
  - Inline training verification (`scripts/train_motor_adapter.py`): `val_proc=1.0`, `compositional_test=1.0`, `counterfactual_test=1.0`, `terrarium_heldout_pairs (n=480): verb_acc=0.975, target_acc=0.9271, action_acc=0.9146`, `Caretaker eval (n=120): 1.0 (zero_semantic_leakage=True)`, `Language causality (n=30): 1.0`.
- **Default `cozy-v2` pacing + active memory-lab channels (`mochi/terrarium/population.py`):**
  - `_memory_lab_active()` enables `memory_target_bias_enabled`, `memory_reconsolidation_enabled`, and `merge_requires_target_match` whenever `care_profile != CARE_PROFILE_LEGACY` (`cozy-v2` default for `--family-demo`).
- **Explicit honest caretaker nest-guidance (`mochi/actions/schema.py`, `mochi/terrarium/protocol.py`, `mochi/terrarium/population.py`, `mochi/terrarium/population_session.py`, `mochi/terrarium/explanation.py`, `terrarium/scripts/family_ui.gd`, `terrarium/scripts/main.gd`):**
  - Added `GuideToNestCommand` (`guide_to_nest`), `SharedWorldRuntime.request_guide_to_nest`, and `_apply_caretaker_guide_tick` tagged `source='caretaker'` with `ActionStatus.CARETAKER_INTERVENTION` (`explanation.py` returns `None` for `caretaker` source; zero fabricated engrams or fake neural mating intent).
  - Added `Call to Nest` (`BtnGuide`) and improved pairing readiness / hand-feed hints in `FamilyUI` (`terrarium/scripts/family_ui.gd`).
- **Tests & validation updates (`tests/terrarium/test_playability_integration.py`, `tests/terrarium/test_spatial_history.py`, `terrarium/scripts/playtest_validator.gd`):**
  - Added `tests/terrarium/test_playability_integration.py` covering `MotorForagingAdapter` CPU loading, memory causality, `guide_to_nest` validation, and non-fabrication invariants.
  - Updated `test_loading_a_save_starts_a_new_window_and_adopts_the_loaded_history` setup (`tests/terrarium/test_spatial_history.py`) so an edible item is positioned within hand-feed reach of `actors[0]` when autonomous founders eat nearby starter berries quickly.
  - Updated `TEST 10` in `terrarium/scripts/playtest_validator.gd` to lock manual camera pan before right-clicking `yellow_rock` under scrolled camera so incoming `WorldState` snapshots from `move_hand` do not lerp overview scroll mid-click.

---

## 3. Quantitative Playability Results vs. Frozen Thresholds

Thresholds were frozen in `artifacts/playability-20261114/THRESHOLDS.md` prior to final evaluation (`artifacts/playability-20261114/eval_playability.py`, `--founder-ticks 450 --newborn-ticks 450 --guide`, `cozy-v2`, `motor_foraging_v1.pt` + grounded speech adapter, default seed-derived newborns starting with `0` engrams). Source artifact: `artifacts/playability-20261114/final_eval_both.json` (plus `artifacts/playability-20261114/baseline_dev_fixed.json` on dev seeds `[42, 101..104]`, 400 founder / 400 newborn ticks).

| Criterion | Frozen Target (Held-Out) | Baseline Dev (`n=5`) | Final Dev (`n=5`, `42, 101..104`) | Final Held-Out (`n=10`, `201..210`) | Final Combined (`n=15`) |
|---|---|---|---|---|---|
| Both founders `>= 1` autonomous meal | `>= 8/10` | `5/5` | `5/5` | `10/10 (100%)` | `15/15 (100%)` |
| Legitimate pairing + birth (`guide_to_nest` allowed) | `>= 8/10` | `0/5` (paired legitimately) | `5/5` (17 guide ticks) | `10/10 (100%)` (17 guide ticks) | `15/15 (100%)` |
| Newborn `>= 1` autonomous meal (`0` init engrams) | `>= 7/10` | `0/5` | `5/5` | `10/10 (100%)` | `15/15 (100%)` |
| Founder exhausted `%` (mean) | `<= 25%` | `0.00%` | `0.00%` (max `0.00%`) | `0.00%` (max `0.00%`) | `0.00%` |
| Newborn exhausted `%` (mean) | `<= 30%` | `53.85%` (max `60.0%`) | `0.00%` (max `0.00%`) | `0.00%` (max `0.00%`) | `0.00%` |
| Founder meaningful decisions `%` (mean) | `>= 15%` | `74.75%` | `96.44%` (min `96.44%`) | `96.44%` (min `96.44%`) | `96.44%` |
| Newborn meaningful decisions `%` (mean) | `>= 25%` | `28.60%` | `87.82%` (min `81.56%`) | `86.78%` (min `81.56%`) | `87.13%` |
| Newborn food-contact-to-success `%` (mean) | `>= 10%` | `0.00%` (N/A, 0 meals) | `16.06%` (min `4.55%`) | `18.94%` (min `4.55%`) | `17.98%` |
| Newborn init engrams -> post-forage positive EAT engrams | `0` init, `>= 1` earned | `0` -> `0` | `0` -> `9..14` | `0` -> `9..14` | `0` -> `9..14` |
| 3-actor CPU latency (mean / `p95` max) | `<= 100 ms` / `<= 150 ms` | — | `8.94 ms` / `10.97 ms` | `8.97 ms` / `10.89 ms` | `8.96 ms` / `10.97 ms` |

Additional trajectory details across `COMBINED_15` (`final_eval_both.json`):
- **Founders:** first meal tick `min=3, median=3, max=3`; meals `min=5, mean=11.50, max=18`; `food_contact_to_success_rate` mean `40.35%`; mean energy `0.822`, mean hunger `0.180`; memories retrieved on `437`–`450` ticks (mean `441.0`); failed `EAT` totals across 30 founder runs: `food_or_other:rejected_unknown_target: 45`, `nest:rejected_not_edible: 30`, `peer:rejected_not_edible: 30`.
- **Newborns:** first meal tick `min=5, median=5, max=5`; meals `min=9, mean=11.67, max=14`; resting mean `2.59%` (max `5.56%`); mean energy `0.725`, mean hunger `0.174`; failed `EAT` totals across 15 newborn runs: `nest:rejected_not_edible: 15`, `peer:rejected_not_edible: 30`, `yellow_rock_2:rejected_not_edible: 7`.

---

## 4. Causal Memory, Speech, & Persistence Verification

Recorded in `artifacts/playability-20261114/causal_speech_probe.json` (seed 42):
- **Auto-resolved adapters:** `artifacts/language-l1-20261107/adapter-grounded.pt` (speech) and `mochi/adapters/motor_foraging_v1.pt` (motor).
- **Newborn bootstrapping:** `mochi-3` started with `0` engrams and retained `6` engrams after 60 ticks.
- **Grounded dialogue (`say`):** `mochi-1` replied `"I am ready to play."` (`ok`); `mochi-3` replied `"I am hungry."` (`ok`).
- **Causal memory ablation & counterfactual cue swap on `mochi-3`:**
  - `live_engrams`: `p_eat = 0.9998`, `p_red_slot = 0.9990`, `p_blue_slot = 0.0003`, `p_nest_slot = 0.0007`
  - `set_memory_enabled(False)`: `memories_retrieved = 0`, `p_eat = 0.0`, `p_approach = 1.0`
  - Counterfactual cue swap (red berry experience swapped to blue): `p_eat = 1.0`, `p_red_slot = 0.0`, `p_blue_slot = 0.9998`, `p_nest_slot = 0.0002`
  - Object specificity (negative `nest` + positive `berry`): `p_eat = 1.0`, `p_berry_slot = 0.9998`, `p_nest_slot = 0.0002`
- **Save / load identity & per-actor memory banks:** saving and loading preserved actor IDs `["mochi-1", "mochi-2", "mochi-3"]` and distinct bank sizes `{"mochi-1": 6, "mochi-2": 8, "mochi-3": 6}` (`exact_match = true`).

---

## 5. Integrated Godot & Full Test Suite Verification

- **Python suite (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/pytest`):** `1082 passed, 5 skipped, 5 xfailed` in `173.85s` (`0` failures; 5 skipped in `tests/terrarium/test_mcp_caretaker.py`, 5 xfailed across `tests/terrarium/test_binding_module.py` and `tests/test_learned_mochling.py`).
- **Godot headless GDScript suites (`/usr/bin/godot --headless --path terrarium --script res://scripts/<suite>`):** all `15` `*tests.gd` validators exited `0`.
- **Godot Xvfb pointer & framing validation (`scripts/run_playtest_validation.py`):** exited `0` (`PASS: split UTF-8, reconnect framing, frame bound, local drag cleanup` + `ALL IN-ENGINE POINTER PLAYTEST VALIDATIONS PASSED SUCCESSFULLY`).
- **Real `--family-demo --offline` Godot playtest (Xvfb, ephemeral port):** connected Godot `main.tscn` at 4x speed to `python -m mochi.terrarium.cli --headless --family-demo --offline`, observed both founders forage (`4` and `5` memories), clicked `Call to Nest`, exercised `Hand-feed (F6)` on `mochi-1`, clicked `Pair Mochlings`, observed nesting ceremony and birth of `mochi-3` (`Zaemuzu`, `0` initial engrams), observed `mochi-3` forage (`3` memories retained), and received `say` reply `"I am ready to play."` (`exit 0`, screenshots verified in `artifacts/playability-20261114/godot_family_playtest/`).

# Project Mochi — Activation Steering Architecture Map (`exp1`)

This document maps the **exact implemented decision pathway** in `anicka-net/mochlings` (`main` + `feat/activation-steering-exp1`) for the default `--family-demo --offline` runtime (`mvp-0.11` causal transformer + `mochi/adapters/motor_foraging_v1.pt`), verified directly against `mochi/brain/causal.py`, `mochi/brain/motor_adapter.py`, `mochi/brain/selection.py`, `mochi/memory/bank.py`, and `mochi/terrarium/population.py`.

---

## 1. End-to-End Decision Pathway

```text
Observation + RollingInteractionContext + EngramMemoryBank
  ├──► SensoryEncoder.encode([obs]) ─────────────────────────► EncodedSensoryBatch
  │      body_vector [1,4], shape_ids [1,8], color_ids [1,8],
  │      spatial_features [1,8,3], entity_mask [1,8],
  │      caretaker_vector [1,18], working_vector [1,21],
  │      slot_to_entity_id
  ├──► EngramMemoryBank.retrieve(..., top_k=4,
  │      refresh_keys=memory_reconsolidation_enabled) ───────► mem_list (<=4)
  │      └─► _motor_context_memories(obs, mem_list) ───────► motor_mems (<=8 cue-diverse)
  │
  ▼
MochiCausalBrain.build_prefix_inputs()                       Sequence [1, 16 + L_text, 512]
  │  Layout: [BODY (1)] [ENTITY_1..8 (8)] [CARETAKER (1)]
  │          [WORKING (1)] [MEMORY_1..4 (4, zero-padded)]
  │          [TEXT (L_text)] [ACTION_QUERY (1, index -1)]
  ▼
GPT-2 Causal Transformer (self.model.base_model, 6 blocks, d_model=512, ancestor a46ef8a6c119f733)
  │  last_hidden [1, 16 + L_text, 512]
  ├──► entity_states = last_hidden[:, 1:9, :]   [1, 8, 512]
  └──► query_state   = last_hidden[:, -1, :]    [1, 512]   ◄══ STEERING INTERVENTION LOCUS
         │                                                      (h' = h + alpha * d_unit)
         ├──► verb_head(query_state) ─────────► base_verb_logits   [1, 6]
         └──► q_proj(query_state) · k_proj(entity_states) / sqrt(512)
              + null_target_logit ────────────► base_target_logits [1, 9]

  ╔══ OFF-TRANSFORMER PARALLEL RESIDUALS (do NOT read GPT-2 hidden states) ══╗
  ║  1. MotorForagingAdapter(batch, memories=motor_mems, observations=[obs]) ║
  ║     (reads raw batch geometry, body/working/caretaker, cue-mem match)    ║
  ║     ──► (delta_v [1, 6], delta_t [1, 9] clamped to [-5, +5])             ║
  ║                                                                          ║
  ║  2. _memory_target_pointer_bias(bias_source, slot_to_entity_id)          ║
  ║     (reads retrieved engram target_id + outcome + verb; if enabled)      ║
  ║     ──► pointer_bias [9] (+/-10.0 on matching visible entity slots)      ║
  ╚══════════════════════════════════════════════════════════════════════════╝
         │
         ▼
Logit Combination (in causal.py:forward_prefix_and_text & decide):
  verb_logits   = base_verb_logits + delta_v                     (if motor_adapter.enabled)
  target_logits = base_target_logits * 0.3 + delta_t             (if motor_adapter.enabled)
                + pointer_bias                                   (if memory_target_bias_enabled)
         │
         ▼
OrganismActionSelector.select_action()
  1. is_known_harmful = _contact_has_harmful_memory(obs, motor_mems)
  2. preferred_target = preferred_visible_target_id(target_logits, slots)
  3. valid_verb_mask  = compute_valid_action_mask(...)
     - applies physical reach/contact rules, LOOK repeat cooldown,
       harmful-contact APPROACH override, caretaker pointing rules
  4. Bounded exploration check (RNG = actor brain.action_selector.rng):
     - active only if at_contact and (curiosity >= 0.30 or hunger >= 0.35)
     - if rng.random() < p_explore: sample masked_v_logits / 0.7
     - else: deterministic argmax(masked_v_logits)
  5. Conditioned on chosen verb (unless WAIT):
     - apply_target_validity_mask(verb, target_logits, ...)
     - mask null slot 0 if entities exist; argmax(masked_t_logits)
         │
         ▼
ProposedAction = Action(verb, target_id)
         │
         ▼
SharedWorldRuntime._run_cognition() / World Execution
  1. Pre-action body gates: family ceremony > exhaustion > fatigue_rest > caretaker_guide > controller
  2. TerrariumHabitat.apply_cognitive_action(...) -> ActionOutcome (e.g. success, rejected_*)
  3. PhysiologyEngine.step(...) + circadian rest + working_state update
  4. Episodic memory write (`process_experience`, skipped for non-controller sources)
```

---

## 2. Critical Architectural Implications for Activation Steering

1. **Exact Intervention Tensor (`ACTION_QUERY` hidden state):**
   - `query_state = last_hidden[:, -1, :]`, shape `[B, 512]`, `dtype=torch.float32`, CPU L2 norm ≈ `33.16` on `mvp-0.11`.
   - Because GPT-2 is causally masked and `[ACTION_QUERY]` sits at the sequence terminus (`-1`), intervening at `query_state` (post-`ln_f`) or inside transformer block `h[l][:, -1, :]` leaves `[BODY]`, `[ENTITY_1..8]`, `[WORKING]`, `[MEMORY_1..4]`, and `[TEXT]` keys/values unaltered and propagates into **both** `verb_head` and `target_query_proj`.
2. **Verb Head vs Target Pointer Asymmetric Bypass (`MotorForagingAdapter` + `memory_target_bias`):**
   - `MotorForagingAdapter` (`mochi/brain/motor_adapter.py`) never reads `last_hidden` or `query_state`; it computes `(delta_v, delta_t)` directly from raw `EncodedSensoryBatch`, `Observation`, and `motor_mems`.
   - `verb_logits` sums `verb_head(query_state) + delta_v`. Here `delta_v` reaches roughly `[-6.6, +8.0]`, so a transformer perturbation must compete cleanly against `delta_v` without needing pathological out-of-distribution `alpha`.
   - `target_logits` compresses base pointer scores by `0.3` (`base_target_logits * 0.3 + delta_t + pointer_bias`) where `delta_t ∈ [-5, +5]` and `pointer_bias = ±10.0`. Thus, when a remembered food object and a novel object are both visible, off-transformer target pathways create a large (~18-logit) preference moat that transformer-only steering on `[ACTION_QUERY]` does **not** easily overturn — a testable structural property measured explicitly in `PROTOCOL.md`.
3. **Checkpoint & Determinism Boundaries:**
   - Bridge checkpoint: `mvp-0.11` (`checkpoints/grounding/childes_mvp011_bridge.pt`, SHA-256 `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`).
   - Motor adapter: `mochi/adapters/motor_foraging_v1.pt` (`motor_foraging_v1`).
   - Per-actor state & RNG ownership: world dynamics use `world.rng`, action exploration uses `brain.action_selector.rng`, and birth/genetics uses `family.rng`. Snapshot-forked trajectory evaluations must clone complete actor + world + memory bank + selector/world/family RNG states and restore them before every counterfactual arm.

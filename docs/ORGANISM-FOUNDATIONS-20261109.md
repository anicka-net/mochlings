# Organism foundations, 2026-11-09 — consolidated state and next decision

This is the handoff for the consolidation mission: one integration branch, the review defects
fixed with versioned evidence, the memory-binding diagnosis, and the single preregistered
language run. It records what was measured rather than what was hoped, including two measured
failures.

**Branch** `integration/organism-foundations-20261109`, based on `origin/main` = `a73c5fe`
(PR #44 merge), worktree `/tmp/wt-int`, head `1640765` before the handoff commits.
`main` is untouched; no branch was deleted or force-pushed; #34/#39/#41/#42 stay open.

## 1. Integration

Full disposition table with original heads and resulting commits:
[`docs/INTEGRATION-MANIFEST-20261109.md`](INTEGRATION-MANIFEST-20261109.md).

- **#39** Living Lab L0 design — merged (`781f8c3`), then its evidence contract **corrected**
  (`2c1d8cb`) because the shipped verifier did not enforce the identity the document claimed.
- **#41** Living Lab card prototype — merged (`46a4b53`), then its numeral fabrication **removed**
  (`2c1d8cb`) and its registry moved inside the Godot resource tree.
- **#42** H2 garden memory ablation — merged (`d0893a4`), then its target-head measurement
  **corrected** (`e6a0ec3`) with new versioned evidence.
- **#34** negative-outcome study — merged (`cdf3a96`) with a README index conflict resolved. Its
  one runtime hook (`research_rejection_engram_reward`) is `None` by default and changes no
  default path; it is kept only because it is inert and pinned by its regression test.

Nothing became a gameplay default. `cozy-v2` remains the default care profile; garden, Living Lab
and all research hooks stay opt-in. `mvp-0.11` weights are unchanged (`03b754aa…`).

## 2. Review defects fixed (with the evidence preserved)

| defect | fix | how it was proved |
| --- | --- | --- |
| **#39** `resolve()` accepted a local id from another recording; numeric parameters accepted any matching number anywhere; case coverage was by unique ticks; care events had no identity | `source-ref/2` + `living-lab-explain/1.1`: a reference names case + session + actor + epoch + object identity; `binds` declares the field backing every parameter; absent evidence must be a failure or an explicit downgrade | 20 adversarial mutation tests (`tests/terrarium/test_living_lab_event_integrity.py`); six original fixtures still validate; the v1 document is preserved under `artifacts/living-lab-20261102/superseded/` |
| **#41** the card fabricated `0.45` / `0.975` / `0.28` for absent parameters, asserted a body gate a quiet tick did not record, defaulted provenance to `mvp-0.11`, and read its registry from outside the exported resource tree | every row is built only from present parameters (absent ⇒ suppressed, or printed as `not recorded`); an event-local `numerals` array is ignored; the packaged copy inside `res://art/guides/living-lab/` is byte-identical to the assembled document, verified by `package_registry.py --check` | Godot suite **389 checks, 0 failures**, including new tests 10–12 for invented numbers, `numerals` bypass and false body-gate claims |
| **#42** `_target_top3()` re-ran the forward pass without the memory condition; the replacement intervention was truncated by `max_retrieved_memories = 4` and was byte-identical to `minus_focus` | target distribution comes from the same result object as the verbs, with the runtime slot mapping; the replacement flips the focus engram's recorded outcome in its own slot and records `in_retrieval_budget` / `perceptual_vector_identical` / `only_outcome_changed`; `n_effective` is reported separately from `n` | corrected outputs are new evidence `h2-targetfix-20261109/1`; the originals `h2-results-g{1,2}.json` are byte-unchanged; measured: memory present vs blind verb TV 0.86–0.99, target TV 0.10–0.17, flipping only the stored outcome moves the target at TV 0.997 |

Remaining blockers carried forward (not fixed, deliberately):

- The **card is a prototype**, not wired into live gameplay; a human playtest per
  `docs/PLAY-HANDOFF-20261104.md` is still unrun (no automated substitute).
- `WorkingInteractionState.to_vector()` maps `ActionVerb.PUSH` onto EAT's index (recorded runtime
  limitation, out of scope here).
- `docs/L1A-PLAN-20261102.md`'s receipts ring (L1b) is unimplemented.

## 3. Memory: the binding problem is structural, and retention is a write-path problem

Full numbers: [`docs/MEMORY-BINDING-M-B1-20261109.md`](MEMORY-BINDING-M-B1-20261109.md), evidence
`artifacts/memory-binding-20261109/mb1-g{1,2}.json`, `retention-g1.json`, `consolidation-g1.json`.

A garden run reaches a genuine harvest (`eng_00000000`: `mochi-1` ate `bush_terrace`, reward 1.8).
Measured on the same observation at five placements:

| gate | claim | measured |
| --- | --- | --- |
| G1 | a remembered experience changes the decision about the right perceived target | **FAIL** — EAT rises to 0.934, but the pointer's first choice is the **nest**, never the plant, at every placement (0/10) |
| G2 | removing the experience changes the prediction | pass — verb TV 0.86–0.94, target TV 0.10–0.17 |
| G3 | replacing only the stored outcome changes it in the expected direction | pass — EAT 0.934 → 0.0001 |
| G4 | a memory-blind control cannot reproduce it | pass — blind is identical to `minus_focus` |
| G5 | failures do not indiscriminately suppress successful eating | pass but **vacuous** — EAT stays 0.93, yet no other target's rejection engram was retrieved at any placement, so the condition was never exercised |
| G6 | the effect persists long enough to matter | **FAIL** — the trace is evicted at **sim 24.0 s**, before the 35 s regrowth |
| G7 | save/load preserves memory identity and behaviour | pass — ids preserved, vector delta 0.0, distributions bit-identical |
| G8 | independent creatures share no autobiography | pass — the second bank holds only its own writes |

Why G1 fails, established in code: `EngramContent` carries `target_id` as **metadata**, and
`to_vector()` projects 11 perceptual + 4 body + 6 verb + 3 outcome numbers — the identifier is not
among them, and the pointer head is conditioned on the same shared prefix as the verb head. There
is no channel through which *which object* reaches selection. The pointer does read the outcome
dimensions (flipping the outcome moves it at TV 0.997) and is nudged by cue similarity (target TV
0.17), which is why memory conditions the verb strongly and the target only weakly.

**Failure information is global, not target-specific** (§3b of the memory report): replacing the
harvest engram's stored outcome with `rejected_not_edible` — nothing else changes — drops raw EAT
from 0.934 to **0.0001 for every target**, leaves the failed plant's pointer probability at exactly
the memory-blind level (0.011 vs 0.009) and moves pointer mass to an unrelated plant (0.696). A
failure is a global brake plus an unrelated pointer perturbation, not information about the object
that failed. The correction criterion is written into the report: a failed object's own probability
must fall *below* both its success level and the blind level, and EAT at other targets must not be
suppressed.

Why G6 fails, established by replaying the real write stream: 55 traces in 120 s; capacity 50 with
weakest-strength eviction; the success is gone at sim 24.0 s. Deduplicating the write path by
`(target_id, verb, outcome bucket)` keeps it at bank size **6** with all three other targets'
rejection traces intact and 49 duplicate writes merged. Raising capacity to 200 also keeps it, but
only defers the problem at ~55 writes/120 s. Sleep consolidation at sim 86.4 s merged 45 traces
into three clusters, each cluster single-target, so consolidation did not relabel anything here —
but its merge predicate never compares `target_id`, which is recorded as a risk.

**Uncertainty.** One seed, one harvest, two garden modes; the effect is deterministic at these
observations but no rate here is a proportion of independent trials. The nest bias is
indistinguishable from "no binding" in this frame, so neither is claimed as a mechanism. The
flipped-outcome arm changes outcome dimensions, not the identifier channel, so G3 is evidence
about outcomes, not about target identity.

## 4. Language: the single preregistered run measured a constant-sentence collapse

Full numbers, raw transcripts and the reproduce commands:
[`docs/LANGUAGE-L1V2-RESULTS-20261109.md`](LANGUAGE-L1V2-RESULTS-20261109.md), evidence
`artifacts/language-l1-20261107/{training-report-l1v2.json, eval-l1v2-confirmatory.json}`.

One run, as declared: 224 v2 rows, 1200 steps, EOS supervised, 140,544 trainable parameters in the
three declared speech modules, frozen backbone unchanged, tokenization parity 0 mismatches
including rollover, dataset census pass, loss 4.915 → 0.038, ≈12 min on one CPU. One confirmatory
evaluation: 256 sessions per arm on scenes 9000–9015 / worlds 18000–18015, arms V2 / C1 / C2 / C3.

| gate | threshold | measured | verdict |
| --- | --- | --- | --- |
| exact object binding | ≥ 0.80 | 0.0625 | fail |
| Δ perception vs cue rotation | ≥ 0.30 (kill < 0.10) | 0.0625 | fail, kill |
| Δ history vs no-opener arm | ≥ 0.30 (kill < 0.10) | −0.4375 | fail, kill |
| V2 − C1 | ≥ 0.30 | 0.0625 | fail |
| termination | ≥ 0.95 | 1.0 | pass |
| body answer when hungry | ≥ 0.90 | 0.0625 | fail |
| self-repeat | ≤ 0.05 | 0.1375 | fail |
| latency | ≤ 400 ms | 240.2 ms median | pass |

The failure is specific: every answer is a constant sentence. `What do you see?` → `I see a green
star.` in 256/256 sessions; the 16/256 "correct" rows are exactly scene 9003, the one configuration
whose nearest cue is a green star. Rotating the perceived cues among entities leaves the answers
unchanged. Body state was hungry in every session, so the only variation (16 rows, also
scene-locked) is observation-conditioned, not body-conditioned. The attempt/outcome questions had
one executed verb and status across all 256 sessions, so those rates measure a constant against a
constant. The follow-up gate is negative because the no-opener arm emits a constant containing
"near"; the instrument cannot separate the arms and that is recorded, not explained away. The L1
pilot's greetings do not replicate when asked after five turns (0/256).

Consequence fixed by the protocol before the run: both kill conditions fired, so this direction
stops. No further sweep on this instrument until it can distinguish a model that uses perception
from one that repeats a constant sentence.

## 5. CPU cost measured

- Frozen controller decision: **16.5 ms per cognition step** (measured here: 200 steps after warm-up, CPU only, 4 threads, `TerrariumSession.step_cognition`).
- Speech: **240.2 ms median per answer** on this machine (V2 arm, 1536 answers), 218.8 ms in the
  no-opener arm; the whole confirmatory evaluation (256 sessions × 6 answers × 3 model arms) took
  1288 s.
- Training: 1200 steps in ≈12 min wall clock, single CPU, 140 k trainable parameters.

## 6. Answers to the mission's stage questions

- **Does the default playable game support a meaningful conversation?** No. `mvp-0.11` has no
  trained speech readout; `dialogue-20261011` answers greetings and some body phrasings but fails
  object and action grounding (L0 audit); the L1v2 adapter fails every substantive gate above.
  **No checkpoint in the repository enables grounded conversation today.**
- **Does the creature use its own experience to act more appropriately?** Partly, and not for the
  object that matters: an experience changes *what it does* (verb distribution, EAT) and does not
  change *which object it selects*. That is a measured architectural gap, not a tuning gap.

## 7. The next architectural decision (smallest, falsifiable)

Memory and dialogue currently have no shared object. The smallest milestone that makes them work
together is a **memory-conditioned target pointer with a stored target identity**, evaluated
against the eight gates above, and then read back through speech:

1. **Give the pointer a target channel** (memory → target selection): project each retrieved
   engram's `target_id` into a slot-aligned bias over the perceived entity slots, or supervise the
   pointer over remembered target slots. Pass condition: G1 at every placement, with G2–G8
   unchanged.
2. **Keep the trace alive** (write path): deduplicate on `(target_id, verb, outcome bucket)` and
   require `target_id` compatibility in `_merge_compatible`. Pass condition: the harvest trace is
   still retrieved at 120 s, and negative evidence for other targets survives.
3. **Read it back** (grounded speech about an actual experience): after (1) and (2), the question
   `What happened when you tried that before?` must change its answer when the remembered
   experience changes, with a memory-blind control unable to reproduce it. This is the smallest
   falsifiable speech experiment and it should reuse the L1v2 battery, lexicons and held-out rules
   unchanged.

Before any of that, two cheap checks (from §6 of the language report) decide whether a new speech
run is worth its cost: a matched cue-pair supervision set evaluated on a held-out cue combination,
and an entity-slot probe of the readout's input. Both are CPU-cheap and both can fail cleanly.

## 8. What this branch does not do

It does not retrain the controller, does not add a new memory architecture, does not change a
gameplay default, does not publish a checkpoint, and does not close or merge the four open PRs.
Those are separate decisions with their own gates; this branch is the baseline those gates run
against.

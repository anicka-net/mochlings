# Mochlings — Living Lab: holistic learning, explanation, counterfactuals and future steering

**Design and implementation handoff — 2026-11-02**  
**Status:** Proposal for Anna's review; **no implementation authorized by this document alone**. Execute only after the existing environment/garden work is completed or explicitly paused.  
**Target repository:** `anicka-net/mochlings` (private).  
**Product goal:** Make Mochlings a *playable, comprehensible artificial-life laboratory*: the player can observe, care, experiment, and learn how a small embodied model really works, without replacing authentic organism behaviour with narrated fiction.

## 0. Baseline and provenance (verified before writing this brief)

Relevant current repository state:
- `mvp-0.11` remains the frozen normal controller. `cozy-v2` remains normal family-demo care; `cozy-v3` is research-only opt-in, with constants frozen in `docs/CARE-PROFILE-FREEZE-20261030.md`.
- `docs/learning_plane.md` and `terrarium/scripts/learning_plane_panel.gd`: existing F3 read-only decision/memory/consolidation panel; protocol has `LearningPlaneView` with a bounded 32-decision history, latest engram and up to eight consolidation records. The documented `Why?`/counterfactual slice is **not implemented** merely because it is described.
- `mochi/terrarium/protocol.py`: per-creature envelopes in population protocol 1.5, inspection, telemetry, family/lineage, ecology and care views. Preserve 1.4 single-creature compatibility and version explicitly if additive data requires it.
- `mochi/terrarium/population.py` and `genetics.py`: independent creature controllers and memories in one shared deterministic world, explicit player-initiated pairing, inherited coat/metabolism/recovery loci, no mutation, family active cap 3. Pairing/birth is an authored world mechanic, **not** learned reproductive intention.
- `mochi/terrarium/collection.py`: reversible offscreen archive, with **no offscreen life or cognition**. The first founder cannot currently be archived.
- `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md`: binding prohibition against inherited/fabricated autobiographical engrams; only a creature's own executed actions create its episodic memories. Hand-feeding is caretaker action, not neural `EAT` and not a learning event.
- `docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md`: passive `mochi-spatial-history-v1` sidecar and renderer contract; records physical events, **not culture, territories, social meaning, traditions or intent**. Existing visual research viewer is separate from gameplay.
- PR #37 **merged**: corrected memory-blind control; some per-memory binding is observed, but reward/valence and generalisation remain problematic. Earlier claims that binding did not exist were explicitly withdrawn.
- PR #38 **open, docs-only proposal**, not an authorized implementation: depleting patches D1 recommended, stones D2 and traces D3 considered. This handoff must not silently implement or prejudge that world design.
- PR #34 **open, research-only**: negative reward interventions gave global suppression of eating, not learned target-specific avoidance.
- No claim of reliable semantic dialogue, autonomous foraging, social understanding, teaching, or consciousness is warranted by the current evidence.

Authoritative invariants: `AGENTS.md`, research claim ledger/methodology and the existing scenario-specific freeze/provenance decisions supersede any suggestion below.

## 1. Holistic experience and single design system

The goal is **not** a set of unrelated educational pop-ups. Implement one small cross-game learning system with the same vocabulary and evidence discipline wherever the player encounters Mochlings:

1. **Ambient (default):** beautiful, readable, minimally intrusive play; no constant tutorial text, no science noise, no claims about thoughts. Small optional event dots/captions in context, with automatic rate limits and dismissal.
2. **Explain (opt-in / contextual):** tap an event, a creature, an object, a body meter, an engram, a birth or an experiment result to see a short plain-language *What happened?* card, with a one-line *Why do we know?* expansion.
3. **Lab (F1/F2/F3 / dedicated screens):** exact data, denominators, raw/post-mask action probabilities, model identifiers, provenance, evidence gaps, ability to pause, step and investigate. This is an expert instrument, not an omniscient narrator.
4. **Experiment (explicit, future):** snapshot-based comparisons, genuine intervention provenance, steering controls when eligible. An experiment is never silently applied during ordinary play.

These are **presentation modes**, not different brains, simulation modes or reward regimes. They must share one schema, semantics, explanation vocabulary and navigation. Player controls include global verbosity (Off / Occasional / Detailed), temporary hide, replay/step, show evidence, and a way back from every card to the related creature/event.

**Design desideratum:** A new player can learn by play without opening a science panel, while an expert can drill down to the actual decision receipt. The same statement must not become more certain when moving from an expert panel to a casual caption.

## 2. Central explanation contract: evidence before prose

Build an **immutable, versioned, read-only explanation/event DTO** produced by a thin interpretation layer over existing telemetry and events. Do not have the client rediscover causal truth from loosely related UI fields. Do not use a free-form LLM to invent descriptions of internal thoughts.

Proposed fields (illustrative; adapt names to current protocol rather than blindly adding them):

```
ExplanationEvent {
  schema_version, event_id, timeline_epoch, tick, sim_time,
  actor_id?, related_entity_ids[], domain, event_kind, severity,
  source_refs: [{source, actor_id?, decision_tick?, engram_id?, event_id?}],
  proposed_action?, executed_action?, action_status?, execution_source?,
  observed_changes: [{field, before?, after?, units?}],
  evidence_class, certainty_limit?, explanation_key, parameters,
  provenance: {checkpoint_id?, care_profile?, environment_profile?,
               intervention_id?, run_or_snapshot_id?}
}
```

**Important:** Current `learning_plane.decision_history` alone is not enough to reconstruct every proposed-versus-executed/body-change chain. For each caption, join authoritative existing sources at the same actor/timeline/tick or add *additive* read-side receipt fields with tests. Never fill a missing causal link by guessing. The UI can say *“The available record doesn't establish why.”*

### Evidence vocabulary (persistent, visible in expanded view)

- **Observed:** Directly recorded world or controller fact (e.g. `EAT` rejected, energy increased, engram written).
- **Computed:** A faithful mathematical consequence of recorded facts (e.g. distance moved, inherited allele origin).
- **Counterfactual (model-input only):** A read-only replay changing one specified input; demonstrates influence on *the model output under this replay*, not future behaviour or organism understanding.
- **Experimentally supported:** A result with a named protocol, comparison and limitations; link to evidence/claim registry, specify which model/profile/version.
- **Hypothesis / unknown:** An inference not established by data; never presented as an observed cause.

Use explicit *agent* in captions: **brain proposed**, **world/validator executed**, **body prevented**, **caretaker supplied**, **simulator scheduled**, **experimenter changed**. Avoid “wanted,” “knew,” “decided to help,” “felt lonely,” “learned to forage,” “taught the baby,” unless a separately measured and properly qualified functional definition has been met. Do not claim consciousness or the absence of consciousness.

Do not pass explanation labels, interpretation metadata, inferred goals, privileged simulator fields or UI-generated text into controller inputs, memory, reward or policy. Experimental training labels belong to their own isolated harnesses. Preserve blinded player evaluations: normal gameplay does not secretly expose hidden affordance truth via learning hints unless deliberately selecting a labelled inspection/teacher mode.

### Examples that must be rendered correctly

1. **Exhaustion:** “Maeni's model proposed APPROACH. The body was exhausted, so the world executed WAIT. No neural meal or learning occurred.” (Only if telemetry actually reports this source and status.)
2. **Contact mask:** “APPROACH was disallowed at contact. EAT became high *after the action mask*, despite low raw preference.” Do **not** label this a strong desire to eat.
3. **Caretaker feeding:** “You fed Maeni. Energy rose; the creature did not execute EAT and no autobiographical eating memory was created.”
4. **Real self-meal:** “Maeni executed EAT, gained 0.4 energy, and wrote engram X.” Do **not** conclude it has learned reliable foraging.
5. **Birth:** “The world delivered a scheduled birth. Offspring inherited named alleles and starts with an empty episodic memory.” Do **not** imply neural mating or parental teaching.
6. **Boring evidence:** “Neither action is strongly preferred; this trace does not support an interpretable motive.”
7. **Patch depletion (only if later implemented):** “Patch at this position was depleted when actor A ate; actor B's attempt later failed.” World consequence, **not** evidence that B understood A's action.

## 3. Feature L1 — contextual education across all gameplay

Design a **universal contextual inspector** that is available by clicking/tapping different objects but uses shared card styles, evidence markers and navigation.

**Where it appears:**
- **Creature:** current bodily condition; raw choice vs permitted/executed action; nearest meaningful past event; real engram; species/ancestry/inheritance; why it is still/resting/exhausted. Offer “Show decision” and “Show memory.”
- **Food and world objects:** what the player can observe, where it was, real interactions at this location and time. Only expose resource/edibility ground truth in explicitly marked world-inspection mode, not as a falsely inferred perceptual category.
- **Care action:** before action, small preview of consequences known *by authored rules*, then factual receipt afterwards; distinguish patient caretaker intervention vs autonomous performance.
- **Birth and family:** genetics and lineage card; birth ceremony authored mechanics; inherited vs acquired, no inherited engrams.
- **Sleep/rest/exhaustion:** separate sleep consolidation from fatigue rest from energy exhaustion; show how each differs and whether it actually occurred.
- **World history and garden:** physical event traces with scoped labels and provenance; no unmeasured “social habit,” “territory,” or “farming.”
- **Failure/rejection:** action status and physical explanation if grounded (too far, not edible, not movable, masked, body gate); no invented punishment meaning.
- **Memory and decisions:** why a stored memory is present, what its cue and outcome record actually mean, and what retrieval *does not* prove.
- **Later social signalling / steering:** use the same schema and drill-down, not a second explanatory subsystem.

**Interaction grammar:** a short optional highlight (1 line), tap to pin card (2–4 lines), tap “Evidence” to inspect exact receipt(s), optionally “Compare” to open a lab; cross-link all references. Captions should avoid covering the creature or controls; never steal focus during time-critical play; pause/step compatible. Settings and dismissals persist as **player preferences**, not creature life history or training data. A caption source may outlive its bounded live ring in a stored sidecar, but if missing, say “history no longer retained.”

**Teaching progression:** optional thematic chapters unlocked by *real observed events*: perception and action; body and constraints; interaction and outcome; memory and limits; reproduction vs heredity; ecology; later steering. An unlock is a teaching milestone, **not** an assertion that a creature mastered the ability. No arbitrary quizzes blocking play. An illustrated glossary (“memory ≠ understanding,” “mask ≠ preference,” “reward ≠ happiness,” “offspring ≠ cloned mind,” “observer ≠ actor”) is reachable contextually.

## 4. Feature L2 — timeline and living biography

One **per-actor chronological event timeline** indexed by actor, timeline epoch and simulation tick. Show the significant things that actually happened, filtering repetitive WAITs by default but preserving them in scientist mode. Offer factual milestone badges: first actual meal, first autonomous meal vs first hand-feed, first engram, first retrieved memory, first sleep consolidation, first successful push, first encounter with a peer, first birth/offspring; events appear **only after corresponding evidence**.

Build a **family album / lineage browser** above existing `LifeRecord` and archive. Display parent IDs, actual allele provenance, expressed appearance and physiology factors, birth age/stage, observed life milestones and recent memory summaries, each with evidence links. Explicitly: neural weights are not inherited; mutations currently OFF; pairing is player-triggered and scheduled; archived creatures do not experience time or change offscreen; active cap currently 3. Founders and children have distinct streams. Avoid imaginary kinship/affection labels.

Storage policy: keep live telemetry bounded, and offer an **opt-in, bounded, explicitly versioned life journal/sidecar** for longer play. Raw scientific traces should remain separate and available for real research. Save/load must distinguish creature persistent state, timeline epoch and UI journal. Never silently re-label historical records after a code version change. Provide export of evidence, timestamps and config without private account data.

## 5. Feature L3 — causal microscope / the Why? panel

Implement the currently proposed `docs/learning_plane.md` slice 3 as a rigorous read-only probe:

- Pause or use a pinned **immutable recorded snapshot** of actor model inputs (observation slots, body values, relevant bounded context/memory, masks, checkpoint identity, RNG selector state when necessary). Run a baseline fidelity check against the original prediction. Report if fidelity cannot be established.
- Select one **predeclared variable**: remove one retrieved memory, remove all memories, vary one *input* drive in isolation, or change one observable cue/position only when the counterfactual input is internally valid. Recompute the same frozen controller; show raw and post-mask verb probabilities, target distribution, and actual proposed-action change. Account for action masks, sampling/RNG and target identity. Never silently change world state or future actions.
- Show **observed**, **counterfactual**, and **difference** side by side with checkpoint, intervention, actor, tick and provenance. Mark this `MODEL-INPUT REPLAY — NOT AN ACTUAL EVENT` unmistakably. Never insert the result into live memory.
- Distinguish *input attribution* (“removing engram X changed EAT logit by Y”) from *causal learning* (“that engram made the organism learn edible objects”) and from *future simulated outcome* (not observed). Do not imply one from another.
- Only after this passes, consider **sandbox fork** experiments with controlled copied world state/RNG. Forks must be labeled noncanonical, must not affect live save, and must be explicitly authorized as a separate research feature.

Probes should be deliberate user requests, not an inference run every frame. They must run acceptably on CPU and preserve normal play cadence. Prove state/RNG isolation, baseline replay equivalence, and no save changes.

## 6. Feature L4 — learning experiments and scientific honesty

Provide a small **experiment builder / observation worksheet** that lives beside play, not inside the creature's agency:
- Suggest observational questions, not conclusions: “Does it ever choose EAT without contact-mask help?”, “Does a memory affect the next model output?”, “Does this actor revisit a food place?”, “Does another creature change its choices?”, “What changes with depletion?”
- One-click bookmark **now**, plus optional save of seed, actor, profile, checkpoint, event refs and selected controls. Export a reproducible experiment recipe, not a fabricated result.
- Show measured outcome, denominators, explicit controls, untested cases and failures. Link to versioned research claim ledger and concrete project reports. A metric from a trained research adapter must not be presented as a capability of the unmodified game controller.
- Separate **world-created opportunity**, **controller-proposed attempt**, **validator accepted action**, **physiological change**, **memory write**, **future performance**. This prevents an authored berry from being sold as independent autonomous foraging.
- Add a “What would falsify this?” note to each curated educational experiment, including null/negative controls; avoid habituating users to interpretation by positive examples only.

**Important guard:** A learning experiment is not an achievement system. Achievement labels are for the *player's observations*, not proof of a Mochling's cognition.

## 7. Feature L5 — social observation and eventual signalling

**Phase A: observation only (no social mechanism changes).** Exploit existing peer perceptual representation and genuine trajectories. Compare actor behaviour in matched conditions with a real peer, peer absent, and appearance/geometry-matched inanimate control where feasible. Account for different slot ordering and food opportunity. Measure approaches, looks, rejected actions and spatial co-presence without calling them friendship, cooperation or imitation. Show both raw and policy-masked preferences.

**Phase B: physical signals (separate explicit approval later).** Once there is a meaningful behaviour baseline, design small observable actions or signal affordances, such as a body orientation, repeated local gesture or short bounded utterance, with measurable perception and world consequences. Do not implement a scripted `HELP`, `LOVE`, `TEACH`, or social-goal variable and then claim it emerged. Don't pretend current weak dialogue is language understanding.

**Phase C: test genuine responsiveness.** A/B controlled partner-visible vs partner-hidden signals; paired sender/receiver traces; lag analysis; test whether receiver choices change relative to strong geometry, persistence and stochastic controls. If no effect, label it no effect. Only thereafter consider intergenerational transmission via *world-created opportunities*, never copied engrams.

This scope is independent of PR #38 at the observation level; richer world affordances may improve power after separately approved.

## 8. Feature L6 — future steering lab (prepare design now; don't train/enable yet)

Use the **same evidence UI and intervention taxonomy** once there is an interesting, reproducible baseline worth steering. Steering is not a synonym for player command, training, genetic inheritance, changed physical rules or post-hoc narrative. The UI should make these distinguishable:

- **Caretaker action:** moves/feeds/points within the ordinary environment; different world input, no direct neural modification.
- **Environment intervention:** alters resource placement or world mechanics in a versioned authorized scenario; controller remains frozen.
- **Input steering:** modifies specified observable input/working-memory pathway under explicit conditions.
- **Activation steering:** scoped, documented modification to a named activation/head/layer, with coefficient, timing, signed direction and frozen checkpoint identity.
- **Parameter adaptation/training:** a separate versioned learned model; not a transient steering event. Do not silently merge it with steering.

A steering experiment should have a **before / during / after** timeline, fixed baseline, specified intervention scope, strength, duration, actor ID, target mechanism and run hash. Permit `off` and short bounded windows. Always compare to **sham, null, random-direction, matched magnitude and no-steering controls** where applicable; separate immediate logit changes from durable learned behaviour. Log both proposed and executed actions; never credit body-gated outcomes to steering. Per-creature attribution and no cross-actor contamination are mandatory.

Prospective UIs (no immediate build): (i) a clearly gated laboratory rack with controls and intervention receipts; (ii) side-by-side frozen input/proposal comparisons; (iii) a visual activation and behavioural delta timeline; (iv) optional lesson “steering vs training vs experience.” Require scientific sign-off before exposed controls can mutate model state. Never “enhance intelligence” by covert heuristic override, hidden labels or invented memory.

**Gate before L6 implementation:** (a) an interesting behavioural task with nontrivial baseline success and repeatable failure; (b) verified instrumentation and baseline replay; (c) explicit experiment hypothesis, controls and stop rules; (d) CPU budget; (e) Anna approval of intervention type and what can persist.

## 9. Common UI/UX and visual assignment

Use the existing painted, cozy Godot visual language. Education should feel like **a scientific field notebook inside a living garden**, not a debug dashboard pasted over a pet game.

Proposed consistent elements: unobtrusive dotted event marks; contextual mini-cards; a pinned notebook; event timeline; family tree/album; mechanic glossary; scientific inspector; future microscope and steering rack. Visual metaphors are presentation only: no representation may imply unmeasured emotion or social role. The player should clearly see when something is an authored mechanic, a measured neural output, or their own action.

**Delegate visual exploration and Godot layout/animation/assets to Gemini**, within one shared design token set. Jantar owns architecture, source-of-truth event logic, test orchestration, integrations and review. Gemini receives a restricted contract with real fixture examples and no permission to invent backend capabilities. Independent review should check copied text against receipt data and test negative/boring states, not just attractive screenshots.

Practical accessibility: legible at typical laptop resolution, scalable font, colour-independent evidence markers, reduced motion, captions not hiding controls, keyboard navigation and pause support. Separate settings per surface but one global learning-mode switch. Localise strings through keys from the start (English base, Czech later) without hardcoding logic into prose.

## 10. Implementation plan — vertical slices, ordered dependencies

**Do not begin until the current garden PR is completed or Anna explicitly approves parallel execution.** Keep this as an independent backlog/design brief; do not merge a huge omnibus feature branch.

| PR | Work | Depends on | Exit evidence |
| --- | --- | --- | --- |
| **L0** | Event/explanation schema, evidence classes, source references, presenter-only assembly, fixtures, negative-case text style guide | Existing telemetry | Stable deterministic output; actor/epoch/tick join proven; no read→write path; no speculative claims |
| **L1a** | One beautiful in-game contextual caption+card implementation on **exhaustion, hand-feeding and self-eating** | L0 | Manual Godot play and CPU tests verify each caption matches backend source and never fabricates neural action |
| **L1b** | Extend cards to objects, encounter/rejection, sleep, birth, family, world history and novice glossary | L1a | End-to-end demo with mixed mundane, failed and successful events; normal play remains comfortable |
| **L2** | Timeline + album + archived creature records and honest provenance, opt-in bounded journal | L0/L1 | Two generations; archive/restore; correct frozen age; no fabricated history; save/load/reset correctness |
| **L3** | Paused Why? inspector: faithful baseline and memory ablation first; input-drive perturbation later | L0 + exact snapshot fields | Recompute matches original output; no RNG, state, save or action drift; false causal claim tests |
| **L4** | Experiment worksheet, teachable scientific observations and claim links | L2/L3 | Negative controls surfaced, exports reproducible and do not assert unwarranted skill |
| **L5a** | Peer/social observation with null matched controls, no new behaviour | L0/L4 | Honest measured observational report, no inferred bonding |
| **L5b** | Social signal affordance design **only**, separate experiment approval and later implementation | Observed L5a results | Protocol and falsification gates, no scripted social behaviour disguised as emergent |
| **L6-design** | Steering lab UX/experiment protocol and intervention receipt schema **only** | L0 + later task baseline | Reviewed design, no steerable runtime yet |
| **L6-runtime** | Scoped steering experiments and controlled UI | Separate explicit Anna approval and readiness gates | Baseline/sham/null trials, per-actor isolation, versioned provenance, no covert default change |

**Priority call:** Build **L0 → L1a → L1b** first. The player gets value immediately. Next prefer **L2**, then **L3**, and use L4/L5/L6 as scientific extensions. L0 must be intentionally small: don't attempt a generic event-sourcing rewrite or full ECS migration. Reuse existing protocol and trace sources.

## 11. Tests and safety/epistemic acceptance

Minimum cross-cutting checks:

1. **Trajectory invariance:** ordinary game with educational UI/recording on vs off has identical per-actor proposed/executed actions, outcomes, memory writes and RNG states for same seed/config. Debug presentation must not modify or slow controller past budget unexpectedly.
2. **Reference integrity:** every substantive caption resolves to authoritative event IDs and one timeline epoch; no cross-actor engram joins (bank engram IDs are not globally unique), no stale post-reset or post-load events.
3. **Honest negatives:** weak raw preference, post-mask dominance, rejected `EAT` on a peer, exhausted WAIT, non-learning hand-feed, no engram, absent history and zero-effect intervention must render explicitly and correctly.
4. **No semantic leakage:** no simulator answer keys, explanation text, inferred motives or learning milestones enter the neural input/memory/reward pipeline. The science/user interface may disclose separately labelled world truths only where player explicitly requests inspection and blinded study modes remain unaffected.
5. **Contract compatibility:** population v1.5 and single-creature v1.4; additive, versioned schema and backward compatibility; accurate timestamps, epoch and actor IDs; saved archives vs alive cognition sharply distinguished.
6. **Causal probe integrity:** immutable inputs, baseline fidelity, one-variable diffs, separate sampling vs model distribution, no persistent probe writes; show reproducibility receipts or visible “unsupported” state.
7. **Scientific attribution:** an observation cannot be upgraded into causal learning or social intelligence by wording. Link each stronger claim to a tested, versioned protocol with controls and a limit statement.
8. **CPU budget:** measure headless plus real Godot FPS/decision cadence, per-card render time and memory growth; use bounded rings and on-demand heavy probes. No GPU requirement and no automatic external provider calls.
9. **Visual validation:** Gemini screenshots/interactive smoke tests for ordinary, unusual and boring cases; compare with actual backend fixture text; keyboard, colour-independent markers, reduced motion, overlap testing.
10. **Branch discipline:** existing PR #38 remains a proposal until authorized; retain `cozy-v3` freeze and `mvp-0.11` identity; no silent merges, default rebalance or training; keep independent reviews and limitations.

**Stop conditions:** If a caption cannot cite its exact underlying receipt, omit or downgrade it. If baseline replay fails fidelity, disable Why? controls for that case. If a proposed social/steering effect does not outperform appropriate controls, report a negative result, not a fabricated skill. If a feature harms real playability or CPU, reduce its automatic display before changing the creature to make the tutorial look better.

## 12. Decision points reserved for Anna

These should be surfaced at the relevant PR, not used to block a read-only design now:

- Do casual players see *occasional* one-line explanations by default, or should all explanatory captions be opt-in? Suggested: infrequent dismissible context marks, full explanations opt-in.
- Is the tutorial a discovery notebook with progress, or only contextual cards? Suggested: notebook entries driven by real events, no scripted curriculum gating normal play.
- How much world truth can a **player** inspect in non-research mode without spoiling the lived experiment? Suggested: mark inspectable ground truth explicitly, preserve blind controls.
- Should biography persist only with the save, or also in a long-lived opted-in journal? Suggested: separate sidecar, bounded and exportable; do not overload organism state.
- Is steering allowed eventually to persist beyond a run? Suggested default **no**; separate later design approval.

## 13. Suggested handoff prompt to Jantar (when current work is done)

> Read `AGENTS.md` and this proposal completely, plus current `docs/learning_plane.md`, `docs/NEWBORN-MEMORY-PROVENANCE-20261027.md`, `docs/RENDERER-SPEC-SPATIAL-HISTORY-20261028.md`, `docs/CARE-PROFILE-FREEZE-20261030.md`, and the final merged garden PR. Reconcile this dated brief against live `main` first; the repo is authoritative.
>
> Start with a **small design PR** that defines the shared explanation/evidence vocabulary and maps every proposed player surface to actual telemetry and code paths. No runtime rewrites, no new learning claims, no controller changes, no model training. Explicitly identify missing receipts and specify only additive read-side fields. Include three end-to-end fixture examples (exhaustion, caretaker feeding, self-eating) and one honest negative (mask-selected eat or rejected peer eat). Delegate an independent Godot presentation concept to Gemini with constrained data contracts. Report scope, tested invariants, risks and the smallest L0/L1a implementation PR plan for Anna's review. Do not implement L3–L6 or the garden just because they are in the roadmap. Preserve all current branch/freeze/provenance boundaries.

---

### Product litmus test

If a player asks **“What happened, why, how do you know, and what would have happened if one input were different?”**, Mochlings should eventually answer these four different questions honestly, at the level of evidence each deserves — while the creatures keep living their own actual lives.

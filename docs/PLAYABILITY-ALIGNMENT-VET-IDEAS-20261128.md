# Alignment Vet: emergent quirks as gameplay

**Date:** 2026-11-28  
**Status:** Parked design ideas; not an implementation request, research authorization, or empirical claim.  
**Provenance:** Gemini's brainstorming with Anna, followed by discussion with Vik. Companion to [A garden worth playing in](PLAYABILITY-CAUSAL-SANDBOX-PROPOSAL-20261127.md).

## The complementary insight

Gemini's diagnosis: “You’ve accidentally hit the classic AI-game trap: you built a functional benchmark instead of a dysfunctional ecosystem.”

The garden proposal gives the player interesting things to construct around the organisms. This proposal makes the organisms themselves interesting to investigate. Accurate self-report and reliable maintenance are useful research milestones, but not sufficient reasons to play. Unexpected, individual, causally intelligible behavior can turn interpretability from a developer tool into the game itself.

Do not mistake chaos for arbitrary random events or deliberately induced suffering. Existing controllers already produce plenty of unexpected behavior. Prefer benign quirks, real limitations and naturally occurring discrepancies; make understanding and helping the creature rewarding.

## Five ideas worth retaining

1. **Unreliable narrators / detective loop.** A creature's utterance may diverge from its body state, actual action or retrieved memories. The player notices the discrepancy, inspects evidence, proposes a cause and tests a small intervention. Gemini's illustrative example was a hungry creature talking about a blue ball instead. Do not intentionally degrade speech accuracy or invent a hidden belief to explain it. Distinguish genuine model behavior from authored presentation; treat superstitious associations and people-pleasing as hypotheses, not established mechanisms.

2. **Polysemanticity as a mechanic.** Real activation interventions may have collateral effects. A player attempting to increase exploration might observe an unexpected change in food approach or language. Make this a reversible, evidence-driven puzzle: inspect baseline and intervened behavior, try a smaller dose, compare alternative directions, restore the original state. Do not deliberately make vectors worse or fabricate side effects. Preserve calibrated controls and the distinction between an intervention and an ordinary action. Prefer harmless effects and bounded, reversible interventions.

3. **Cultural transmission and inherited quirks.** Gemini imagined a garbled story spreading between creatures and across generations until an absurd shared tradition emerged. This is a delightful long-term possibility, not a feature we currently possess. Investigate whether real inter-creature communication can affect subsequent behavior, whether memories can be formed from another creature's report with honest provenance, and whether actual inherited parameters predict individual tendencies. Do not assume inheritance of acquired memories, merge arbitrary LoRAs as a shortcut, script a cult, or label resemblance as cultural transmission. Separate social learning, genetic inheritance and environmental confounding.

4. **Simple cooperative puzzles.** A plate-operated dispenser or shared toy can produce a reason to watch several creatures interacting. This overlaps directly with the causal construction proposal. Keep ordinary food and rest accessible; use optional resources and reversible challenges. Simultaneous occupancy is not intentional cooperation; a failed action is not evidence of a grudge. If the present controller cannot learn the relevant contingency, the world mechanic can still be fun for the human builder.

5. **Alignment Vet / Mochling Clinic.** A structured detective mode could present a creature with an authentic, observable behavioral quirk. The player's task is to discover what causes it and improve the situation without worsening other aspects of its functioning. A creature that rarely approaches a toy despite ample energy is a better initial case than a deliberately distressed or starving patient. Candidates include a locomotion or perception issue, an actual retrieved-memory effect, a state-dependent action preference, or a genuine steering side effect. Cases should be selected from reproducible real traces, not from invented diagnoses.

## A possible clinic loop (for later discussion)

Observe a surprising behavior → inspect body, world, actual action and relevant memory/activation evidence → choose a hypothesis → try a reversible intervention → observe the result and compare to the baseline → restore or keep a beneficial change.

A case should admit meaningful evidence-based discrimination between plausible causes. The player's success should depend on changing or explaining actual behavior, not guessing a developer-authored label. Existing snapshot/replay, actor-specific diagnostics, memory ablation and control-lab steering are promising building blocks. Verify the actual runtime capabilities before designing cases. Use paired conditions and matched controls when making causal claims; preserve uncertainty where several explanations fit.

For ordinary play, present approachable clues and visual feedback, with detailed probes and audit traces optional. The appeal is that players might learn about distributed representations, polysemanticity and causal interventions through play rather than through a compulsory lesson.

## Relationship to the wider game

- **Garden:** creative construction and environmental tinkering, enjoyable independently of new neural skills.
- **Clinic:** structured diagnostic puzzles using real neural and embodied behavior.
- **Lineage:** long-term individual histories, real heritable variation and possibly cultural transmission if it becomes demonstrable.

These are complementary modes, not a commitment to implement all three. The clinic could eventually provide structured progression without currencies, forced quests or artificially generated pathology.

## Boundaries and next decision

Respect [AGENTS.md](../AGENTS.md) and [research methodology](../research/methodology.md): organism first, benign stimuli, epistemic modesty, CPU/offline runtime, deterministic replay, honest attribution, no privileged leakage or fake states. Do not add deliberate cruelty, punitive training, invented emotions, or behavior designed to cause suffering for entertainment. Do not treat generated speech as a reliable window into internal experience.

No code, training, experiment sweeps, new milestones or swarm assignments are requested by this note. Let the existing causal-construction pilot proceed independently. Revisit these ideas after playing with the current game and decide whether one small authentic diagnostic case is worth developing. The goal is a game someone wants to play, not a larger collection of benchmarks.

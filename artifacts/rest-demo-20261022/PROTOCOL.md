# Rest and care pacing — engineering acceptance protocol

Frozen before integration/results, from base be00573, 22 October 2026.
This is a bounded game implementation check, not resumed research or training.

The existing positive control passes: a fixture controller supplying25 night
WAITs in the nest consolidates once, actor-specifically. The first180 simulated
seconds of a genuine saved-family replay with scripted food assistance show241
night ticks per actor, zero night/nest ticks, and no sleep episode. This tests
eligibility versus bookkeeping, not why the neural controller avoids the nest.

Changes under review: explicitly versioned cozy-v1 world care profile, lower
energy expenses, deterministic fatigue rest after the neural proposal, and
source-aware presentation. Legacy worlds/saves retain original dynamics. The
brain, sensory slots, selector, weights and inherited parameter values stay fixed.

Acceptance checks:

1. Load the previous genuine newborn save into a newly constructed cozy demo.
   Missing profile means legacy. Its12 decisions, target slots, probabilities,
   outcomes and bodies must match the committed care-demo replay exactly.
2. Default physiology must remain identical; cozy expense scaling must leave
   nutritional benefit unscaled. Genome factors retain their actual ratios.
3. Rest starts at fatigue>=.90, lasts at least25 ticks and until fatigue<=.25,
   stops motors, records the actual brain proposal and physical WAIT/source,
   and credits no engram/reward to the overridden action. Another actor remains
   independent. Daytime rest is not sleep. Night rest uses existing25-tick sleep
   consolidation with no direct/fabricated consolidation call.
4. Save/reload during rest and near a sleep/consolidation boundary must resume
   canonically, including primary and nonprimary state. Reject corrupt profile,
   flags and counters before mutation. Old loads/reset clear stale rest state.
5. Run1500 common steps/600 simulated seconds, seed42, three actual CPU controllers,
   using a scripted caretaker that moves existing food and hand-feeds below.45
   energy. Preserve every assisted-versus-neural count. Target: no depletion,
   <=60 assisted feeds versus the previous218, actual rest and sleep/consolidation
   for each actor, bounded memories/events/resources, and midpoint reload equality.
   A failed target stays failed; do not retune it into success. This is not a
   human ten-minute playtest or evidence of learned autonomous self-maintenance.
6. Use the actual Godot client/TCP state for a rest/sleep capture and inspect
   selection, proposal/execution source, probabilities and layout. Synthetic
   frontend fixtures are useful for UI checks but cannot supply the final image.
7. Run focused tests and the complete CPU/Godot suite, review the concrete diff,
   verify private remote identity, then ordinary push and exact-commit CI.

Do not change model architecture, train, run new research sweeps, add heavy
services/dependencies, publish publicly or buy a provider fallback. Existing
Vibe allowance and Gemini delegation are authorized; archive whitelisted usage
only. Record negative attempts and any unaccepted playability gates.

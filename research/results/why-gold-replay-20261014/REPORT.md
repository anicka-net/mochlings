# Faithful why-history replay — 2026-10-14

Replacing prior replies with correct gold answers rescues three of fourteen explanation failures. Most failures remain under the corrected history.

Prospective4c6db16. All32 why turns from the consumed70000 word-stage fixture, irrespective of correctness. Current/previous questions, observation, memories and physical state fixed. The intervention replaces all prior replies with source gold targets, rebuilding the real segmented/capped context. A third no-history comparator has the distinct clarification target `Why what?`. Oracle priors are diagnosis only and never runtime or training data.

Actual history18/32 explanations correct; gold history21/32, three rescues and zero harms. Cold32/32 clarifications correct; these are different answers/tasks and cannot be credited as explanation competence. All32 baseline generated strings reproduce exactly. Twenty-four actual/gold input token streams are identical and their outputs agree. Full token IDs remain in the local raw artifact, hash-bound in [summary](summary.json).

All-prior-correct group24 cases:18/24 correct in both actual/gold arms. The eight cases with at least one prior error score0/8 actual and3/8 gold. Immediate-prior-correct group29 cases:18/29 actual,20/29 gold; the remaining three score0/3 and1/3. Thus error propagation contributes, but does not explain the six failures with entirely correct prior histories, nor the eleven failures remaining with gold priors. The groups are observational strata, not randomized cause estimates.

Correcting replies also changes text length and potentially retained context. No layer localization, general exposure-bias claim, fresh acceptance or capacity conclusion follows. [Cases](cases.json) preserves every output and stratum; raw token-level provenance is local. CPU two threads, no optimizer, no reserved calls, no promotion or runtime/service change.

# Existing body-question coverage

Completed at the predeclared feasibility gate; frozen 71eec7b. Read-only audit
of existing hungry, sleepy, state and need training questions, separating
canonical training phrases. Count all four hunger/fatigue quadrants and exact
near-boundary cells H=.34/.36 × F=.84/.86 with tolerance 1e-6.

Of 91 noncanonical questions, 36 lack at least one near-boundary cell (39.56%).
The predeclared threshold for considering a factorial curriculum is 50%, so
the gate fails and no curriculum is generated or trained. Missing questions:
hungry 7/21, sleepy 8/21, state 12/26, need 9/23.

This records coverage, not whether missing cells cause errors. No model,
optimizer, held-out fixture or reserved example was loaded or scored. Original
training rows and physical states remain unchanged. Full per-question counts
are preserved in results.json; the source/protocol remain in the repository.

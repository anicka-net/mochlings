# Experimental Mochling dialogue bridge — 2026-10-11

This opt-in CPU bridge learns greetings and short grounded replies from actual
caretaker text, numerical physiology, visible cues and its own experienced
outcomes. It contains bridge weights only, not the frozen ~27M ancestor.

Ancestor: `qyxu1994/instanton-childes-heavy`, revision
`46b523640cdf264b18f0683d71ca9fd8dd40a064`, hash `a46ef8a6c119f733`.
Matching source: https://github.com/anicka-net/mochlings (release tag
`dialogue-20261011`; code through `edf46e2` plus release documentation).

## Measured scope and limitations

- Development: 118/120 correct turns, 22/24 complete five-turn conversations.
- Fresh questions: 240/240; greeting after five earlier turns: 24/24.
- First reserved test: 194/240 turns, 18/48 complete conversations;
  greetings48/48, Why13/32. Unfamiliar wording remains unreliable.
- Care regression: toy pushing12/18 versus installed baseline17/18.
  One of four600-tick care worlds failed (food pending, energy0, hunger1).
- CPU344tests passed,4expected failures; Godot pointer/protocol checks passed.
  These are bounded authored fixtures, not a human playability verdict or a
  demonstration of general conversation, consciousness or language-scale benefit.

The speech decoder reuses the existing frozen neural care classifier's predicted
body categories plus raw drives. It uses no simulator affordance answer keys,
question-intent parser, forced reply strings or system-prompt pet roleplay.
Ancestor, motor and care-classifier parameters remain unchanged. Genuine replies
enter shared motor context, so motor behavior can regress despite weight equality.
The checkpoint failed promotion gates and does not replace the default MVP-0.11
bridge. The consumed reserved set must not become training/selection data.

SHA-256: `45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84`.
Full measurements: `research/results/terrarium-dialogue-20261010/REPORT.md` in
source. See the source project's licence and upstream-data provenance notes;
this bridge does not relicense or bundle the ancestor or its training corpus.

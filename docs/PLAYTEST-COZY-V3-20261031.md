# `cozy-v3` structured playtest checklist (2026-10-31)

**Why this exists.** A first human playtest already happened: Anna launched the terrarium, shared a
screenshot around tick 560, and reported that the Mochlings mostly stood still while the Science panel showed
`APPROACH` proposed but `WAIT` executed due to physiological exhaustion. That observation motivated the
activity audit, PR #30 and `cozy-v3`. What has **not** happened is a structured follow-up on the frozen
opt-in `cozy-v3` profile — and no offline telemetry can stand in for a human watching the terrarium.

**What this is not.** Not an automated playtest, not a scripted session, not a substitute for Anna's own
judgement. The point is to convert one human observation session into seven answers that offline data cannot
give.

---

## Before you start (2 minutes)

1. Launch the terrarium with `cozy-v3` selected. `cozy-v2` stays the default for the family demo; this session
   is deliberately on the research profile.
2. Note the seed and the tick counter at start.
3. Keep the Science panel visible the whole time.
4. Session length: **10–15 minutes of wall time.** Stop early if anything looks broken; that is itself a
   finding.

## The seven questions (answer each in one line)

1. **Immobilisation.** How often do creatures stand still for long stretches? Rough proportion of the session.
   (*cozy-v3* was tuned to reduce this; if it is unchanged, that is the answer.)
2. **Purposeful movement.** When they move, does the movement look directed — toward something — or random
   wandering? Point to one example if you can.
3. **Approach and eat.** Do they approach food and actually eat it, at least once? How many times?
4. **Repeated failure.** Do they repeat an action that visibly failed (e.g. EAT on a non-food, or EAT while out
   of reach)? Is the repetition immediate or after a wander?
5. **Science panel.** Does it explain *why* an action was blocked — exhaustion, out of range, not edible,
   already at target? Was there any moment where the panel contradicted what you saw on screen?
6. **Experience-dependent behaviour.** Does anything look like it depends on what the creature did earlier —
   revisiting a place, avoiding something it failed on, preferring one food over another? Say what you saw, or
   "nothing observable".
7. **Does it feel meaningful?** From a human observer's perspective, is there anything to watch? One sentence,
   no hedging needed.

## Optional, if it is cheap

- A screenshot at roughly the one-third point and one at the end, same camera framing.
- Whether the same creature is doing the same thing before and after a reset.

## What to do with the answers

Send them as-is; they go into the record alongside the tick numbers, the seed and the profile name. **No
inference from offline logs will be substituted for these answers.** If a question is unanswerable in one
session ("did it avoid something it failed on" needs a longer session), say so — an unanswerable question is
more useful than a guess.

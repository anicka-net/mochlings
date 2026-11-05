# Ready-to-use PR body — garden backend (draft 2026-11-01)

This file was written while GitHub credentials were unavailable during the build (see
`docs/HANDOFF-GARDEN-20261031.md` §0), so the text below was prepared offline.

**Branch note (2026-11-03).** The original branch `garden/persistent-plants-20261031` was cut
at `87433e7` (#20) and never rebased, so against current `main` it carried 114 commits and 440
files — mostly artefacts and feature lineage from later missions. It was not reviewable.
This PR is instead `garden/clean-20261103`: the six garden commits cherry-picked onto
`origin/main` = `c86119e`. One conflict had to be resolved (the README index block, where
`main` had moved on); every other garden commit applied cleanly. The garden module, the IPC
fields, the persistence, the CLI flag and the Godot presentation are unchanged from the
reviewed branch — only the base moved.

---

## What this is

The first genuinely **persistent** affordance in the terrarium: two rooted fruit-bearing
bushes that keep their identity across harvest, depletion and regrowth. Opt-in
(`--garden {off,g1,g2}`, default `off`); the legacy world is unchanged.

This is an environment change, not an architecture change. No checkpoint, no training, no
module, no reward shaping.

## Why

The corrected binding study (`docs/BINDING-MODULE-CORRECTION-20261031.md`) located the
reason five adapter designs failed in the *data*: a successful EAT consumes its target, so
0 of 4,293 target-present rows are successes, and 93 % of positives are food at distance rank
3. A plant that survives being eaten is the smallest world change that makes the same object
present before and after an outcome.

## What changes in the world

* EAT on a ripe plant takes one portion and **leaves the entity** with the same id and
  position; no delete, no replenishment-queue entry.
* EAT on a depleted plant is rejected by the **ordinary validator**
  (`rejected_not_edible`) — no new special case, no invented penalty.
* Regrowth advances **once per shared physics microstep**, so two or three creatures do not
  make the garden regrow faster.
* `g1_visible`: depletion changes the shape (green circle → green square), so ripeness is
  perceptible. `g2_hidden`: the depleted plant looks identical — the epistemic condition the
  binding study needs (same appearance, different history).
* Hand-feeding a plant harvests one portion instead of deleting the plant.

## Review round: three defects found and fixed

**1. `enable_garden` was not idempotent.** The docstring claimed it was, but a second call removed
only the two ordinary berries and left the first garden's plants in `habitat.entities`;
`GardenState.add_plant` then rejected their ids, so repeating activation raised. The semantics are
now explicit and tested: the same configuration returns the existing state untouched (plants keep
identity, fruit and running timers); a different configuration removes the previous garden and
everything in the world that pointed at it (caretaker hold/point, queued spawn, motor target,
waypoints) and rebuilds fresh at capacity; a placement that would take an unrelated entity's id
raises *before* any mutation, so a refused call leaves the world as it was.

**2. The garden deleted the family's meals.** `prepare_founder_scenario` relocates `red_berry` and
`red_berry_2` next to the founders (in the family demo, around (5.0, 12.2) and (7.0, 12.5)), but
`enable_garden` planted at the static class table (20.0, 3.5) / (28.0, 3.5). Enabling the garden
therefore deleted the nest-side food and put the bushes 15+ units away. Measured before the fix:
**0 garden portions in 240 s and in 600 s**, for 1, 2 and 3 creatures, never closer than 6.2 units
to a plant, while the legacy world at the same seed harvested 106 times. The docs already promised
"the plant replaces the berry at its exact existing position"; the code only did that in a bare
habitat. Fix: default placement adopts the replaced berries' current positions (ids unchanged);
the static table is a fallback; explicit `positions` still overrides both. Nutrition, regrowth
interval and physiology untouched.

After the fix: two creatures reach the bushes within 0.4 s and take one portion each (garden intake
0.01354/s); three creatures capture 0.02083/s, i.e. 91 % of the 0.02286/s ceiling; nobody camps
(parked creatures also take exactly one portion per 240 s). One creature gains nothing and loses
nothing — with a single founder the scenario never relocated the berries, so it keeps eating the
nearby herb exactly as it does with the garden off.

**3. The family budget was never analysed, only the single-body ratio.** New harness
`artifacts/garden-20261031/harness/food_budget.py` separates supply ceilings computed from
constants (two plants 0.02286/s, ordinary herb +0.035/s, legacy world 0.12/s) from observed intake
measured by driving the real population runtime. A family's need at the measured per-body drain is
0.01361/s × N: the garden alone covers one body, garden plus herb covers three at the ceiling. The
legacy world is much richer (observed 0.17854/s) because every eaten item queues a respawn somewhere
— food keeps arriving. The garden deliberately replaces that "food comes to you" chain for the two
replaced sources with a fixed plant on a measured schedule, so a family eats less than before. That
is the intended ecology change, visible in numbers rather than argued. Physiology, nutrition and
regrowth constants were not adjusted to reach any viability target.

### Reconfiguration semantics (documented in `docs/GARDEN-20261031.md`)

Same configuration → no-op preserving state; different configuration → clean removal then a fresh
deterministic garden (fruit and timers do not migrate across a species/mode/placement change);
collision with an unrelated entity → raise before mutating; reset and save/load reproduce a
reconfigured garden; the legacy world and the class-level placement tables are never mutated.

## Regrowth timings: measured, and two proposals rejected

`artifacts/garden-20261031/calibration.json`:

| quantity | measured |
|---|---|
| decisions per simulated second | 2.5 |
| travel rate | 0.604 units/sim-s |
| plant separation (layered) | 8.0 units |
| round trip between plants | **27.29 s** (lower bound) |
| body drain | −0.01361 energy/sim-s |

Declared rule before measuring: the interval must exceed the round trip, or a two-plant
garden never depletes. Chosen: **35.0 s** (1.25× the bound).

* **Rejected 4.0 s** — the design proposal's own number (#38) is 2.42 units of travel, a
  third of the planted separation: the garden would stay decorative.
* **Rejected 6.0 s** — the first provisional value, 3.62 units of travel: still below the
  round trip.

Supply arithmetic: two plants supply 0.02286 nutrition/s (**1.68×** the body's drain); **one
plant alone supplies 0.84×**, so a creature parked at a single bush cannot sustain itself.
That is the intended scarcity, and it is recorded rather than asserted.

## Identity audit (read-only, measured)

`artifacts/garden-20261031/identity-audit.json`:

* an engram's 24-d neural vector is **bit-identical** for two different plants
  (`target_id` is bookkeeping; it is not in `to_vector()`);
* two distinct plants observed from the same relative offset give the **same** 15-d retrieval
  key (cosine 0.99999994) while the same plant from another angle is *less* similar
  (0.99775);
* queried from plant B at the offset where plant A's engram was recorded, **plant A's engram
  ranks first**.

Safe claim: a Mochling remembers "a green circle at this relative geometry, in this body
state", not a bush. If a future design needs "that one, not its twin", something
instance-like has to enter **perception**; a hidden identity channel in memory would be a
privileged label and is prohibited.

## Boundary protection

`tests/terrarium/test_garden.py` test 24: with the garden enabled, the encoder output differs
between ripe and depleted **only** in `shape_ids` in `g1`, and is **bit-identical in every
tensor** in `g2`. The encoder never reads `is_edible`, nutrition, entity type, ids or
`regrow_remaining`. `is_edible` stays truthful in the world; the creature cannot see it.

`EntityView.plant` and `WorldState.garden` (including
`organism_can_perceive_ripeness`) are presentation fields, not neural inputs. Legacy frames
carry neither key and remain byte-identical (4091 bytes, verified).

## Tests

`tests/terrarium/test_garden.py`: **38 tests**, all passing, no mocks — harvest, nutrition,
identity preservation, capacity, depletion rejection, regrowth timing, pause, save/load,
legacy save, shared ecology (1 vs 2 vs 3 actors), contested resource, no double harvest,
determinism, legacy world unchanged, entity count, reset, caregiver hand-feed (ripe and
depleted), `g2` appearance identity, observation-mode reporting, regrowth interval carried in
the entity view, encoder boundary, and a two-creature population save/load round trip.

Full local suite on this branch: **960 passed, 5 xfailed** (308.90 s). That is `main`'s 922
plus the 38 garden tests; none of the xfails is a garden test.

Godot presentation: `garden_presentation_tests.gd` **55 passed, 0 failed** (grew from 53 with the
panel non-intersection and bush scale-stability checks), and all eleven other headless validators
`[ALL PASS]`.

## Docs

`docs/GARDEN-20261031.md` (build + measurements), `docs/GARDEN-PROTOCOL-H0-H6-20261031.md`
(preregistered, unrun), `docs/GARDEN-EDUCATION-20261031.md`,
`docs/GARDEN-MULTISPECIES-20261031.md`, `docs/GEMINI-GARDEN-BRIEF-20261031.md`,
`docs/HANDOFF-GARDEN-20261031.md`, `docs/PLAYTEST-GARDEN-20261031.md`,
`docs/PLAYTEST-COZY-V3-20261031.md`.

`docs/PLAY-HANDOFF-20261104.md` (verified play handoff for a human playtest) and the visual
verification record in `docs/GARDEN-20261031.md` §9a.

**Relationship to PR #38.** `docs/ENVIRONMENT-DESIGN-20261031.md` (PR #38) is the proposal this
feature grew out of and stays as research history; #38 is now **closed as superseded, not merged**,
because two of its concrete rules were measured to be wrong for this world: its 4.0-unit regrowth
window is 2.42 units of travel against a 27.29 s round trip (so the garden would never deplete), and
its static placement would have deleted the family's nest-side meals. `docs/GARDEN-20261031.md` §9
records the comparison and links back.

## Presentation (delegated, then reviewed)

Gemini delivered the plant art, the `garden_panel.gd` panel, the headless presentation tests and
the screenshot harness; I inspected the frames myself and fixed three integration defects: the panel carried a hardcoded
`GARDEN_DEFAULT_REGROW_SECONDS` copy (the frame now carries the configured interval), the
panel leaked `portions/capacity` in `g2_hidden` (a portion count *is* the hidden ripeness), and
a diagnostic key named `kind` tripped the static guard against branching on simulator truth
(renamed `render_path`).

The verification is in `docs/GARDEN-20261031.md` §9a. Eight deterministic frames per mode were
captured against a real backend with **per-frame backend truth** recorded; in `g2` the recorded
sequence is portions 1 → 0 (35.0 s regrow) → 0 (19.0 s left) → 1 while the plant renders
identically, so the pixel-identity claim is not vacuous. I re-measured it independently on the
committed PNGs: primary bush 0 differing pixels in every state pair, second bush 0, the region
between them 0, against 4,885 / 5,283 pixels in `g1`. The whole-frame differences that remain in
`g2` are the left HUD panel (body-state percentages) and the moving creatures, outside the plant
region. Inspected by eye: bushes read as green mounds with red berries, depletion leaves the mound
standing, regrowth shows sprouts and the panel's remaining seconds, `g1` shows `1/1 ripe` /
`0/1 depleted`, `g2` shows `state unknown to the creature` with **no portion count**.

## Invariants

`mvp-0.11` untouched; default care-profile constants untouched; legacy berry semantics and
historical saves unchanged; no privileged label in neural input; no scripted behaviour, canned
dialogue or fabricated memories; no paid compute, no checkpoint uploads; PR #34 untouched.

## Not in this PR

Experiments (H0–H6 are preregistered; H2 was run separately and is PR #42, research-only and
unmerged), educational UI, multi-species gardens, and any L1b explanation receipt ring (L0 is a
separate design PR). Nothing here claims learning or improved viability.

**H2, briefly, because it bears on what this PR is worth:** at frozen `mvp-0.11`, retrieved memory
moves the proposed verb to EAT (TV 0.93 in `g1`, 0.89 in `g2`) but never changes the selected
target, which stays the nest; the genuine harvest engram is evicted at 24.0 s (`g1`) / 34.4 s
(`g2`), before the 35.0 s regrowth; later, `g1` holds no plant memory at all while `g2` holds 50
identical rejection memories that drive EAT at an empty plant. The garden's premise — a remembered
object gives a reason to act differently — is therefore **not supported in the form it was
stated**; what supplies the reason is accumulated failure. The world itself is unchanged by that
finding: it is the same persistent plant with the same measured timings, and the H2 result is what
tells us what the creature does with it.

## Review focus

1. Is the depletion-by-deleting vs depletion-by-keeping the entity difference clean, especially
   for the replenishment queue?
2. Does the encoder really stay blind in `g2` (test 24) and could a future change quietly add
   a channel?
3. Is 35.0 s defensible against the measured round trip, and is the supply/drain arithmetic
   honest about one plant not being enough?
4. Is the `garden_config`-on-restore approach sound for reset-after-load in the population
   runtime?

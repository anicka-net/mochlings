# Multi-species garden: design sketch, not implemented (2026-10-31)

Status: **design only.** Exactly one species (`berry_bush`) exists in the build. This
document records how a second and third species would be added, which constraints they
must satisfy, and what would break if they were added carelessly. No code, no data, no
experiments.

---

## 1. What the current species abstraction already supports

`GardenSpecies` is frozen and data-only:

```
key, capacity, nutrition_per_portion, regrowth_seconds,
ripe_shape, ripe_color, depleted_shape, depleted_color, radius
```

`GardenState` holds a `Dict[str, GardenSpecies]` and plants refer to a species by key, so
adding a species is a data change plus placement, *provided* the new species obeys §3.

## 2. Candidate species (design intent)

| key | role | capacity | regrowth (sim-s) | nutrition/portion | ripe | depleted |
|---|---|---|---|---|---|---|
| `berry_bush` | staple, existing | 1 | 35.0 (calibrated) | 0.40 | green circle | green square |
| `sun_fruit` | high value, slow | 1 | 55.0 | 0.65 | yellow triangle | yellow square |
| `herb_clump` | low value, fast | 2 | 12.0 | 0.15 | green triangle | green star |

Intended ecology: `sun_fruit` pays more per portion but punishes waiting; `herb_clump`
makes a poor but reliable floor. Together they make "which plant, and when" a real
question rather than a single optimal bush.

**Do not implement these before H2/H4.** If the creature's choice does not depend on
memory, a three-species garden only multiplies the amount of behaviour the creature does
not use.

## 3. Constraints every new species must satisfy

1. **Perceptible or reconstructible.** Ripeness must either be visible (`g1`) or derivable
   from the creature's own history (`g2`). No species may encode ripeness in a channel the
   creature cannot read, and no species may hide its *existence* — a plant the creature
   cannot see is not part of its world.
2. **Appearance collision check.** Every (shape, colour) pair must be distinct from the
   baseline world's four combos *and* from other garden species' states, or the creature
   loses the ability to tell one species from another. Baseline combos in use: red circle,
   yellow square, blue star, green triangle. Current garden: green circle (ripe), green
   square (depleted).
3. **No privileged affordance.** `EntityType.FOOD` stays simulator truth; `is_edible` and
   `nutrition` stay world truth. The encoder must not read any of them (acceptance test 24
   pins this).
4. **Timing must be calibrated, not inherited.** Each species' `regrowth_seconds` must be
   justified against the measured travel rate (0.604 units/sim-s), the measured drain
   (−0.01361/sim-s) and the plant separation. A number copied from another context is a
   guess, not a design.
5. **Supply arithmetic must be stated.** For each species: portions per second × nutrition
   per portion, compared to body drain. The current garden's figure is 1.68× drain for two
   plants, 0.84× for one. Any new species must publish the same two numbers, and a garden
   that cannot sustain one body must say so.
6. **Deterministic.** No RNG in the garden; iteration in sorted id order.
7. **Persistence-compatible.** `GardenState.from_dict` must accept saves that contain
   species the current build does not know, without silently dropping plants: unknown
   species must raise a clear error at load rather than produce a plant with default
   properties. (Currently a save is a full snapshot including species definitions, so this
   is satisfied by construction; it must stay that way.)
8. **Shared-ecology neutrality.** Regrowth advances once per physics microstep regardless
   of actor count (acceptance test 13). New species must reuse the same hook.

## 4. What would break

* Two species with the same (shape, colour) ripe appearance → the creature cannot
  distinguish them; every "which plant" measurement becomes uninterpretable.
* A species whose depleted appearance equals another species' ripe appearance → a
  cross-species confusion that looks like memory failure.
* A species with an uncalibrated 3.0 s regrowth → it refills faster than the creature can
  walk between plants, so the garden never depletes and the design goal silently vanishes.
* Adding a `ripeness_id` or an `is_ripe` neural input to "help" the creature → privileged
  label; prohibited, and it would invalidate every ablation that relies on the creature not
  being able to see the truth.

## 5. Staged rollout, if it ever happens

1. Add `sun_fruit` only, one plant, in the layered profile. Re-run H0 (mechanism) and H2
   (memory ablation) before collecting anything else.
2. Only if H2 shows the choice depends on memory, add the second species and run H3/H4 with
   both species present.
3. Keep `g1`/`g2` as separate observation modes per species set, never mixed within one run.

## 6. What this document is not

It is not a commitment to build multi-species gardens, not a claim that multiple species
would be more interesting, and not evidence about learning. It exists so that a future
implementer cannot re-introduce the privileged-label or uncalibrated-timing errors this
project has already spent effort removing.

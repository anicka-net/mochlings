# Handoff — the garden build (2026-10-31)

Self-contained: everything needed to continue this work without reading the previous
thread. Read the first two sections if you read nothing else.

---

## 0. The blocker you must know about first

**GitHub credentials are dead.** `gh auth` is invalid for both accounts, no `GH_TOKEN` /
`GITHUB_TOKEN` in the environment, the credential helper has no `github.com` entry, and SSH
to `github.com` fails with `Permission denied (publickey)`. So no fetch, push, PR, merge or
CI run was possible during this mission. Everything below is **committed locally and
unmerged**, on branches prepared to become PRs the moment credentials return.

**One question for Anna:** re-authenticate GitHub (`gh auth login` or restore the SSH key),
or explicitly say the work should stay local. Nothing else is waiting on her for the code
itself.

## 1. What exists now

| branch | head | contents | state |
|---|---|---|---|
| `design/environment-proposal-20261031` | `1adeff9` | the three-design proposal (PR #38, docs only) | unchanged, still unmerged, still awaiting review |
| `garden/persistent-plants-20261031` | `9dc6991` | the garden: module, wiring, persistence, IPC, CLI, 26 tests, calibration and identity-audit harnesses, six documents | complete locally, unmerged |
| `visual/garden-presentation-20261031` | — | Gemini's art, plant drawing, panel and presentation tests | in progress (see §7) |

`main` is `c86119e` (PR #37 merged). PR #34 (`b212187`) is untouched.

## 2. The world change in one paragraph

Two ordinary standing berries are replaced, opt-in, by two rooted **persistent** plants that
survive being harvested, stay empty for a measured interval, and refill while keeping their
entity id and position. Eating a ripe plant takes one portion and leaves the plant; eating an
empty plant is rejected by the ordinary validator (`rejected_not_edible`), not by a new
special case. `--garden off` is the default and the legacy world is byte-identical. The
interval is **35.0 simulated seconds**, and that number is measured, not inherited (§4).

## 3. Identity: what "the same plant" can mean here (measured)

`artifacts/garden-20261031/identity-audit.json`, harness
`artifacts/garden-20261031/harness/identity_audit.py`:

* an engram's 24-d neural vector is **bit-identical** for two different plants
  (`target_id` is stored as bookkeeping but is not in `to_vector()`);
* two distinct plants observed from the same relative offset produce the **same** 15-d
  retrieval key (cosine 0.99999994, float32 identity) — while the *same* plant from another
  angle is *less* similar (0.99775);
* queried from plant B at the offset where plant A's engram was recorded, **plant A's engram
  is rank 1**.

Safe claim: a Mochling remembers *"a green circle at this relative geometry, in this body
state"*, not a bush. If the design ever needs "that one, not its twin", something
instance-like must enter **perception**; a hidden identity channel in memory would be a
privileged label and is prohibited.

Caveat: cosine margins are 0.0022 because shape/colour/body dominate the key, so retrieval
*order* flips with a narrow margin. Behavioural claims wait for H2/H4.

## 4. Timing: calibrated, and two rejected proposals

`artifacts/garden-20261031/calibration.json`:

| quantity | measured |
|---|---|
| decisions per simulated second | 2.5 |
| travel rate | 0.604 units/sim-s |
| plant separation (layered) | 8.0 units |
| round trip between plants | **27.29 s** (lower bound) |
| body drain | −0.01361 energy/sim-s |
| energy in one portion (0.40) | ≈ 29.4 s of body time |

Decision rule declared before measuring: the interval must exceed the round trip, or a
two-plant garden never depletes. Chosen: **35.0 s** (1.25× the bound).

* **Rejected: 4.0 s** (the design proposal's own number) = 2.42 units of travel — a third of
  the planted separation; the garden would stay decorative.
* **Rejected: 6.0 s** (first provisional value) = 3.62 units — still below the round trip.

Supply arithmetic: two plants supply 0.02286 nutrition/s (1.68× drain); **one plant alone
supplies 0.84× drain**, so a creature parked at a single bush cannot sustain itself. That is
the intended scarcity, and it is recorded rather than asserted.

## 5. Boundary protection (the part that would be easiest to break later)

`tests/terrarium/test_garden.py` test 24 pins it mechanically: with the garden enabled, the
SensoryEncoder output differs between ripe and depleted **only** in `shape_ids` in `g1`, and
is **bit-identical in every tensor** in `g2`. The encoder never reads `is_edible`, nutrition,
entity type, ids or `regrow_remaining`. `is_edible` stays truthful in the world (a depleted
plant is not edible) — the world knows, the creature does not.

`EntityView.plant` and `WorldState.garden` are presentation fields for the human renderer;
they are not neural inputs. Legacy frames carry neither key and remain byte-identical (4091
bytes, verified).

## 6. The two observation modes, and why both exist

* **`g1_visible`** — depletion changes the shape (green circle → green square): the playable
  garden, where ripeness is genuinely perceptible to the creature and the player.
* **`g2_hidden`** — the depleted plant looks identical to the ripe one: the epistemic
  condition the binding study needs (same appearance, different history).

`GardenState.summary()` reports `organism_can_perceive_ripeness` so no interface can silently
show the human more than the creature knows.

## 7. Visual delegation (Gemini) — status

Delegated, not improvised. Channel: Paseo `antigravity` provider (Gemini), verified with a
smoke run; the standalone `gemini` CLI is present but its account tier is ineligible, and
Paseo's `gemini` provider is not configured.

The contract is `docs/GEMINI-GARDEN-BRIEF-20261031.md`: authoritative IPC fields, five states,
the **epistemic pixel rule** (when `organism_can_perceive_ripeness` is false, the rendered
plant must be identical in every state — no badge, colour, icon, animation or particle), the
deliverables (`terrarium/art/garden/*.png`, `art/guides/garden_states.md`,
`garden_panel.gd`, `garden_presentation_tests.gd`), the seven headless acceptance tests, and
the forbidden list (no derived state, no invented telemetry, no narrative about the creature,
no edit to `mochi/` or Python tests, client never decides harvest success).

Current state: the agent ran in its own worktree
`/tmp/wt-garden-visual` (branch `visual/garden-presentation-20261031`), generated plant art,
and was still working when this handoff was written. **If it has not finished or its output
does not verify, the visual task is pending** — it must not be improvised by whoever picks
this up. Verify with
`godot --headless --path terrarium -s scripts/garden_presentation_tests.gd`, with test 3
(g2 ripe vs depleted renders identical) being the one that matters.

## 8. Educational telemetry: ingredients only, nothing built

`docs/GARDEN-EDUCATION-20261031.md`. Permitted inputs are existing recorded fields (world
state, plant sub-view, body state, proposed/executed action, outcome, memory count). Prohibited:
inner-experience claims ("it is hungry", "it remembered"), invented narration or fabricated
memories, and showing hidden truth the creature cannot perceive. What a learner can honestly
do: predict-then-check against telemetry, derive the supply/drain budget, treat a rejection as
data, and design the same memory ablation the research protocol uses.

## 9. Experiments: preregistered, unrun

`docs/GARDEN-PROTOCOL-H0-H6-20261031.md`. Seeds `{0,1,2,3,4}`, both profiles, declared decision
rules, falsifiers, and a list of things the protocol refuses to do.

* **H0** mechanism replication — any deviation is a bug, not a result.
* **H1** the epistemic floor: in `g2`, encoded tensors are bit-identical between ripe and
  depleted, so a non-zero behavioural difference would be a boundary bug.
* **H2** memory ablation — **run this first.** If `bank_full` vs `bank_empty` changes the
  top-1 proposal in < 5 % of placements, the creature's choice does not depend on memory,
  the difference between `g1` and `g2` is moot, and the design must be revised before
  anything else is collected. It is the cheapest test that can kill the design.
* **H3** revisit behaviour after depletion — the honest baseline: predicted mostly rejected
  re-attempts inside the interval (wasted decisions), not improvement.
* **H4** stale memory in identical-appearance conditions — the sharpest test; predicted null
  (±0.05) because retrieval follows geometry and valence does not follow the memory.
  Counterbalanced across seeds to expose position bias.
* **H5** positional versus object-bound attachment — predicted positional (Δ-in-Δ ≈ 0).
* **H6** ecological viability versus the legacy berry world — predicted **not better**; must
  never be reported as a welfare improvement it did not measure.

## 10. The garden is interesting even if learning fails

Three independent reasons, none of which require the creature to learn:

1. **As a play affordance:** the world visibly has consequences and a returning state; the
   player can anticipate a refill and watch the creature meet scarcity.
2. **As a data generator:** it is the first world state where the *same object* is present
   before and after an outcome — the exact condition the binding study's data lacked (0 of
   4,293 target-present rows were successes).
3. **As a falsifiable design:** H2 and H4 can kill it cheaply; if they do, the result is
   "this environment does not give memory a behavioural role at this checkpoint", which is a
   real answer and not a failure of nerve.

## 11. Multi-species extension: design only

`docs/GARDEN-MULTISPECIES-20261031.md`. Eight constraints any new species must satisfy:
perceptible-or-reconstructible ripeness, appearance-collision check against the baseline
combos, no privileged affordance, **calibrated** timing with published supply arithmetic,
determinism, persistence compatibility, shared-ecology neutrality, and no hidden identity
channel. Staged rollout gated on H2. Not implemented.

## 11b. PR sequence (prepared, blocked by §0)

The mission's sequence, with what exists for each step:

| step | branch | contents | status |
|---|---|---|---|
| A — design proposal | `design/environment-proposal-20261031` (`1adeff9`) | `docs/ENVIRONMENT-DESIGN-20261031.md` only | PR #38 open, unmerged, awaiting Anna; **not** updated with the garden code (it stays docs-only by design) |
| B — backend | `garden/persistent-plants-20261031` (`9a7129a`) | garden module, wiring, persistence, IPC, CLI, 26 tests, harnesses, six documents | complete locally; **must not merge before review + green CI**; push blocked |
| C — visuals | `visual/garden-presentation-20261031` (Gemini's worktree `/tmp/wt-garden-visual`) | art, guides, `garden_panel.gd`, `terrarium_view.gd`, presentation tests | in progress; merge only after its headless tests pass |
| D — research | not created | H0/H2/H4 harnesses and results | not started; H2 runs first, after B is reviewed |
| E — playtest handoff | `docs/PLAYTEST-GARDEN-20261031.md` (inside B) | kit and observation sheet | written, not run |

The timing correction to A is carried as amendment E1 **inside B** (it edits A's document),
so merging A then B leaves main consistent. B's history includes A's commit; a PR opened
from B against `main` will show only B's diff once A is merged.

## 12. Ordered open items, reproduction, traps

**Ordered:**

1. Anna re-authenticates GitHub (or declines) — see §0.
2. Anna reviews PR #38 (design proposal, docs-only, unchanged) and answers its four questions.
3. Review the garden branch; then push and open the backend PR (must stay unmerged until
   review + green CI). The branch is ready: full local suite **947 passed, 5 xfailed**
   (300.78 s, none of the xfails is a garden test); Godot suite unchanged.
4. Run **H2**, then **H4**, before any data collection. Do not build multi-species or
   educational UI before H2.
5. Run the human playtest (`docs/PLAYTEST-GARDEN-20261031.md`, verified launch commands).
6. Merge Gemini's visual branch only after its headless tests pass — especially test 3.
7. PR #34's disposition remains Anna's call; do not touch it.

**Reproduce:**

```
PYTHONPATH=. python artifacts/garden-20261031/harness/calibrate_regrowth.py
PYTHONPATH=. python artifacts/garden-20261031/harness/identity_audit.py
python -m pytest tests/terrarium/test_garden.py -q          # 26 passed
python -m pytest tests -q                                   # full suite
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --garden g1 --port 8765
```

**Traps worth keeping:**

* A number inherited from another context is a guess. The design proposal's own 4.0 was wrong
  by a factor of nine against the intended behaviour; only measurement caught it.
* `dataclasses.asdict` recurses into nested dataclasses, so a per-view `to_dict` omission is
  **not** honoured in the parent frame. This leaked `"plant": null` into legacy frames and
  broke a byte-identity test; fix by serialising entities explicitly.
* A control that merely *ignores* a variable is not blind — remove the capacity to read it
  (carried over from the binding study).
* `hand_feed()` deleted its target and queued replenishment; for a persistent plant that
  silently destroys the identity the feature exists to provide.
* Regrowth must advance **once per shared microstep**, not once per actor, or two creatures
  make the garden regrow twice as fast.
* Rejections are not bugs. A depleted plant that stays empty is the feature.

## 13. Invariants honoured

`mvp-0.11` (`03b754aa…`) untouched; default care-profile constants untouched; legacy world
and historical saves unchanged; no privileged label in neural input; no scripted behaviour,
canned dialogue or fabricated memories; no paid compute, no checkpoint uploads, no deployment;
PR #34 untouched; visual work delegated rather than improvised.

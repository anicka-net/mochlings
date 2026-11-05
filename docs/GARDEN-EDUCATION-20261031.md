# Educational telemetry: what a learner may and may not be told (2026-10-31)

Status: **ingredients recorded and specified, no learner-facing product built.** This
document lists the honest inputs an educational layer can read from the garden build, and
the things it must never invent.

The single rule: **every displayed statement must be traceable to a recorded field, and no
displayed statement may describe an inner experience.** A Mochling is an artificial organism
with a body state, a perception limit and a memory bank. It is not a character with feelings,
and this build does not give it a voice.

---

## 1. What the world already records (permitted inputs)

These are real fields produced by the existing code, not proposals:

| field | source | what it honestly supports |
|---|---|---|
| `tick`, `sim_time` | `WorldState` | pacing, "how long ago", regrowth arithmetic |
| entity `id`, `position`, `shape`, `color`, `size`, `is_movable` | `EntityView` | what is physically there; what is visible |
| `plant.{species,portions,capacity,ripe,regrow_remaining}` | `EntityView.plant` | garden state *for the human reader*; gated by observation mode (§3) |
| `garden.{observation_mode,organism_can_perceive_ripeness}` | `WorldState.garden` | the epistemic framing: what the creature can and cannot see |
| body `energy`, `hunger`, `fatigue`, `curiosity` | `MochlingStateView` | physiological state; the reason a body must act |
| proposed action verb and `target_id` | telemetry | what the controller proposed |
| executed action verb and `status` | telemetry | what the world allowed, e.g. `success`, `rejected_not_edible` |
| `nutrition_gained`, `reward`, `displacement` | outcome | the measured consequence |
| memory count and retrieved engram *outcomes* | `recent_engrams` | that a memory was retrieved and what its recorded outcome was |
| rejection events | telemetry + engrams | failed attempts as first-class data |

## 2. What must never be displayed or generated

* Any inner-experience claim: "the Mochling is hungry", "it wants", "it remembered that",
  "it feels safe", "it likes you". The body variables are numbers; the inference from number
  to feeling is not licensed by anything this build measures.
* Fabricated memory text ("yesterday you ate a berry by the rock") or scripted dialogue,
  canned phrases, invented autobiographical narration.
* Inferred introspection summaries ("it noticed the plant was empty"). What is recorded is
  the *action outcome*, not the noticing.
* Hidden state presented as if observable: in `g2_hidden` the learner must not be told that a
  plant is depleted by an interface cue that the creature cannot perceive (see §3).
* Simulator truth as a learning shortcut: `entity_type`, `is_edible`, nutrition values and
  regrowth timers must not be fed to the controller in a way that lets it succeed without
  perceiving — and equally must not be presented to a learner as if the creature used them.

## 3. The observation-mode rule

`garden.organism_can_perceive_ripeness` is the switch:

* **`g1_visible`** (`true`): the depleted plant looks different (green circle → green square).
  The learner and the creature see the same thing. Any UI may show ripeness because it is
  genuinely perceptible.
* **`g2_hidden`** (`false`): the depleted plant looks *identical*. An interface may show the
  plant's appearance (identical in both states) but must not add a badge, colour or icon
  that reveals ripeness. If the interface wants to teach what the creature knows, it must
  show **the creature's own history** (that it was rejected here) rather than the world's
  hidden truth.

This is the one place where an educational layer can accidentally destroy the experiment.
The rule is mechanical: read `organism_can_perceive_ripeness`, and if false, render nothing
that distinguishes states.

## 4. What a learner can honestly do with this

1. **Predict, then check.** "I think it will try the empty bush again" — then read the
   telemetry: proposed verb, target, status. The prediction is falsifiable against a record.
2. **Compute the budget.** Measured: body drain −0.01361 energy/sim-s; one portion = 0.40
   nutrition ≈ 29.4 s of body time; two plants refilling every 35.0 s supply 0.02286/s
   (1.68× drain); one plant alone supplies 0.84× drain. A learner can derive "one bush is
   not enough, and here is the arithmetic".
3. **See a rejection as data.** A `rejected_not_edible` EAT is not a bug or a mistake; it is
   the world's honest verdict on an action that could not work. Failure is recorded, not
   hidden.
4. **Design an ablation.** H2 (memory removed) is explainable in one sentence: same world,
   same body, no memories — does the choice change? That is a real experimental control, and
   it is the same control the research protocol uses.
5. **Separate appearance from knowledge.** In `g1` the plant's state is visible; in `g2` it is
   not. A learner can state exactly why a creature in `g2` cannot know something unless it
   remembers it.

## 5. Sample honest record

One JSONL line, garden world, g1, harvest:

```json
{"tick": 412, "sim_time": 164.8, "creature": {"x": 20.6, "y": 3.9},
 "body": {"energy": 0.41, "hunger": 0.82, "fatigue": 0.30, "curiosity": 0.44},
 "proposed": {"verb": "eat", "target_id": "bush_terrace"},
 "executed": {"verb": "eat", "target_id": "bush_terrace", "status": "success"},
 "outcome": {"nutrition_gained": 0.40, "reward": 1.80, "displacement": 0.0},
 "plant": {"portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0},
 "garden": {"observation_mode": "g1_visible", "organism_can_perceive_ripeness": true}}
```

Nothing in that line says how the creature felt, what it intended, or what it understood.
Everything in it is a measured fact about the world and the body.

The same event in `g2_hidden` is identical except `portions: 0, ripe: false` is **not**
rendered to the learner (the appearance is unchanged), and `organism_can_perceive_ripeness`
is `false`. The record may still hold the truth for audit; the *display* must not.

## 6. What is not built

No lesson plan, no quest, no scoring, no narration, no UI. Those are product decisions for
after H2/H4 answer whether the garden supports the behaviour the teaching would describe.
Teaching "the creature remembers which bush it emptied" before H4 measures it would be
teaching a claim the project has not established.

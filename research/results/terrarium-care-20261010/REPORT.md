# Local terrarium care repair — 2026-10-10

The selected checkpoint passed the declared feeding, toy, touch, speech and
600-tick care gates and is installed in Codex's dedicated CPU MCP backend.
This establishes a usable scripted care prototype. Human playability and
conversation remain untested.

Anna authorized local iteration toward a playable game. Codex implemented,
trained and measured these changes on `sol/terrarium-learning-loop`, based on
`0750fa5a05729532d0c52a56793803cfed412b10`. Wisdom Care Stage A remained frozen
(45 files verified); its completed GLM review was not repeated. No paid API,
external reviewer, outcome judge, GPU job or remote publication was used.

## Acceptance and fresh results

Before final testing, the candidate bytes and unused seeds were recorded in
`runs/terrarium-care-20261010-v3/manifest.json`. Core care crosses six seeds,
two food placements, pointing on/off and original/permuted visible cues:
48 dependent scenarios. Compound care crosses the same six worlds with three
dialogue conditions. Speech crosses six different seeds, three body labels,
two greetings and empty/one/three-turn synthetic histories.

| Gate | Required | Final result |
| --- | --- | --- |
| Pointed food consumed within 20 ticks | ≥90% | 24/24 |
| Unpointed food consumed within 20 ticks | ≥75% | 23/24 |
| Compound meal consumed | ≥90% | 18/18 |
| Compound toy pushed | ≥80% | 18/18 |
| Touch decisions selecting WAIT | ≥90% | 100% |
| Complete Hungry / Sleepy / Play word | ≥90% each | 36/36 each |
| Sustained care, 600 ticks per seed | ≥2 meals; energy >.15; hunger <.85; food delay ≤20 ticks | 12/12 meals per run; energy ≥.52; hunger ≤.765; delay ≤5 ticks |

Final core/compound seeds: **10201..10206**; speech: **10301..10306**;
sustained care: **10401..10404**. All four sustained runs consumed every meal
(48/48 total). At 2.5 cognition ticks/second each covers four simulated minutes.
The caretaker offers food at hunger ≥.40 or energy ≤.25, brings a toy after
consumption, and touches at fatigue ≥.65. This is active scripted care.

The four care traces have identical aggregate actions/body extrema, with
mostly cosmetic seed variation. They are not four independent demonstrations
of diverse-world robustness. The 48 core scenarios and 108 speech fixtures
also share worlds; denominators do not represent independent replication.
Earlier reserved sets 9601/9701/9801 and 9901/10001/10101 were consumed by failed
candidates and then treated explicitly as development data. They are not fresh
validation of this candidate.

Raw final evidence: `runs/terrarium-care-reserved-validation-v3-20261010/`
(`plan.json`, `core.json`, `interactions.json`, `speech.json`, `continuous.json`,
`results.json`; failures is empty). A compact copy of the final result and
installed provenance is [VALIDATION.json](VALIDATION.json).

## What changed, and what caused the improvement

Runtime repairs are part of the result and must not be credited to training:

- Nutritional supervision uses experienced EAT outcomes, excluding neutral
  LOOK/APPROACH and out-of-range attempts from edibility evidence.
- The contact gate matches harmful memories to the contacted visible cue.
  With identical V2 weights, this repair changed unpointed feeding from 13/24
  to 23/24. Visible caretaker pointing can permit leaving another contact;
  the neural heads still choose the next action and target.
- Retrieval follows explicit target, visible attention, caretaker pointing,
  then nearest visible cue. Spawn identities advance the saved generation
  counter so consumed objects do not cause accidental identity reuse.
- A shared actor/replay policy masks LOOK for one decision when the neural
  preferred reachable cue matches the immediately preceding inspection.
  This inspection cooldown stopped late repeated-LOOK feeding stalls.
  It uses existing working state and introduces no hidden affordance input.
- Action and speech share prefix construction. Left-padded dialogue preserves
  each example's text/query positions. Motor inference uses backbone hidden
  states without calculating unused vocabulary logits; equality checks passed.

The selected motor combines V7 with a narrow consumption-rejection update.
V7 trained its 512-parameter action query and 3078-parameter verb head on
5210 records for two epochs, batch 16, lr .0003: 1690 rehearsal, 1680 short
interaction, 840 repeated-care and 1000 cue-diverse V2 examples.

The later update trains only 512 values in
`working_projector.proj.weight[:,14]`, the rejection-status feature column.
Four genuine low-hunger post-EAT-not-edible states from previously consumed
9601/9603 worlds supervise exploratory PUSH, balanced with 46 hungry-rejection
controls. AdamW uses 60 steps, lr .001, zero weight decay and a column gradient
mask; minibatches sample eight examples from each group with replacement.
Every other parameter/column, non-rejection logits, frozen ancestral tensor and
all 28 plain-text losses remain exact. A longer 200-step variant was retained
but not selected. Training labels use legitimate outcomes and visible cues.

## Speech is a three-word neural body readout

A **4→16 ReLU→3** classifier (131 parameters) selects the first token from the
closed vocabulary **Hungry., Sleepy., Play.**; the frozen LM completes the word
and terminates it. It is separately supervised, with no roleplay system prompt
or runtime body-threshold-to-string rule. The class supervision itself is
explicit: Sleepy at fatigue ≥.85, otherwise Hungry at hunger ≥.35, otherwise Play.
The first word is determined by this small classifier, not by ancestral
language semantics. General dialogue and emergent understanding are unestablished.

The classifier was trained on CPU for 3000 full-batch AdamW steps, lr .01, on
1944 fixtures: 48 seeds (3000..3047) × three states × two greetings × three
history lengths =864, plus 270 independent body boundary combinations × two
greetings × two history lengths =1080. Repeated body vectors across histories
are not independent samples. Its initializer is retained in
`runs/terrarium-vocal-head-preflight-20261010/classifier.pt`.
Final integration reused those exact trained weights with **zero new optimizer
steps**, replacing an unsuccessful full-vocabulary logit-bias mode with the
explicit three-token first-step restriction. Every other parameter and all
28 plain-text losses stayed exact. The earlier speech query/body-query training
is retained for word completion, and speech modules are excluded from motor
training. Greedy decoding is used in the game.

## Controls, retention and failed approaches

On development seeds 9001..9006 with the final runtime, published weights fed
5/24 pointed and 13/24 unpointed; an information-limited teacher fed 24/24 each;
one randomized bridge fed 0/24 pointed and 7/24 unpointed. Raw controls:
`runs/terrarium-final-runtime-controls-20261010/`. The randomized bridge used
an implicit seed inherited from the last reset and is a single control.
The early `flat_debug` control with layered coordinates is invalid and excluded.
There is **no matched simple-MLP motor comparison** here, so motor results are
engineering acceptance only and do not satisfy the methodology's full baseline
standard for scientific model comparisons. The body MLP itself performs the
speech classification; no advantage from language-model scale is established.

The selected motor retained .9800/.9867/.9867/.9933 action accuracy on the
existing 150-record validation/test/compositional/counterfactual files.
These repeatedly reused files measure retention, not fresh generalization.
ID scrambling, entity reordering and hidden-affordance changes were invariant
on the tested fixtures. Memory and caretaker regression gates passed.

Short tests hid later failures: V7 delayed meals 25/45 ticks at 600 ticks;
V8 and V10 depleted energy to zero; V9's energy fell to .101/.051; V11 delayed
food up to 565 ticks. Context shortening, query-position changes and broad
inspection restrictions failed other gates and were not retained. An attempted
post-taste corpus expansion with zero qualifying examples stopped before
training. The first frozen candidate missed toy acceptance (14/18); the next
missed Hungry speech (32/36). A pure body classifier correctly classified the
latter fixtures, identifying competing LM token logits as the speech problem.
These negative results and their raw traces remain in ignored `runs/` and
`runs/caretaker-mcp/LEARNING-HANDOFF.md`.

## Installed identity, checks and reproduction

Selected checkpoint: `runs/terrarium-care-20261010-v3/candidate.pt`, SHA256
`fabd48124a18aa1883ea335fbe228a6d0f16c875a47fef297efde20b651dd017`.
Its bridge has 844506 parameters. The frozen 27M ancestor is
`qyxu1994/instanton-childes-heavy`, revision
`46b523640cdf264b18f0683d71ca9fd8dd40a064`, tensor hash `a46ef8a6c119f733`.
The published MVP-0.11 file remains SHA256
`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`.
Motor updates assert zero ancestral gradients and bitwise tensor equality;
newer experiments check all 28 standard plain-text conditional losses.

Full offline CPU suite: **324 passed, 4 expected failures**, 77.79 seconds
(`/tmp/mochlings-learning-final-v3-pytest.log`). Godot framing and all ten
in-engine pointer/UI checks passed with these exact checkpoint bytes
(`/tmp/mochi-final-playtest-o63qc21z`; `/tmp/mochlings-final-v3-godot.log`).
Loader tests cover optional speech modules, strict tensors/token IDs, atomic
failure, legacy disabling and first-step-only vocabulary restriction.
A subsequent source edit changed only a speech comment; both source digests
are retained in the manifest.

Codex's existing `mochlings` stdio MCP entry point now connects to the selected
offline backend on **127.0.0.1:8766**, PID **3330729**. SDK protocol
2025-11-25 exercised all ten tools. Actual Codex tools independently verified
feeding, toy PUSH, touch WAIT and Hungry speech, then reset seed 42 paused at
tick 0. The first observe after replacement returned a stale-connection error;
a read-only retry reconnected. Live telemetry confirms the loaded SHA above:
`runs/terrarium-care-20261010-v3/loaded-identity.json`. MCP traces and rollback
command are in the same directory. The owned old prototype on 8767 was stopped.

From the repository root, launch a separate graphical trial:

```sh
.venv/bin/mochi-terrarium --offline --checkpoint runs/terrarium-care-20261010-v3/candidate.pt
```

Reproduce the final matrix in a new output directory (these seeds are now used):

```sh
.venv/bin/python -m mochi.experiments.terrarium_play_check \
  --checkpoint runs/terrarium-care-20261010-v3/candidate.pt \
  --output runs/terrarium-care-recheck --fresh-seed-offset 600 --continuous-ticks 600
./scripts/run_playtest_validation.sh --checkpoint runs/terrarium-care-20261010-v3/candidate.pt
```

Next: a human Godot trial with ordinary dragging, pointing, feeding and toy
play. Record concrete confusing interactions before further training. The
current vocabulary reports body state; richer conversation would require a
separate objective and acceptance criteria. CLAIM-017 is narrowed accordingly.

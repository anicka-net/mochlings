# Nonlethal energy exhaustion and slow recovery (`cozy-v2`)

Status: implemented on `feat/nonlethal-exhaustion`, awaiting review. Baseline:
`main` at the merge of PR #19 (`5b2a6a8`).

This note covers one authored body rule: **a Mochling that spends its last energy
stops acting, stays alive, and recovers slowly on its own.** It is world
physiology, not a learned behaviour, not sleep, not a penalty and not a death.

## 1. Why this exists

PR #19 reproduced a real newborn at `energy = 0.0` that then acted normally for
73 further decisions (`docs/PLAYABILITY-AUDIT-20261026.md`, Finding 1). Energy
was a number with no consequence: the body could keep walking, eating and
pushing on empty. That is a playability hole (nothing about the body matters) and
a modelling hole (the body gate is missing).

The fix is deliberately not a death mechanic. Mochlings keep identity, memories,
neural context, appearance and lineage; the body simply cannot act until energy
is restored, either slowly on its own or immediately by the player's hand-feed.

## 2. The rule (exact)

Constants live in `mochi/terrarium/day_cycle.py`:

| Constant | Value | Meaning |
| --- | --- | --- |
| `EXHAUSTION_ENTER_ENERGY` | `0.0` | enter when the pre-action body is at or below this |
| `EXHAUSTION_EXIT_ENERGY` | `0.25` | release threshold |
| `EXHAUSTION_MINIMUM_TICKS` | `25` | minimum episode length (anti-chatter floor) |
| `EXHAUSTION_RECOVERY_ENERGY` | `0.0030` | gross authored recovery per gated decision |
| `EXHAUSTION_WARNING_ENERGY` | `0.15` | early warning threshold |
| `EXHAUSTION_RESCUE_ENERGY` | `0.40` | a player hand-feed at or above this releases immediately |

Timing rule, deterministic and one boundary wide:

1. The gate is evaluated **per actor on the pre-action body** at the start of
   cognition, exactly like the existing fatigue reflex.
2. The decision that spends the last energy therefore executes normally and is
   audited as a controller decision.
3. The next boundary enters exhaustion: the brain still proposes normally, the
   body executes a typed `WAIT`, and the audit records
   `status: physiological_exhaustion`, `source: physiology`.
4. Motor is stopped, including any outstanding waypoints and target. A body whose
   energy reached zero during a decision also has its route cleared in that same
   decision, so the interval before the gate has no residual glide.
5. Release needs `energy >= 0.25` **and** `exhausted_ticks >= 25`, unless the body
   was rescued to `>= 0.40` in one jump (hand-feed), which releases immediately.

### Precedence

Explicit and tested, highest first:

1. family nesting ceremony (world rule, unchanged)
2. nonlethal energy exhaustion (`cozy-v2` only)
3. fatigue-rest reflex (enters at fatigue >= 0.90, holds >= 25 ticks, exits at
   fatigue <= 0.25; `cozy-v1` and `cozy-v2`)
4. ordinary controller execution

Entering exhaustion ends any in-progress fatigue-rest episode; while exhausted the
fatigue gate is not evaluated. A fresh rest episode may begin after recovery.

## 3. Economics of the recovery (why it is genuinely net positive)

A gated decision costs the ordinary basal metabolism plus the WAIT cost, scaled by
the cozy expense scale (0.25):

- outside the nest: `(0.005 + 0.002) * 0.25 = 0.00175`
- inside the nest (WAIT cost halves): `(0.005 + 0.001) * 0.25 = 0.0015`

The authored recovery is granted **on top of** those expenses, so the net gain is

- outside the nest: `0.0030 - 0.00175 = +0.00125` energy per decision
- inside the nest: `0.0030 - 0.0015 = +0.0015` energy per decision

Reaching the 0.25 release threshold therefore takes about 200 decisions (80
simulated seconds) outside the nest and about 167 decisions (67 s) inside it. The
audit exposes both terms separately as `delta_energy_recovery` (gross) and
`delta_energy_expense` (negative), so the recovery can never be mistaken for a
relabelled WAIT: a plain WAIT with no recovery holds energy exactly at 0.0, which
the test suite asserts explicitly.

Hand-feeding a berry adds `~0.45` energy in one step, which is more than five
times the passive rate over an entire recovery — the player's intervention stays
clearly better, and the rescue threshold makes it feel immediate.

## 4. What exhaustion must never do

- **No death, no memory wipe, no forced archival.** Nothing in the code path
  removes an actor, clears a memory bank, or archives anything.
- **No manufactured sleep.** The gated tick is never sleep-eligible, even at night
  in the nest (`habitat.apply_circadian_rest(..., sleep_eligible=...)`), and it
  resets the consecutive-sleep streak so a mixed streak can never reach
  `SLEEP_CONSOLIDATION_TICKS`. A genuine night sleeper is unaffected (tested as a
  positive control).
- **No fabricated inference.** The controller still runs every decision; the audit
  keeps proposal, execution, status and outcome distinct.
- **No engram, reward or nutrition** from the overridden proposal.
- **No neural input.** Nothing about exhaustion enters the encoder; the body gate
  is world state, read by presentation and persistence only.
- **No privileged labels.** The care panel strings are authored physiology text,
  not simulator-semantic affordance truth.

## 5. Profile versioning

`cozy-v2` is a versioned successor of `cozy-v1` and keeps v1's economics exactly
(`expense_scale = 0.25`). The only behavioural difference is the exhaustion gate.
This matters because a new default must not silently rewrite recorded behaviour:

| Profile | Fatigue rest | Energy exhaustion | Fresh family demo |
| --- | --- | --- | --- |
| `legacy` | no | no | historical saves only |
| `cozy-v1` | yes | no | historical saves only |
| `cozy-v2` | yes | yes | new fresh family demo |

Old saves, replays and checkpoints restore **their own recorded profile**; they are
never upgraded. `artifacts/care-demo-20261022/newborn-replay.json` still replays
twelve recorded legacy decisions byte-identically
(`test_historical_saves_restore_their_own_profile_and_replay_unchanged`).

## 6. Per-creature state and persistence

`is_exhausted` / `exhausted_ticks` are per-creature `CreatureState` fields, so two
creatures in one shared world hold independent exhaustion states. They are written
by the single-creature save path (`day_cycle`) and the population save path
(`physical` blocks), restored strictly, and validated before any live mutation:

- types are checked (`bool`, non-negative `int`), and an inactive body must carry
  zero ticks;
- an exhausted body must have a stopped motor and no route;
- exhaustion and rest are mutually exclusive;
- the counter cannot exceed world ticks;
- exhaustion is legal only under `cozy-v2`; `legacy`/`cozy-v1` saves reject it.

Reset clears both fields. Birth starts fresh. Archive keeps the creature's actual
state and restore returns it unchanged (identity and memories intact). Malformed
saves are rejected with the live world untouched (the test suite diffs the live
save bundle before and after each rejection).

## 7. Player-facing presentation

The care card shows one mutually exclusive state line — nesting ceremony,
**exhausted** (`exhausted — body stopped, recovering [N ticks]`), **recovering**
(the backend's authoritative release transition — the previous decision was
executed by the gate and this frame is not gated — never inferred from a low
energy number), resting (body reflex), sleeping, or the ordinary motor mode — plus
a warning line taken verbatim from the authoritative care view
(`Energy exhausted: the body cannot act and recovers slowly…` or, before the gate,
`Energy critically low: at 0% this Mochling will become exhausted…`).

![Actual client: exhausted care card](images/20261026-exhausted-card.png)

Actual Godot client against the authoritative backend, seed 42, selected newborn
`Zaemuzu (mochi-3)`: energy 0.1%, state `exhausted — body stopped, recovering`,
the recovery warning, `Care pace: relaxed · nonlethal exhaustion`, and the
hand-feed panel explaining that the hand must come within 1.5 m. In the same
snapshot the creature's proposal was `retreat -> mochi-1` while the executed
status was `physiological_exhaustion` with `source: physiology`.

![Actual client: rescued by hand-feeding](images/20261026-exhausted-rescued.png)

One hand-feed and one decision later: energy 40.0%,
`State: recovering from exhaustion (40%)`, warning cleared, `Hand-fed at 50.8s`,
and the body is acting again (`executed_status: success`,
`source: controller`). The release label is derived from the audited decision
history, not from the energy number: a merely low-energy actor that was never
exhausted keeps its ordinary motor label.

The warning line is plain player language and deliberately quotes **no numeric
rate**: the authored credit (`0.0030` per gated decision) is *gross*, before the
body pays its own basal metabolism and WAIT cost, so the true net gain is smaller
(`+0.00125` outside the nest, `+0.0015` inside it, further varied by expressed
physiology). Quoting the gross number to a player overstated the visible recovery
by roughly 2×. The machine-readable care row keeps the value under an explicit
`gross_recovery_energy_per_decision` key; the hand-feed panel surfaces the backend
hint (`Exhausted — hand-feed to help this Mochling recover`) together with the
offered food cue, and keeps its disabled reason (`Exhausted — move the hand within
1.5m to hand-feed`) when the hand is out of reach. The proposal/execution split was already present in the learning-plane
panel (`executed: WAIT (physiology)`); exhaustion now exercises it.

## 8. Measurements

Real CPU controller, frozen `mvp-0.11` bridge, seed 42, 2 Hz decision cadence
(`artifacts/energy-exhaustion-20261026/real-cpu-recovery-trace.json`):

- child born at tick 22; entered exhaustion at tick **154**; released at **360**.
- **206 gated decisions**, **82.4 simulated seconds** unassisted.
- proposals while gated: `approach`, `push`, `retreat` (three distinct verbs — the
  controller kept deciding and changing its mind).
- executed while gated: `wait` only, `source: physiology` only.
- engram writes while gated: **0**.
- energy strictly monotone increasing across every gated decision (net gain per
  decision measured at `+0.00122`, slightly below the nominal `+0.00125` because
  this newborn's own `metabolic_rate` allele is 1.05).

Release-time energy is **snapshotted at the release event**, never re-read later.
Two distinct quantities are recorded under distinct keys:

- `release_energy.gate_energy_before_release_action` = `0.251062` — what the gate
  saw on the pre-action body when it released;
- `release_energy.energy_after_release_action` = `0.249281` — what the body holds
  once that release decision executes;
- `energy_at_end_of_followup` = `0.092625` — the body's energy after the 400
  follow-up decisions, a different quantity under a different name. An earlier
  version of the harness read the live body after the follow-up loop and printed
  that value as "release energy"; the regression test now asserts the release
  snapshot cannot be overwritten by later trajectory changes and that the terminal
  value differs.

**Post-release behaviour, measured rather than assumed.** Continuing the same
trace for 400 decisions after the release (the row list in the artefact keeps every
transition-adjacent row plus every 5th row; the summary statistics use the full
window, and the harness regenerates the complete trace):

- re-entry into exhaustion after **61 decisions ≈ 24 simulated seconds**;
- **2 exhaustion episodes in those 400 decisions**;
- energy range over the window: `0.0` – `0.25106`.

So an **unassisted** starving creature does cycle: ~82 s gated, ~24 s active,
~82 s gated. That is the honest result, and it is not a property of the gate alone
— the frozen controller does not reliably eat (playability-audit Finding 2), so
nothing replenishes energy once the body can move again. The intended loop is the
player's care: one hand-feed restores energy to ~0.45, which is ~72 active
decisions (≈29 s) at ordinary costs, so feeding roughly every half minute keeps a
creature going. This is the same assistance cadence the cozy-v1 demo already
assumes (11 hand-feeds per 600 s).

Profile comparison, same zero-energy fixture
(`artifacts/energy-exhaustion-20261026/profile-comparison.json`):

- `legacy`: energy stays exactly 0.0, `source: controller` for all five decisions
  (the historical inert behaviour is preserved).
- `cozy-v1`: identical to legacy.
- `cozy-v2`: gated, `source: physiology`, energy rises every decision.

Real client playthrough (Godot 4.6.2 under Xvfb, llvmpipe) driven by an automated
caretaker probe (`artifacts/energy-exhaustion-20261026/harness/audit_exhaustion.gd`):
the newborn entered exhaustion 100 decisions after birth, the care card read
`State: exhausted — body stopped, recovering [1 tick]`, the feed panel was
disabled with the 1.5 m explanation, dragging a berry beside it enabled F6, and a
single hand-feed took energy from 0.1% to 40.0% and released the body on the next
decision. Transcript: `artifacts/energy-exhaustion-20261026/client-playthrough.txt`.

Godot presentation (`artifacts/energy-exhaustion-20261026/godot-before-after.txt`):
the new headless validator passes on the fix and fails on the pre-fix files in the
same Godot 4.6.2 environment (`(a) state line must say exhausted, got: State:
stopped`).

## 9. What is not implemented, and why

**Low-energy movement slowdown was deliberately skipped.** The request allowed
skipping it to avoid a locomotion rewrite. A partial-speed rule would have to
interact with the waypoint motor, the 0.4 s reactive policy and the recorded
replay fixtures (`artifacts/care-demo-20261022/newborn-replay.json` asserts exact
positions for legacy decisions). Instead the early warning threshold (0.15) plus
the full gate carry the whole player-facing signal. Finding 2 of the playability
audit (locomotion net-zero travel) remains open and is not addressed here.

## 10. Limitations

- Measured on one seed (42), one machine (CPU-only, llvmpipe/Xvfb where graphical),
  and one frozen checkpoint.
- 82.4 s is one sample of the recovery window; the arithmetic predicts 80 s outside
  the nest and 67 s inside it, but the in-nest path is only covered by unit tests,
  not by a real-controller trace.
- The "recovering" label is a narrow but real window: it appears exactly when a
  body has been released and sits below 0.25 energy (typically the one decision
  whose expense crossed back below the threshold). It is not a separate state.
- The client playthrough was driven by a scripted caretaker probe, not by a human
  with a mouse: it exercises the real input events and the real backend, but it
  does not measure whether a person finds the warning legible at a glance.
- No human ten-minute playtest, so whether the required care cadence feels
  acceptable over a longer session is not established. What IS established is the
  measured behaviour above: an ignored creature cycles between exhaustion and
  short active windows (2 episodes per 400 decisions), and recovery (82 s) is much
  longer than the active buffer (24 s), so an unassisted animal spends most of its
  time gated. The gate cannot fix that on its own — see the next section.

## 11. Recommended next investigation (not implemented)

**Find the cheapest change that stops the unassisted starvation cycle, without
touching the frozen controller's decisions.** The measured cycle above is driven
by the frozen policy not reliably reaching food, not by the gate. Three candidate
levers, in increasing cost: (a) raise the release threshold so the active buffer
is longer (also lengthens recovery proportionally — probably not decisive);
(b) continue a reduced authored recovery for a bounded stabilisation band after
release (a second body rule, more state, needs its own precedence and persistence);
(c) fix the real cause, locomotion efficiency (playability-audit Finding 2), which
needs training or a motor-commitment rule and would invalidate the recorded replay
fixtures. The decisive measurement is a multi-seed family demo recording episodes
per creature plus a human care session, before choosing any of them.

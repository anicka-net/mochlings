# Playability audit — 26 October 2026

Bounded engineering iteration on `anicka-net/mochlings`, base commit `645bec6`
("Add symbolic nesting, reversible creature collection and free camera").
CI at base: `CPU Test Suite` green on every push to `main` up to that commit
(run `39967125017`). Research fits, training and sweeps stayed paused.

The goal was to find what currently stops the existing systems from becoming an
understandable experience, and to fix exactly one tractable thing. Nothing here
changes the controller, weights, sensory encoder, action selector or physiology
parameters.

## 0. What was actually played, and what was not

Real, not imagined:

- Authoritative CPU backend (`python -m mochi.terrarium.cli --headless --offline
  --creatures 2 --family-demo --seed 42`) with the real `mvp-0.11` bridge and the
  frozen `qyxu1994/instanton-childes-heavy` ancestor, run twice: once driven over
  TCP through `PopulationSession`, and once as a real Godot 4.6 client under
  Xvfb at 1280x800 connected over TCP.
- The Godot session used real mouse clicks on the actual scene nodes (Pause, Step,
  Pair Mochlings, creature chips, Archive selected), real mouse movement/drag of
  the caretaker hand, real `F6` hand-feeding, real `F1`/`F2`/`F3`, real `Z`, real
  arrow keys. UI text was read from the live scene tree (`care_card`,
  `hand_feed_control`, `StatusLabel`, `InputTelemetryLabel`) on every step, so the
  numbers below are authoritative client state, not screenshots read by eye.
- Viewport PNGs were captured from the real GL context. Four are kept in
  `docs/images/` (below). The vision channel was unreachable while the audit was
  being done, so the findings in sections 1–3 were derived from the scene tree,
  the world state the client received, and the backend audit — not from looking at
  the frames. Later the same day native vision became available; re-examining the
  two retained frames confirmed the claims rather than contradicting them (see
  section 7 for exactly what the frames show and what remains unexamined).

- A single deterministic seed (42) and a single family launch. One seed is not a
  general result; where numbers appear below they describe that run.

Not established: human ten-minute playtest, other seeds, other machines, the
Godot client on a real desktop/GPU, and anything about subjective experience.

![Same paused family, after the player clicked Pause and Step](images/20261026-family-paused.png)
![Selected newborn with the care and lineage cards](images/20261026-child-selected.png)
![A dragged berry and a physical hand-feed (energy 54.8% -> 99.8%)](images/20261026-hand-feed.png)
![Camera panned with arrow keys after UI clicks — the fixed behaviour](images/20261026-camera-panned.png)

## 1. Three findings, ranked by impact on the player's experience

### Finding 1 — A creature can reach 0% energy and nothing changes

Reproduction (real backend, `harness/play_session.py`): fresh `--family-demo`
seed 42, pause, two steps, `pair_mochlings`, 22 steps, then 200 unassisted
decisions. The newborn `mochi-3` hit `energy 0.0` at decision 127 (t≈61 s
simulated) and stayed there for the remaining **73 decisions (29 simulated
seconds)**.

Observed: while at 0.0 energy it kept proposing and executing ordinary actions —
`approach`, `push`, `retreat`, `wait` — with the same step lengths and the same
motor behaviour as before. Nothing in the world responds. The only player-facing
cue is the care card reading `Energy: 0.0%`.

Why it matters: the entire caretaker loop (move food, hand-feed, watch it forage)
exists to keep creatures fed, and at the point where feeding matters most the game
says nothing and does nothing. The loop has no observable stakes and no feedback,
so a player has no way to tell whether care is working.

Layer: physiology + presentation. Grep of `mochi/terrarium/*.py` finds exactly two
energy comparisons — "already full" (`care.py:21`) and pairing eligibility
(`population.py:588`). There is no death, torpor, slowdown or warning path.
`PhysiologyEngine.step` clamps energy at 0 and continues.

Confidence: high for "nothing happens at 0 energy" (measured, one seed, code path
checked). Not established: whether anything *should* happen, or what.

### Finding 2 — Creatures walk a lot and often end up where they started

Reproduction: same run; positions recorded per decision in
`baseline/unattended-timeline.json`, waypoints and motor targets in
`baseline/approach-trace.json`.

Observed, measured over the 200 unassisted decisions:

| actor | path length / net displacement (ticks 0–19) | direction reversals while walking |
| --- | --- | --- |
| mochi-1 | 5.45 m walked, 2.88 m net (efficiency 0.53) | 35 of 113 walking decisions |
| mochi-2 | 1.60 m walked, 0.32 m net (efficiency 0.20) | 46 of 104 walking decisions |
| mochi-3 | 5.52 m walked, 0.88 m net (efficiency 0.16) | 58 of 102 walking decisions |

The mechanism is visible in the trace: a decision boundary is 0.4 s and the walk
covers ≈0.32 m, so a 3 m target needs ~10 consecutive decisions. When the reactive
policy alternates targets (e.g. `approach mochi-1` then `approach red_berry_10`,
which lie on opposite sides), the body re-plans from scratch each decision and the
two half-steps cancel. `approach-trace.json` reproduces nine consecutive decisions
oscillating between `x=5.98` and `x=6.287` with `status: success` and
`motor_mode: walking` throughout. Positive control in the same trace: when the
target stayed unchanged for three decisions (137–139), position advanced steadily
5.98 → 5.66 → 5.34.

Why it matters: the creature looks stuck or broken. The world reports `success`,
the walk animation plays, and the berry 3 m away is never reached — with no
explanation the player can act on.

Layer: neural target selection (a memoryless 2.5 Hz reactive policy) interacting
with the motor/physics cadence. Not a physics bug: `find_path` returns the correct
route, and the creature genuinely decides to reverse.

Confidence: high on the measurement (positions and statuses are authoritative).
Medium on the mechanism: the two-decision 2-cycle is established *for this trace*;
I did not characterise how common it is across seeds.

### Finding 3 — Arrow-key camera panning silently dies after any UI click

Reproduction (real Godot client, `harness/audit_focus.gd`): connect, press
`KEY_RIGHT` → camera pans (mode `manual`, scroll 0 → 39 px). Then click Pause
(a real mouse click), press `KEY_RIGHT` → camera does not move and keyboard focus
jumps `BtnPlayPause → BtnStep`. Click Step, press `KEY_RIGHT` → focus jumps
`BtnStep → BtnSpeed1`, camera still at 39 px. `gui_release_focus()` then makes
arrows work again.

Observed: after the player clicks any button, arrow keys perform Godot UI focus
navigation instead of camera panning. The documented control (Help panel and
`docs/playable_terrarium.md`: "Middle Mouse Drag / Arrows: Pan camera freely")
appears broken, with no feedback. Middle-mouse drag and `Z` still work; `Space`
still works (verified separately, `evidence/keyboard-probe.txt`).

Why it matters: the habitat is 36 m wide and the camera follows one creature.
Every player clicks Pause/Step/a creature chip within the first minute, after
which the documented pan silently stops working and the player cannot tell
whether the game ignored them or the control does not exist.

Layer: client UI (input routing). `BaseButton` grabs keyboard focus on click, and
Godot's GUI pass consumes `ui_left`/`ui_right`/`ui_up`/`ui_down` for focus
navigation *before* `_unhandled_input` runs, so `terrarium_view.gd`'s arrow branch
was never reached.

Confidence: high. Reproduced through the real input pipeline (`Input.parse_input_event`)
in the live client, and separately in the headless validator.

Note on preservation: the project deliberately keeps controls keyboard-focusable
(`creature_selector_tests.gd` asserts `focus_mode == FOCUS_ALL`), so the fix must
not remove focus. That is why the chosen fix routes arrow keys to the camera
before the GUI pass instead of stripping focus.

## 2. Chosen issue and why

Chosen: **Finding 3**, the arrow-key pan.

Findings 1 and 2 rank higher on player impact, but neither fits "a small,
well-understood change" in this iteration:

- Finding 1 needs a design decision Anna owns — should zero energy be death,
  torpor, a visible state, or nothing at all? Choosing one silently would be an
  unauthorised design change to an intentionally cozy game.
- Finding 2 needs either a trained/committed policy (out of scope) or a motor
  "commitment" rule that makes the body execute a *different* target than the
  proposed one, or otherwise changes physics trajectories. That would invalidate
  committed replay fixtures (`artifacts/care-demo-20261022/newborn-replay.json`,
  asserted in `tests/terrarium/test_care_rest.py`) and needs its own protocol,
  audit metadata and review. It is documented, not attempted.

Finding 3 is isolated to the client, touches no neural, physiological or physics
code, and restores a documented control that fails in the state every player
reaches within seconds. It is the highest-impact issue that is safe to fix here.

## 3. Baseline evidence

Recorded before any change (see `evidence/camera-before.txt`):

```
before any click:            camera_mode=follow scroll=(0,418)   focus=none
after RIGHT (no click yet):  camera_mode=manual scroll=(39,418)   focus=none
after clicking Pause:        camera_mode=manual scroll=(39,418)   focus=BtnPlayPause
after RIGHT (Pause clicked): camera_mode=manual scroll=(39,418)   focus=BtnStep      <- no pan
after clicking Step:         camera_mode=manual scroll=(39,418)   focus=BtnStep
after RIGHT (Step clicked):  camera_mode=manual scroll=(39,418)   focus=BtnSpeed1    <- no pan
after RIGHT with focus released: camera_mode=manual scroll=(79,418) focus=none
```

Acceptance criterion, stated before changing anything: *with keyboard focus held
by a toolbar button or creature chip, a real `KEY_RIGHT` delivered through the
normal input pipeline must pan the camera (target scroll increases by one pan
step, camera enters `manual`), must not move UI focus, and arrow keys must still
be unavailable to the camera while a `LineEdit` holds focus.*

## 4. Implemented fix

`terrarium/scripts/terrarium_view.gd`:

- Arrow handling moved into a shared `_apply_arrow_pan(event) -> bool` helper that
  returns whether the camera actually moved.
- New `_input()` calls it **before** the GUI focus-navigation pass and marks the
  event handled when it pans.
- The existing `_unhandled_input()` arrow branch now calls the same helper, so the
  previous direct-call test still exercises the same rule and no behaviour is
  duplicated.
- The guards are unchanged: no panning while dragging/grabbing/touching, and no
  panning while `LineEdit`/`TextEdit` holds focus (so the caret keeps its arrows).
- `Z`, `F4`, mouse drag, middle-drag and every world interaction path are
  untouched.

`terrarium/scripts/family_camera_tests.gd`: new Test 5 drives the real pipeline —
`grab_focus()` on `BtnStep`, then `Input.parse_input_event(KEY_RIGHT)` — and
asserts the camera pans, UI focus does not move, and a focused `LineEdit` still
blocks panning. Test 4 (which calls `_unhandled_input` directly) is kept
unchanged; that direct call is exactly why the bug was invisible to it.

**Follow-up from review (held keys).** The first version of the helper ignored
key-repeat events (`event.echo`). That left a real hole: the initial press was
consumed by the camera, but the repeats fell through to Godot's GUI focus
navigation, so holding an arrow after clicking a button could still walk the
focus across the toolbar. Echoes now take the same path as presses — they keep
panning and are consumed — and Test 5 asserts it (a press followed by an
`echo = true` event must both pan and leave focus alone).

## 5. Before/after, measured in the real client

Same probe, same seed, same machine; `evidence/camera-before.txt` vs
`evidence/camera-after.txt`:

| step | before | after |
| --- | --- | --- |
| RIGHT with no click | pan 0 → 39 px | pan 0 → 39 px |
| click Pause, then RIGHT | no pan (39 px), focus jumped to BtnStep | pan 39 → 79 px, focus stays BtnPlayPause |
| click Step, then RIGHT | no pan (39 px), focus jumped to BtnSpeed1 | pan 79 → 119 px, focus stays BtnStep |
| `Z` with a button focused | works | works |

The full caretaker session (`harness/audit_play2.gd`, `evidence/interaction-session-after-fix.txt`)
ends with keyboard focus held by a toolbar/selector button (a real click happened
earlier in the session) and reports:

```
[camera] before arrows: mode=follow scroll_x=0.0 focus=@Button@36
[camera] after two right pans: mode=manual scroll_x=79.9 (moved 79.9 px) focus=@Button@36
[camera] PASS: arrow keys panned the camera after UI clicks
```

The before-fix session of the same script (`evidence/interaction-session.txt`)
printed `Cam: follow (scroll: 45, 418)` unchanged after the same two arrow presses,
with no error and no feedback — the player-facing failure. (This transcript was
restored from the original run after review pointed out that the file previously
committed under that name was an after-fix focus probe; that probe is now
`evidence/focus-probe-after-fix.txt`.)

That same session also verified, after the review fixes, the adjacent behaviours
it had only claimed before:

```
[archive] dialog opened: title='Archive Mochling' ok='Archive safely' text='Archive Zaemuzu?
[save] ack ok: saved_path=saves/population_seed42.json resolved=/tmp/mochi-audit-play-*/saves/population_seed42.json status=ok
```

Nothing else changed in that session: hand-feeding still consumed one berry
(`Hand-fed at 16.8s`, energy 54.8% → 99.8%, hunger 75.2% → 7.7%), pairing,
ceremony, birth, child selection and the science/memory/learning panels all
behaved as before. No file under the repository's `saves/` changed during any
harness run (`saves/population_seed42.json` kept its pre-run mtime).

## 6. Tests executed

- Full local suite on the change: **679 passed, 4 pre-existing xfailed** in
  191.54 s, and again **679 passed, 4 xfailed** in 180.99 s after the review fixes
  (`evidence/full-suite.txt`) — the same counts recorded for base `645bec6` in
  `docs/DEMO-FAMILY-PLAY-20261023.md`, so no test was added to or removed from
  the count and nothing was skipped or weakened.
- `tests/terrarium/test_learning_plane_ui.py::test_pairing_visuals_and_free_camera_headless_validator`
  (headless Godot validator, now including Test 5) — passes
  (`evidence/validator-after-fixes.txt`).
- Negative control, reproduced (`evidence/regression-negative-control-echo.txt`):
  the same validator run against `HEAD:terrarium/scripts/terrarium_view.gd`
  **exits 1** with
  `[FAIL] Held-arrow echo must keep panning the camera (was 240.0, got 240.0)`,
  while Test 4 still passes. The new assertions therefore fail before the fix and
  pass after it.
- Negative control, **not** reproduced — stated plainly: the earlier run
  recorded in `evidence/regression-negative-control.txt` failed the *press*
  assertion (`was 200.0, got 200.0`) against the same pre-fix file. Re-running the
  same committed test against the same pre-fix file later (`--headless` **and**
  Xvfb) does **not** reproduce that: in this environment Godot's GUI arrow-key
  focus navigation does not consume the event, so the press reaches
  `_unhandled_input` and the camera pans even without the fix. I could not
  establish what differed. Consequences recorded honestly: the press assertion
  is not a reliable regression gate here; the echo assertion is, and it is the
  gate that CI exercises. The load-bearing before/after evidence for the press
  case is the live Xvfb client transcripts (`camera-before.txt` /
  `camera-after.txt`), not the headless validator.
- CI on PR #19 after the review fixes (`CPU Test Suite`, run
  [40244595912](https://github.com/anicka-net/mochlings/actions/runs/40244595912),
  commit `e31e6b4`): **Python CPU tests** — 659 passed, 20 skipped, 4 xfailed in
  99.53 s; **Godot terrarium tests** (4.6.3-stable) — 28 passed in 128.46 s. Both
  green. The same two jobs were also green on the first push (run 40235472243).
- Copilot code review on PR #19 returned five findings; all were fixed and are
  mapped to their resolutions in section 9 and in the PR discussion.
- Unrelated-behaviour check: the client fix mutates only local camera variables
  and marks arrow events handled; it sends no protocol command. The existing
  validator still asserts that manual panning emits zero world interaction
  commands, and the real caretaker session after the fix produced the same
  feeding, pairing, birth and panel behaviour as the before-fix session.

## 7. Remaining limitations

- The fix was verified only on this machine (Linux, Godot 4.6.2, llvmpipe under
  Xvfb). It uses only Godot's documented input ordering, so the mechanism should
  be platform-independent, but that is not measured.
- Arrow keys now always belong to the camera unless a text field holds focus.
  Keyboard users who relied on arrow keys to move focus *between* buttons lose
  that; `Tab` (`ui_focus_next`) still moves focus, and every control keeps
  `focus_mode` as before. The project's stated preference (arrows = camera) is
  what this enforces.
- Findings 1 and 2 remain unfixed and are documented above with their evidence.
- No human playtest was performed.
- I did not interpret any frame visually while doing the audit: the vision channel
  was unreachable for the whole working session. Later in the same day native
  vision became available in this harness, and re-examining the retained frames
  (`docs/images/20261026-family-paused.png`, `20261026-camera-panned.png`)
  confirmed the transcript-derived UI claims rather than contradicting them: the
  paused frame really does show "Mochlings ready to pair" with both founders
  beside the nest, the panned frame shows the manual-camera title
  ("Free camera · Z to follow") with the care card reading `Hand-fed at 16.8s`
  next to a greyed `Hand-fed (F6)` button, and the child's card reads
  `Age: 0.0s` at sim 17.1 s although it was born at 16.8 s — which is correct,
  not a bug: a newborn is appended after the age-advance loop, so its first
  increment lands on the next boundary. Frames that were deleted at the time
  could not be re-examined.
- The headless validator's press assertion does not reproduce the pre-fix failure
  in this environment (see section 6); its echo assertion does.

## 8. Recommended next investigation (not implemented)

**Give zero energy a consequence the player can see.** The cheapest decisive test
is a bounded design probe, not code: run the same 200-decision family scenario and
compare one authored rule against the baseline — e.g. at `energy == 0` the body
executes a typed `wait` with `source: physiology` for a bounded interval (mirroring
the existing cozy-v1 rest gate, which already has audited override, versioned
profile and legacy preservation), or nothing at all. The measurable acceptance
questions: does a player now see a difference between a fed and a starving
creature; does the change alter any committed replay under a legacy profile; and
does assisted care stay at the current cozy-v1 pacing. That needs Anna's decision
about what zero energy *means* before any code is written.

A second, separate candidate: measure Finding 2 across ≥10 seeds and both
habitats to find out whether two-decision target cycles are rare or systematic,
before considering any motor commitment rule.

## 9. Review findings and what each one changed

Copilot code review on PR #19 returned five substantive findings. All five were
verified against the code and fixed; none was dismissed.

| # | finding | severity | resolution |
| --- | --- | --- | --- |
| 1 | `harness/run_play.py` ran the backend in the real checkout, so the probe's `Ctrl+S` could overwrite the caretaker's own `saves/population_seed42.json` | high | The backend now runs with `cwd` set to the harness temp workspace. Verified: `saves/*.json` mtimes are unchanged across harness runs, and the save acknowledgement resolves inside the temp workspace (`/tmp/mochi-audit-play-*/saves/population_seed42.json`). |
| 2 | The archive probe searched the care card, which only has Rename, so the interaction was skipped while the transcript still claimed it happened | medium | The probe now resolves `CollectionControl` and matches its `Archive selected` button exactly (a loose match found the confirmation dialog's hidden `Archive safely` button), asserts the `ConfirmationDialog` is open and captures it, then cancels it so the child is not actually archived. |
| 3 | A failed camera check only printed a message and the scene still reached `quit(0)`, so the documented reproduction reported success while the regression was present | medium | The camera check now calls `_fail()` and returns, so a failure produces a nonzero exit. Confirmed by the earlier failing runs (exit 1) and the now-passing run (exit 0). |
| 4 | The `Ctrl+S` probe checked `res://saves/terrarium_manual.json`, an unrelated file in the copied client, so it printed `false` even when the save worked | medium | The probe now captures the `player_ack` carrying `saved_path`, resolves it against the backend cwd (the ack path is relative to the backend, which is itself a small real finding worth noting), and asserts the file exists. |
| 5 | Arrow key repeats (`echo = true`) returned early, so holding an arrow after a click still leaked key-repeat into Godot's GUI focus navigation | medium | Echoes now pan and are consumed like presses, and Test 5 asserts a press followed by an echo keeps both the camera and the focus. Reproducible negative control: pre-fix code fails the echo assertion (exit 1). |

Two of these (2 and 4) were cases of the report claiming more than the harness had
actually exercised. The claims were not defended; the harness was made to do what
the report said it did, and the report now quotes the real output.

## 10. Second review pass and what it changed

A second Copilot review marked all five previous findings resolved and raised two
things that had been missed in code that had not changed.

| # | finding | resolution |
| --- | --- | --- |
| 1 | `_capture()` calls `_fail()`, which requests `quit(1)`, but the run continues and its final `quit(0)` could replace the failure exit code, so a missing screenshot could still be reported as success | The probes now carry a `_failed` flag; `_fail()` sets it, and every normal end of run uses `quit(1 if _failed else 0)`. Verified by pointing `MOCHI_AUDIT_OUT` at a shots directory that cannot be written: the run prints `[AUDIT FAIL] save failed ...` and exits 1. Instrumented control on the previous code shows why this was defensive rather than a reproduced bug: after `quit(1)` the awaited run never reaches the final `quit(0)` in Godot 4.6.2, so the old code already exited 1. The flag removes the reliance on that ordering rather than depending on it. |
| 2 | The report quoted `Cam: follow (scroll: 45, 418)` from `evidence/interaction-session.txt`, but the file committed under that name was an after-fix focus probe showing successful post-click panning, so the full-session before/after comparison was unsupported | Real, and my mistake. The original pre-fix transcript was still on disk from the pre-fix run and has been restored as `evidence/interaction-session.txt`; it contains the quoted unchanged camera line, plus `[save] exists=false` and the archive search that only found `@Button@11:Rename` in the care card — the two harness defects the first review caught, visible in the same pre-fix run. The mislabeled file is now `evidence/focus-probe-after-fix.txt`, and the report says so. |

Both changes are in the harness and the report only; no product code moved in this
pass. The client fix and its regression test are unchanged from `e31e6b4`.

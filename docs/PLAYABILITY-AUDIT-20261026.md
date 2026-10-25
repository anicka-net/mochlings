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
  `docs/images/` (below). The local vision channel (gemma on pondermatic) was
  unreachable for the whole session, so **no frame was interpreted visually**;
  every claim in this report comes from the scene tree, the world state the client
  received, or the backend audit. The frames are evidence that the scene rendered
  and that the camera moved, not a source of findings.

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
ends with focus on the creature chip `Btn_mochi-3` (a real click happened earlier
in the session) and reports:

```
[camera] before arrows: mode=follow scroll_x=41.4 focus=Btn_mochi-3
[camera] after two right pans: mode=manual scroll_x=121.3 (moved 79.9 px) focus=Btn_mochi-3
[camera] PASS: arrow keys panned the camera after UI clicks
```

The before-fix session of the same script (`evidence/interaction-session.txt`)
printed `Cam: follow (scroll: 45, 418)` unchanged after the same two arrow presses,
with no error and no feedback — the player-facing failure.

Nothing else changed in that session: hand-feeding still consumed one berry
(`Hand-fed at 16.8s`, energy 54.8% → 99.8%, hunger 75.2% → 7.7%), pairing,
ceremony, birth, child selection, archive dialog and the science/memory/learning
panels all behaved as before.

## 6. Tests executed

- Full local suite on the change: **679 passed, 4 pre-existing xfailed** in
  191.54 s (`evidence/full-suite.txt`) — the same counts recorded for base
  `645bec6` in `docs/DEMO-FAMILY-PLAY-20261023.md`, so no test was added to or
  removed from the count and nothing was skipped or weakened.
- `tests/terrarium/test_learning_plane_ui.py::test_pairing_visuals_and_free_camera_headless_validator`
  (headless Godot validator, now including Test 5) — passes.
- Negative control (`evidence/regression-negative-control.txt`): the same
  validator run against `HEAD:terrarium/scripts/terrarium_view.gd` exits 1 with
  `[FAIL] Right arrow must pan the camera after a toolbar click left focus on the
  button (was 200.0, got 200.0)`, while Test 4 still passes. The new test
  therefore fails before the fix and passes after it, and the old test could not
  have caught this because it calls `_unhandled_input` directly.
- CI: see the pull request for the `CPU Test Suite` runs (`Python CPU tests` and
  `Godot terrarium tests`).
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
- No human playtest was performed, and the visual channel was unavailable, so no
  claim is made about how the frames *look*.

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

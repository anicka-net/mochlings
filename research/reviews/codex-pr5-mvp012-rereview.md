# Independent re-review of Gemini's PR #5 repairs

Reviewer: Codex

Date: 2026-10-09

Review target: PR #5 — MVP-0.12: layered playable habitat

Previous reviewed head: `8e7189f06fa9c1b93233ced8a126f7f7ad602607`

Reviewed head: `7f8d6dfebb429fbc66461be64d84252253faf91b`

Branch: `feat/mvp-0.12-layered-habitat`

Scope: the complete repair commit, the nine findings in the
[original review](codex-pr5-mvp012-review.md), independently repeated
reproductions, and additional motor/persistence edge checks. Local and remote
heads matched after fetching; GitHub showed PR #5 open and unmerged at this
head at the end of the pass.

## Executive verdict

**REQUEST CHANGES** — Critical 0 / High 0 / Medium 2 / Low 1 / Nit 0.

The two High defects are repaired in their original reproductions. Junction
movement is bounded, and saving/loading into another active route now
preserves continuation. Old flat saves migrate correctly; retreat moves away
on the tested incline; disconnect settles held objects; the original flat
PUSH/mote transitions are restored; and the original shortest-path detour is
fixed. The repair adds useful executed regressions rather than merely
rewording claims.

Remaining work is localized: current-format save preflight still accepts or
silently discards malformed new state, and the planner's rounded state keys
can make a reachable target appear unreachable. The repaired physics topology
also differs from the unchanged rendering geometry. Independent execution
produced **295 passed, 4 historical strict xfails**, with a passing ten-test
Godot run. Those results do not cover the remaining edge failures.

## Findings

### 1. Current-format save preflight accepts malformed route/schema state

Severity: Medium

Area: Persistence integrity and explicit schema handling

File(s): [persistence.py:309](../../mochi/terrarium/persistence.py#L309),
[persistence.py:348](../../mochi/terrarium/persistence.py#L348).

Evidence: Successful ordinary replay is fixed, but malformed route fields
either fall back to an empty route or are accepted without checking finite
coordinates and whether waypoints lie on their named surfaces. The decoder
does not raise when its local `valid` flag becomes false. Missing profile
and route fields are also accepted in format `1.3`, although these are newly
written required state for the current schema.

I created a valid save using the actual verified MVP-0.11 session, changed
one route field at a time, then loaded each file through public session
dispatch. Brain identity was unchanged and verified in all cases:

| Change to valid format-1.3 save | Observed result |
| :--- | :--- |
| First surface ID changed to `missing_surface` | `ok`; route silently cleared |
| Route index changed to 999 | `ok`; route silently cleared |
| First `surf_nest` waypoint changed to `(4.5,0.5)` | `ok`; off-surface waypoint restored |
| First x coordinate changed to JSON string `"Infinity"` | `ok`; nonfinite coordinate restored |
| `current_waypoints` removed | `ok`; route silently cleared |

The Infinity input is a string inside ordinary JSON; Python's `float()`
conversion accepts it. This finding does not depend on nonstandard JSON
Infinity syntax in the input file.

Separately, removing `habitat_profile` from a newly generated **format-1.3**
layered save was accepted as the legacy flat migration: profile became
`flat_debug`, bounds remained 36×14, and topology became `None`. The legacy
absence rule is applied regardless of the declared format version.

Why it matters: Loading current-schema state can change the route or physical
profile while acknowledging success as an exact continuation. Malformed
coordinates can enter authoritative motor state. Atomic staging remains
useful, but it only protects the caller when invalid data actually raises.

Recommended fix: Make migration explicit by version. Permit missing new
fields only in supported legacy cases; require them for format 1.3. Validate
route structure, surface references, finite coordinates, surface membership,
and index bounds before committing staged state. Reject malformed present
routes instead of replacing them silently. Add public-load negative tests
asserting loud failure and unchanged habitat, memory, brain context/selector,
and RNG state. Preserve the now-passing valid moving continuation and actual
format-1.2 migration tests.

### 2. Rounded planner state keys merge the goal with its entry junction

Severity: Medium

Area: Reachability and shortest-path search

File(s): [topology.py:219](../../mochi/terrarium/topology.py#L219),
[topology.py:224](../../mochi/terrarium/topology.py#L224).

Evidence: The new arrival-state search fixes the original detour, but visited
keys round positions to three decimals, while the goal test requires a
distance below `1e-4`. A terminal target near an entry junction can therefore
have the same visited key as that junction without satisfying the goal test.
Its queued target state is skipped before the goal is checked.

Independent reproduction on the canonical topology:

```text
start: (3.0, 12.2), surface surf_nest
target: (6.0002, 12.20006), surface ramp_nest_main
find_path: []
APPROACH validation: success
motor mode after proposal/one physics step: stopped
position after step: (3.0, 12.2)
```

The target lies exactly on the ramp, just beyond its `(6,12.2)` junction,
and is about 3 m from the creature. It is reachable by walking to that
junction and slightly along the ramp. This is a precision-boundary case;
the ordinary route samples and the original alternative-route case pass.

Why it matters: A valid floating-point target in the connected habitat can
cause an accepted approach to stop immediately. It is not merely a tiny
distance error: the whole path is discarded.

Recommended fix: Give the terminal goal a distinct search-node identity
and use stable junction/arrival identities rather than quantizing the goal
into the visited junction state. Ensure reachability/goal tolerances agree.
Add near-junction cases on both sides and around the chosen precision
boundaries, retaining the independent alternative-route cost check. Do not
work around this by restricting otherwise valid world coordinates.

### 3. The visualizer still draws the pre-repair ledges and omits the new transition ramps

Severity: Low

Area: Physical/visual consistency

File(s): [terrarium_view.gd:611](../../terrarium/scripts/terrarium_view.gd#L611),
[topology.py:364](../../mochi/terrarium/topology.py#L364).

Evidence: The repair shortens physical `surf_nest` to x=1–6, moves the start
of `surf_alcove` to x=26, and shortens `surf_nursery` to x=2–12. It adds
`ramp_nest_main`, `ramp_main_alcove` and `ramp_nursery_bridge` to bridge the
height differences. The unchanged Godot renderer still draws nest x=1–7,
alcove x=25–35 and nursery x=2–13, and draws only the four original
inter-level ramps. `topology_data` is received but not used in drawing.

For example, authoritative support at x=6.5 is now y=12.35, while the
displayed nest ledge remains y=12.2. At x=12.5 the physical nursery/bridge
transition is y=7.8, while the displayed nursery remains y=8.0.

Why it matters: The repaired continuous paths are not the surfaces the player
sees. Dropped objects and creature traversal can appear embedded in or above
the displayed ledges. This is a presentation defect, not a recurrence of the
large physics jumps.

Recommended fix: Render the revised ledge extents and all three small
transition ramps. Prefer deriving segment coordinates from the already
received authoritative topology while retaining the existing visual styles,
or at least update the duplicate constants together and test their parity.

## Closure of the previous findings

| Original finding | Status and independent evidence |
| :--- | :--- |
| 1. Junction budget and telemetry | Original defect closed. Repeated validated approach maximum was approximately 0.04 m. All 182 directed pairs among the 14 current surfaces arrived within contact, stayed on valid surfaces, and respected the 50 ms movement budget; maximum displacement was 0.04000000000001749 m, consistent with floating-point precision. |
| 2. Missing/stale saved route | Ordinary continuation closed. Repeated public save/load with two validated target routes matched uninterrupted motion exactly on the next step: `(6.517226194,12.355167858)`, a 0.04 m movement. Fresh and reused mid-route habitats also matched the original next ten steps. Required malformed-state preflight remains finding 1. |
| 3. Old-save profile inheritance | Original defect closed. Actual base-implementation format-1.2 output loaded through current public dispatch as `flat_debug`, 16×12, with no topology. Current-format missing-field handling remains finding 1. |
| 4. Retreat toward target | Closed in the original case. Target distance increased from 1.820027472 to 1.837939960 m. Ramp displacement was 0.04 m, with reported speed approximately 0.8 m/s. |
| 5. Disconnect drop | Closed in the cleanup reproduction. Held herb at `(22,2)` settled to `(22,3.5)` and cleared its holder; support distance became zero. Existing owner-disconnect routing to this cleanup is unchanged. |
| 6. Flat-profile drift | Closed for the demonstrated transitions. Actual base and repaired flat PUSH both displaced the star 0.8 m. The repeated 3,000-step mote comparison found no position divergence. |
| 7. Incorrect shortest route | Original detour closed. The same start/target now chooses the nursery/center-ramp route, with cost 32.463874139 m matching independent enumeration. This differs slightly from the old optimal cost because new transition geometry was added. A new precision edge remains finding 2. |
| 8. Pointer/route coverage | Substantially improved. Viewport assertions are present; test 4 points at a visible herb; test 10 points at the rock under scroll and receives backend confirmation. Independent motor checks cover complete directed routes. Camera travel is still forced locally, and scrolled drag/drop/touch remain unmeasured; describe this as component camera testing plus protocol interaction, not an authoritative creature/camera traversal demonstration. |
| 9. Wrong topology specification | Documentation tables now distinguish zone bounds and actual physical surfaces, use the implemented IDs, and describe telemetry separately from neural inputs. The new renderer mismatch is finding 3. |

The original review is preserved unchanged in the repair commit. No neural
architecture, bridge weights, training, deserialization path, checkpoint
catalogue or publication changed in this repair. The real session again loaded
the trusted MVP-0.11 digest through the production loader.

## Executed validation and scientific limits

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
295 passed, 4 xfailed in 49.47s

HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
exit 0; framing checks and all ten in-engine playtests passed
```

No pytest warnings or skipped tests. The four xfails remain the strict
historical MVP-0.7a failures. The Godot software-display V-Sync warning is
environmental. The scrolled rock was tested at screen `(815.884,662)`, inside
the 1280×800 viewport, and the backend confirmed its pointing state.

The complete original reproduction scripts were repeated with only the
expected `topology=None` reporting case adapted for successful migration.
Additional checks exercised 182 directed physical routes, the goal/junction
precision case and malformed current-format saves. No training, full
historical benchmark rerun, or new wall-clock cadence benchmark was performed.
Motor matrix tests isolate geometry with direct motor targets; they do not
establish new learned navigation or end-to-end policy generalization.

The milestone/PR still quote the initial 289-test count and the old
off-screen-rock transcript. Preserve those as labeled historical evidence,
then append the repaired head's actual results and identify the locally
forced camera condition. Topology's exclusion from neural observation remains
sound; it does not imply that debug topology is excluded from IPC. There is
no new speech training or support for a grounded-speech claim.

## Remaining merge gate and handoff

1. Reject malformed/incomplete current-format route/profile state before
   committing any live mutation; test all reproduced cases and rollback.
2. Fix the terminal-goal/junction key collision and retain correct ordinary
   shortest-path behavior and bounded movement.
3. Align the rendered transition geometry with authoritative surfaces and
   update the validation record with correctly scoped results.
4. Run the focused negative/precision/parity checks plus the full CPU/Godot
   suite on the repaired head, then obtain independent re-review.

These are localized integrity/presentation repairs; they require no new
features, training, dependencies or HF publication. This report is left
uncommitted. No code, tests, checkpoint, historical review or tracked results
were changed. Nothing was pushed, published or merged. PR #5 remains open and
unmerged at the reviewed head.

Ephemeral execution evidence: `/tmp/mochi-pr5-rereview-{pytest,godot,repros,public-repros,path-repro,edge-repros}.log`,
`/tmp/mochi_pr5_rereview_{repros,public_repros,edge_repros}.py`, and
`/tmp/mochi-final-playtest-mq_r4r1d/`. The independent path oracle is
`/tmp/mochi_pr5_review_path_repro.py`; its current-head output is in the
rereview path log. Decisive inputs/results are recorded above for continuity.

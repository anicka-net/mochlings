# Independent review of Gemini's PR #5

Reviewer: Codex

Date: 2026-10-08

Review target: PR #5 — MVP-0.12: layered playable habitat

Reviewed head: `8e7189f06fa9c1b93233ced8a126f7f7ad602607`

Base: `ed101653d8536e96c7f2c36417e8377ca30f5199` (`main`)

Branch: `feat/mvp-0.12-layered-habitat`

## Executive verdict

**REQUEST CHANGES** — Critical 0 / High 2 / Medium 6 / Low 1 / Nit 0.

The architectural separation is broadly sound: a frozen verified bridge
selects typed actions, Python owns surface routing, and topology metadata
does not enter the neural observation/encoder path. The named-checkpoint
revision fix is correct. Independent execution reproduced **289 passed,
4 historical strict xfails**, and all ten Godot playtests passed.

Those totals do not establish the new motor and persistence invariants.
Targeted reproductions found nearly half-meter junction jumps in individual
50 ms integrations, false velocity telemetry, and multi-meter jumps after
loading into a habitat with an existing route. An actual old-format save
loads successfully into mixed flat/layered geometry. Additional defects
affect retreat direction, disconnect drops, preservation of the flat research
profile, and shortest-path selection. The pointer validator includes an
off-screen synthetic click and never exercises pointer interaction after
scrolling. These failures require repair before merging the new default.

## Findings

### 1. Surface junctions bypass the movement budget and hide the jump in velocity telemetry

Severity: High

Area: Authoritative physics and motor telemetry

File(s): [habitat.py:717](../../mochi/terrarium/habitat.py#L717),
[habitat.py:777](../../mochi/terrarium/habitat.py#L777),
[topology.py:463](../../mochi/terrarium/topology.py#L463).

Evidence: At `walk_speed=0.8` and `dt=0.05`, displacement should be at most
0.04 m. The junction test advances up to 0.35 m early and assigns
`creature_pos` to the next surface before spending the normal movement
budget. Velocity is then calculated from this already-snapped position,
omitting the jump. Some junction coordinates are on neither adjoining
surface: `(7,12.35)` connects y=12.2 and y=12.5; `(13,7.8)` connects y=8 and
y=7.6.

A validated `APPROACH green_herb` from the default nest produced a
**0.446807819 m** integration from `(6.708884873,12.2)` to `(7.04,12.5)` while
reporting 0.8 m/s. A separately isolated complete ascent to the red berry
produced six over-budget junction steps, with a maximum **0.496926744 m**.
The ascent eventually arrived after 915 integrations; it was not continuous
at the stated speed. `RETREAT` also budgets horizontal x movement rather
than arclength: one ramp integration moved **0.053814496 m**, reporting
1.076289924 m/s at a configured 0.8 m/s.

Why it matters: Fixed dt alone does not prevent teleportation. The new
default violates its main locomotion claim, and the telemetry understates
the actual velocity at junctions. This can affect contact events, perception
and animation as well as appearance.

Recommended fix: Make adjoining geometry physically continuous or represent
the transition as an explicit traversable segment. Spend one arclength budget
across segments, including junction traversal; never snap a moving creature
outside that budget. Normalize retreat motion along the surface as well.
Calculate velocity from the position at the beginning of the entire physics
step. Test every junction in both directions against displacement and
velocity consistency at the actual integration level.

### 2. Saves omit route state and reuse the destination's stale route

Severity: High

Area: Exact continuation and live-state restoration

File(s): [persistence.py:123](../../mochi/terrarium/persistence.py#L123),
[persistence.py:323](../../mochi/terrarium/persistence.py#L323),
[habitat.py:706](../../mochi/terrarium/habitat.py#L706).

Evidence: `current_waypoints` and `current_waypoint_idx` are new authoritative
motor state, but are neither saved nor restored. Staging deep-copies the
destination habitat, so its old route survives the load. Physics uses that
route without checking whether it belongs to the restored target.

With the actual verified MVP-0.11 brain and public `save_world`/`load_world`
dispatch, both commands acknowledged `ok`. A reproduction using two
validated approaches saved the green-herb walk after 50 integrations, then
loaded it after the destination had advanced 300 integrations toward the
blue star. On the next 50 ms step:

```text
restored position: (6.483617265, 12.2)
uninterrupted continuation: (6.522029472, 12.2)
loaded continuation: (11.5, 8.0)
jump: 6.542483912 m
```

Another mid-ascent save restored onto a route for a different target jumped
8.723540754 m. In that case a fresh destination with an empty route
replanned and matched the next ten uninterrupted steps; the failure is
specifically demonstrated for reused destinations, which the Load button
normally operates on. These are motor/persistence isolation tests, not claims
about autonomous neural navigation performance.

Why it matters: Matching brain identity does not make continuation exact when
new authoritative state is missing. Loading can execute another task's route
and project the creature several meters away.

Recommended fix: Save and preflight the route and index against the restored
profile/topology, then replace destination route state atomically. If routes
are deliberately reconstructed instead, define a deterministic reconstruction
contract that also preserves uninterrupted continuation; always discard the
destination's route. Add moving-save tests for fresh and reused sessions,
including a destination walking toward another target and a profile change.

### 3. Existing format-1.2 saves inherit the new destination profile

Severity: Medium

Area: Save compatibility and schema handling

File(s): [persistence.py:300](../../mochi/terrarium/persistence.py#L300).

Evidence: The base implementation writes format `1.2` without
`habitat_configuration.habitat_profile`. PR #5 keeps that version but updates
profile/topology only when the new field exists. I generated a save with the
actual base-commit habitat and persistence code, using the same verified
brain, and loaded it through current public session dispatch. It returned
`ok`, restored bounds 16×12, retained `profile=layered_habitat`, and retained
topology bounds 36×14. A lower-level reproduction moved the old flat start
from `(3.5,3.5)` onto y=4 on its first physics integration.

Why it matters: Loading a valid pre-PR save through the new default launcher
silently changes its physical world while reporting success. The current
static layered round-trip test does not cover this ordinary upgrade path.

Recommended fix: Explicitly migrate pre-profile format-1.2 saves to
`flat_debug` with no topology, or reject them loudly if migration is not
supported. Version the extended schema, validate profile names and geometry,
and clear incompatible route state during staging. Test an actual old-schema
fixture loaded into the new default session.

### 4. RETREAT can move toward its target on a ramp

Severity: Medium

Area: Typed action semantics

File(s): [habitat.py:777](../../mochi/terrarium/habitat.py#L777).

Evidence: Direction uses only `creature_pos.x >= target.position.x`, ignoring
the ramp tangent and relative y. Put the creature at `(13,9.35)` on the center
ramp and the blue-star target at `(13.5,7.6)` on the bridge. `RETREAT` validates
successfully, but the next step moves to `(12.96,9.314)`, reducing target
distance from **1.820027472 m to 1.797052030 m**.

Why it matters: An executed retreat should not advance toward the stimulus it
is retreating from. Neural action selection cannot correct the meaning of an
incorrect actuator mapping.

Recommended fix: Choose the valid surface direction using the relative
target vector and tangent, or compare candidate distances, then use the
arclength budget from finding 1. Test targets above/below and on both sides of
ascending and descending ramps, including endpoints where retreat is blocked.

### 5. Disconnect cleanup releases an object without settling it

Severity: Medium

Area: Caretaker lifecycle and layered-object physics

File(s): [habitat.py:470](../../mochi/terrarium/habitat.py#L470),
[server.py:164](../../mochi/terrarium/server.py#L164).

Evidence: Owner disconnect invokes `clear_caretaker_interactions`, which
clears `held_entity_id` without applying the new drop/settle rule. Executing
`begin_grab(green_herb,seq=1)`, dragging to `(22,2)` with seq 2, then invoking
the disconnect cleanup leaves the herb at `(22,2)`, **1.5 m above its support
surface**, with no holder. Ordinary physics does not settle loose entities.
The normal `end_grab` path correctly settles it to y=3.5.

Why it matters: Disconnect or focus-loss cleanup can permanently leave a
released physical object suspended and harder or impossible to reach.
Clearing grab flags alone no longer restores a valid layered world.

Recommended fix: Centralize termination of an active grab so normal release
and owner-disconnect/focus-loss cleanup both settle its last position. Preserve
stale-command rejection and ownership behavior. Add a disconnect-mid-drag
regression that checks object support, not just cleared flags.

### 6. The promised legacy flat profile changes physical behavior

Severity: Medium

Area: Research baseline preservation and reproducibility

File(s): [habitat.py:650](../../mochi/terrarium/habitat.py#L650),
[habitat.py:812](../../mochi/terrarium/habitat.py#L812).

Evidence: Shape-dependent PUSH distances and the mote's new two-meter margin
are applied in both profiles. Executing the same valid blue-star PUSH in the
actual base implementation and current `flat_debug` moved it **0.8 m versus
1.2 m**. With seed 42 and 50 ms physics, the otherwise identical mote first
diverged at integration 167 (8.35 simulated seconds): old y=10.003, new y=10.0,
after which the new version reverses direction earlier. The old boundary
margin was one meter. The milestone nevertheless calls the legacy flat arena
untouched and suitable for controlled regressions/replays.

Why it matters: An old research profile should not silently acquire new
transitions under the same name. Old flat behavior and outcome comparisons
can drift even though layouts and neural weights are unchanged.

Recommended fix: Scope the new responses and mote bounds to
`layered_habitat`, retaining the base physics in `flat_debug`. Add seeded
base-versus-flat traces including PUSH and wall reflections. Alternatively,
introduce an explicit changed dynamics version and withdraw the legacy
preservation claim; retaining the promised flat control is preferable here.

### 7. The Dijkstra implementation uses an invalid search state and stops before the final target cost

Severity: Medium

Area: Motor path planning

File(s): [topology.py:218](../../mochi/terrarium/topology.py#L218),
[topology.py:226](../../mochi/terrarium/topology.py#L226).

Evidence: Search marks only `surface_id` visited, although remaining cost
depends on the arrival junction. It returns on entering the target surface
without including travel to the target in the queue's priority.

For start `(15.7,3.5)` and target `(16,12.5)`—only 9.005 m apart and within
the normal view distance—the selected route goes garden → upper-east ramp →
bridge → lower-east ramp → alcove → main. Its summed waypoint cost is
**40.599150797 m**. Exhaustively enumerating the two valid simple surface
routes under the same cost definition finds **32.402972333 m** via bridge →
nursery → center ramp → main. The avoidable detour is 8.196178464 m. This
comparison isolates planner cost; it is not a measured travel-time benchmark.

Why it matters: The function is not a correct shortest-path implementation.
Unnecessary detours also interact with hunger, fatigue and cognitive
replanning, so this is relevant to embodied behavior as well as naming.

Recommended fix: Search over junction/arrival states with explicit
along-surface edges and start/target nodes, including the final target cost.
Use a heap tie-breaker that does not require ordering vectors. Test the
measured alternative-route case against an independent small-graph oracle.

### 8. The new Godot validation does not establish realistic interactions across a scrolling habitat

Severity: Medium

Area: Validation coverage and evidential claims

File(s): [playtest_validator.gd:233](../../terrarium/scripts/playtest_validator.gd#L233),
[playtest_validator.gd:447](../../terrarium/scripts/playtest_validator.gd#L447),
[test_layered_habitat.py:137](../../tests/terrarium/test_layered_habitat.py#L137).

Evidence: In the reproduced 1280×800 Godot run, test 4 points at the rock by
injecting a click at **screen `(1590,662)`**, outside the viewport. The helper
uses `Input.parse_input_event`, which accepts coordinates a human mouse cannot
reach in that window. Test 10 changes `moch.target_sim_pos` locally to force
camera scrolling, then only checks transform round-trip and reconnect; it
does not drag, point or touch under scroll, or verify an authoritative
creature traversal. Its mote check asserts existence, not visual appearance.

The unit ascent test checks proximity to some surface and whether y ever
falls below 8.5. It does not assert arrival, descent, bounded displacement,
or the adjacency it claims to check (`prev_surf_id` is assigned but unused).
The short Godot movement sample observed 0.0800 m and passed its 0.18 m bound
while the independent longer integration trace exposed finding 1.

Why it matters: Ten green playtests are real results, but they are insufficient
evidence for the claimed realistic pointer/multi-level movement guarantees.
The newly demonstrated failures survive the current suite.

Recommended fix: Assert pointer coordinates are inside the usable world
viewport, obtain scrolled authoritative snapshots, and perform real
drag/drop, pointing and touch after camera movement. Keep local camera
property checks explicitly identified as component tests. Exercise complete
motor routes with per-integration displacement/velocity bounds and both
directions; use actual ticks for scheduler claims. Do not loosen thresholds
to accommodate junction jumps. Narrow verification wording to the checks
actually performed.

### 9. The milestone's topology specifications describe different geometry

Severity: Low

Area: Documentation accuracy

File(s): [mvp-0.12-layered-habitat.md:36](../milestones/mvp-0.12-layered-habitat.md#L36),
[topology.py:252](../../mochi/terrarium/topology.py#L252),
[playable_terrarium.md:47](../../docs/playable_terrarium.md#L47).

Evidence: The report's nursery spans x=6–18; its implemented walk surface
spans 2–13. The report's bridge spans 20–32 at y=8; implementation spans 13–25
at y=7.6. Most listed zone IDs and all named ramps differ from the code. The
reported x=22 floor-to-bridge vertical connector does not exist; the center
ramp actually runs `(16.5,12.5)` to `(11.5,8)`. The user guide says topology
identifiers remain strictly inside the physics/motor layer, although
`WorldState.topology` and `motor_route` explicitly transmit them to the
frontend. Their exclusion from neural observations remains correct.

Why it matters: Readers cannot independently reconstruct the reviewed layout
from the claimed specifications, and the information-boundary description
conflates frontend telemetry with neural inputs.

Recommended fix: Derive the topology table/diagram from the authoritative
definitions and distinguish zone bounds from walk-surface bounds. State that
topology is available to the visualizer/telemetry and excluded from neural
inputs. Correct the report after the movement and validation repairs.

## Scientific claim table

| Claim | Supported? | Strongest defensible wording |
| :--- | :--- | :--- |
| 20 Hz continuous multi-level physics at 0.8 m/s | Partly | The existing nominal 50 ms scheduler remains; junction and ramp integration currently violate the stated displacement/speed invariant. No new wall-clock cadence benchmark was run here. |
| Learned multi-level navigation | Not established | A frozen policy proposes typed actions; an authored topology planner/actuator executes routes. No new navigation learning was performed. |
| Zero topology labels in neural perception | Supported by inspected route | Added topology/route fields go to frontend telemetry; neural observation and encoder interfaces are unchanged. The string-name test alone is weaker evidence than tracing that route. |
| Exact save continuation across profiles | No | Static coordinates round-trip; active routes and pre-profile saves are mishandled. Brain identity preflight remains sound. |
| Legacy flat research arena preserved | No | Layout is preserved, but PUSH and mote transitions changed. |
| Realistic pointer interaction with camera scroll verified | Partly | Existing pointer protocol checks and camera algebra pass separately; the integrated scrolled interaction claim is untested, and one click is outside the viewport. |
| Nest resting/sleeping and touch emotion | Limited to presentation | Nest position plus stopped motor mode controls an authored pose; touch controls authored reactions. These visuals establish neither a distinct sleep state nor subjective emotion. |
| Grounded speech | No new support | Experimental ancestral generation conditioned on sensory/text prefixes; this PR adds no next-token speech training. |
| Immutable named HF checkpoint resolution | Supported | CLI/fetch defaults now defer to each catalogue entry's pinned revision; installed bytes are checked against its trusted SHA. |

## Sound changes and independently executed validation

The change to CLI/fetch revision defaults fixes a real release integration
problem: the old global release commit did not contain the new default
MVP-0.11 artifact. Empty-root resolution through controlled transport requested
`df4a18ac71a883885fd43cb77e7b423c2cd2f164` and installed the actual local
verified bytes with SHA-256
`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`.
No digest function or catalogue hash was patched in that reproduction.

I also read the live
[manifest at the pinned HF commit](https://huggingface.co/anicka/mochlings/raw/df4a18ac71a883885fd43cb77e7b423c2cd2f164/childes_mvp011_bridge.pt.manifest.json)
and its
[model card](https://huggingface.co/anicka/mochlings/raw/df4a18ac71a883885fd43cb77e7b423c2cd2f164/README.md).
The filename, checkpoint ID, hash, ancestor fingerprint and six verbs match;
the card correctly describes a Mochi bridge and qualifies speech. This pass
did not freshly download the binary from HF.

No changes were made to brain, perception encoder or grounding code in this
PR, and no new unsafe deserialization path was introduced. The real session
loaded the bridge through the strict production loader. Existing bounded
outbound queues, ownership checks, stale-command handling and staged
identity validation remain in place. New command aliases pass through the
same typed parser and owner enforcement. Normal explicit `end_grab` and
surface-snapped spawning work in the cases tested.

```text
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -v
289 passed, 4 xfailed in 46.19s

HF_HUB_OFFLINE=1 bash scripts/run_playtest_validation.sh
exit code 0; framing checks and all 10 in-engine tests passed
observed snapshot displacement maximum: 0.0800 m
```

No pytest warnings. The xfails are the four strict historical MVP-0.7a
failures, not current exceptions. The Godot log contains the environmental
software-display V-Sync warning. No training, full historical evaluation
rerun or new latency/cadence benchmark was performed; those are not needed
to reproduce these motor/persistence defects.

The unrelated config-sensitivity assertion was lowered from 0.02 to 0.005.
Direct independent execution measured a 0.0772 maximum probability difference,
so the original bound also passes in this environment. This change is not
needed for layered habitat work; retain the original assertion unless a
specific justified portability case requires adjustment. Cache fingerprint
and invalidation checks remain functional; no separate product defect is
claimed from this test edit.

## Meaningful test gaps

- Per-integration arclength, velocity consistency, actual arrival and descent
  across every surface/ramp junction, including retreat geometry.
- Saved moving continuations into fresh and reused destinations, different
  target routes, cross-profile loads, and actual pre-PR format-1.2 fixtures.
- Disconnect/focus-loss during an airborne drag, including paused worlds and
  spectators; assert support after release as well as cleared ownership.
- Seeded unchanged flat-profile transitions, including PUSH and mote bounds.
- Independent shortest-route checks including terminal travel and alternate
  entrances to the same surface.
- Pointer interactions at visible coordinates after authoritative camera
  scrolling, rather than isolated algebra and out-of-window synthetic input.

## Merge gate and handoff

Before PR #5 should merge:

1. Repair and prove bounded movement/accurate velocity through junctions and
   on ramps, and correct retreat direction.
2. Restore authoritative route state without retaining destination history;
   prove moving continuation through the public save/load path.
3. Implement explicit old-schema flat migration (or loud rejection), validate
   profile/geometry, and test actual pre-PR saves.
4. Settle objects on disconnect/focus-loss termination of a grab.
5. Preserve the promised flat control's old transitions.
6. Correct the shortest-path search and test an independent alternative-route
   oracle.
7. Extend validation to realistic visible pointer interactions under scroll
   and complete bounded routes; correct the topology and verification prose.
8. Run focused regressions plus the full CPU/Godot checks on the repaired head,
   without weakening movement thresholds, then obtain independent re-review.

These findings require no retraining, HF republication, new dependencies,
or new feature work. All historical reviews are preserved. This report is
left uncommitted; no code or results were changed. Nothing was pushed,
published or merged. The final GitHub check showed PR #5 **OPEN**, unmerged,
at the reviewed head.

Reproduction scripts: `/tmp/mochi_pr5_review_repros.py`,
`/tmp/mochi_pr5_review_public_repros.py`, and
`/tmp/mochi_pr5_review_path_repro.py`. Evidence logs are
`/tmp/mochi-pr5-review-{pytest,godot,repros,public-repros,path-repro}.log`;
Godot screenshots/logs are in `/tmp/mochi-final-playtest-hd3v99x4/`.
These artifacts are ephemeral; their decisive conditions/results are
recorded above.

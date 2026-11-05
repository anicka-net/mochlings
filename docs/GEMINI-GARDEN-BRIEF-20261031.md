# Visual delegation brief — garden presentation (2026-10-31)

Owner of this brief: Jantar (architecture, Python, protocol, tests).
Owner of the work described here: **Gemini** (visual design, animation, UI polish).
This document is the contract between them. It is deliberately mechanical: Gemini renders
state that already exists; Gemini never derives state.

---

## 1. Boundary

**Gemini may edit:** `terrarium/art/**` (new sprites, guides, palettes),
`terrarium/scripts/terrarium_view.gd` (drawing of garden plants), a new
`terrarium/scripts/garden_panel.gd`, and `terrarium/scripts/garden_presentation_tests.gd`.

**Gemini must not edit:** anything under `mochi/`, `tests/` (Python), `docs/GARDEN-*` except
this file's appendix, `mochi/terrarium/protocol.py`, or any constant that affects simulation.
No `.py` file, no checkpoint, no protocol field.

**The client is presentation only.** The Godot client never decides whether a harvest
succeeds, never advances regrowth, never decrements portions, and never invents an outcome.
The world (server) already decided; the client displays the result of that decision.

## 2. Authoritative data (do not add fields)

`WorldState` (per frame) carries, when a garden is active:

```json
"garden": {
  "observation_mode": "g1_visible" | "g2_hidden",
  "organism_can_perceive_ripeness": true | false,
  "plants": [
    {"entity_id": "bush_terrace", "species": "berry_bush",
     "portions": 0, "capacity": 1, "ripe": false, "regrow_remaining": 35.0}
  ]
}
```

and each `entities[]` entry that is a plant carries:

```json
"plant": {"species": "berry_bush", "portions": 0, "capacity": 1,
          "ripe": false, "regrow_remaining": 35.0, "regrowth_seconds": 35.0}
```

`regrowth_seconds` is the **whole** configured interval for that species and is present in
both the `garden.plants[]` entries and the `EntityView.plant` sub-view. Use it for any
progress/`regrowing` judgement: never hardcode a regrowth constant in GDScript, because the
interval is a calibrated simulation parameter and will change when the world does.

Legacy frames carry **no** `garden` key and **no** `plant` key. Your code must therefore
treat both as optional and render the ordinary world when they are absent.

Entity fields you already use remain authoritative: `id`, `position`, `shape`, `color`,
`size`, `is_movable`, `is_held`, `distance_to_creature`.

There is **no** `entity_type`, no `nutrition`, no `is_ripe` flag beyond `ripe`, and no
species list beyond what `garden.plants` reports. Do not ask the server for more.

## 3. The epistemic rule (the one thing that can ruin the build)

The garden has two observation modes:

* `g1_visible` — a depleted plant is visibly different (green circle → green square). The
  player *and* the creature see the same thing. Ripeness may be shown.
* `g2_hidden` — a depleted plant looks **exactly** like a ripe one. The creature cannot see
  ripeness; it can only know from its own history.

Therefore:

> **If `organism_can_perceive_ripeness` is `false`, the rendered plant must be
> pixel-identical in every state.** No badge, no dimming, no icon, no counter, no colour
> change, no animation, no shadow shift, no particle. Nothing may distinguish ripe from
> depleted.

In `g2_hidden` you may show the *creature's history* (for example, a "last attempted here"
marker drawn from telemetry the server already sends) but you may not show the plant's
hidden truth. If you want to display a history marker, ask first: it must come from a field
that exists, not from a value you compute.

A presentation test must enforce this: render the plant in both states in `g2_hidden` and
assert that the produced draw calls / sprite state are identical.

## 4. States to render

| state | condition | g1 | g2 |
|---|---|---|---|
| `ripe` | `portions >= 1` | fruit visible, bush full | identical to depleted |
| `depleting` | `portions >= 1` and a harvest just happened | brief fruit-pick animation | identical |
| `depleted` | `portions == 0` | bare branches, no fruit (shape changes to square per the world) | identical to ripe |
| `regrowing` | `portions == 0` and `0 < regrow_remaining < 35.0` | subtle bud appearance; no fruit | identical |
| `ready` | transition `regrowing → ripe` observed | soft pop / highlight | identical |

The world changes the entity's *shape* between states in `g1` (green circle → green square);
the renderer must read `shape`/`color` from the entity, not decide them. In `g2` the shape
does not change, so no visual change is allowed at all.

## 5. Art deliverables

1. `terrarium/art/garden/bush_ripe.png`, `bush_depleted.png`, `bush_regrowing.png` — one
   rooted species, 256×256, transparent PNG, consistent perspective with existing
   `obj_circle.png` / `obj_square.png` (check their canvas size and pivot first).
2. Fallback tint path: if a texture is missing, draw with the existing palette
   (`COLOR_ENT_GREEN` for the garden) as `terrarium_view.gd` already does for other shapes.
3. `terrarium/art/guides/garden_states.md` — a short guide with the state table above, the
   allowed transitions, and the exact pixel rule for `g2`.
4. `terrarium/scripts/garden_panel.gd` — a small side panel listing each plant:
   `species`, `portions/capacity`, and (only when `organism_can_perceive_ripeness`) a
   ripeness word. When the flag is false the panel must show "state unknown to the creature"
   or omit the ripeness line entirely — not a guess.
5. `terrarium/scripts/garden_presentation_tests.gd` — headless GDScript tests, see §7.

Style: keep the existing terrarium look (warm, muted, hand-painted feel; palette already in
`terrarium_view.gd`). Do not redesign the rest of the scene, the creature, or the family UI.

## 6. Explicitly forbidden

* Deriving ripeness, portions or timers from anything other than the fields in §2.
* Animating regrowth by counting frames locally instead of reading `regrow_remaining`.
* Showing "ripe"/"empty" words in `g2_hidden`.
* Inventing telemetry ("harvested 3 times"), invented numbers, or placeholder strings.
* Adding narrative text, dialogue, or emotive language about the creature ("it is hungry",
  "it remembered"). The panel describes the world and the body, never an inner experience.
* Editing simulation code, protocol code, or Python tests.
* Making the client authoritative over harvest success.

## 7. Acceptance tests (headless, `godot --headless -s`)

1. Legacy frame (no `garden` key): scene renders exactly as before, no panel, no plant
   sprites; a snapshot hash comparison against the pre-change scene is unchanged.
2. `g1` ripe vs depleted: the two renders differ (different sprite / shape).
3. `g2` ripe vs depleted: the two renders are **identical** — same sprite, same modulate,
   same draw calls.
4. `regrow_remaining` decreasing across frames changes no pixel in `g2`.
5. Panel shows `portions/capacity` in both modes and shows a ripeness word only in `g1`.
6. A harvest event in `g1` moves the plant through `depleting → depleted` without the
   client computing anything (the state comes from the server's next frame).
7. Missing texture falls back to the palette polygon path without error.

## 8. How to verify and hand back

```
godot --headless --path terrarium -s scripts/garden_presentation_tests.gd
```

Report: files changed, test output, and the three screenshots (g1 ripe, g1 depleted, g2
depleted) so the epistemic rule can be checked by eye as well as by test. If any field in §2
turns out to be insufficient, report the gap — do not invent a field.

## 9. Delegation status (recorded honestly)

Delegation channel: Paseo `antigravity` provider (Gemini), verified working with a smoke
run (`READY`) and logs retrievable with `paseo logs <agent-id>`. The standalone `gemini` CLI
is present but its account tier is ineligible, and Paseo's `gemini` provider is not
configured. So the visual work runs through `antigravity` in its own workspace, with this
brief as the entire input.

If the channel is unavailable at the time of execution, the task stays **pending** and is
reported as pending — the visuals are not improvised by Jantar instead.

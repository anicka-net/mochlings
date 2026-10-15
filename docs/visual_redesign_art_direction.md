# Project Mochi — Visual Redesign: Art Direction & Implementation Plan (v1)

Status: proposal / design bible for the next visual phase. No code changed by this document.
Grounding references (repo root): `Screenshot_20261015_193114.png` (current Mochi, layered habitat, F1+F2 open) and `images.jpeg` (Creatures — direction reference, **not** a source to copy).

---

## 1. Executive summary

Mochi currently looks like **a physics debug view wearing a costume**. The world is a dark void crossed by 10–15 px lines. A front-facing plush mascot hops along those lines at about 4 hops/s, toy tokens float above them, and instrumentation covers nearly half the screen. Creatures, despite 1990s tech, reads as a **place**: an enclosed, solid, dense cross-section of a world in which a small creature is one more physical thing.

The highest-leverage change is **not the creature**. It is this:

> **Every walkable line must become the top edge of a solid mass, and every empty region must become an enclosed interior.** No void, no floating beams.

Second-highest: **replace hop/squash locomotion with foot-planted, distance-locked walking in side profile.** Third: **get instrumentation out of the player view.**

Recommended approach: **hybrid rendering.** Authored, painted (or prerendered) static habitat plates are aligned to the backend topology. Dynamic, procedural rendering is kept only where it carries authoritative data: the genome coat shader, the creature rig pose, and object tint. No rewrite of backend semantics. No change to scientific boundaries.

---

## 2. Image-to-image comparative analysis

| Axis | Mochi (current) | Creatures (reference) | What it means for us |
|---|---|---|---|
| **Structure** | Six horizontal beams + four 45° planks floating in a 1800×700 px void. Platforms are 10–16 px thick (`terrarium_view.gd:724,769,798,818,841,862`). | One enclosed hollow: thick soil floor, bulging walls, a heavy ceiling mass that is itself a floor for the machinery level above. | Floors need **mass beneath them** down to the next level or the frame. Our "levels" should be stacked **rooms**, not shelves. |
| **Density** | Maybe 5% of pixels are "stuff". Large flat olive-grey fields. | Close to 100% of habitat pixels are surface detail: foliage, roots, pipes, stones, mist. No unexplained empty pixel. | Target **≥70% detail coverage** in habitat plates. Empty space must be *air in a room* (hazy, lit, bounded), never void. |
| **Materiality** | Flat fills plus one highlight stripe. Wood is "brown rectangle". | Every surface has a material: wet bark, mossy stone, corroded organic metal, packed soil. Specular and occlusion are baked in. | Each zone gets **one dominant material** plus wear: moss in seams, dirt in corners, stains under drips. |
| **Thickness / solidity** | Beams with little triangular brackets under them. These read as spikes or nails. | Floors are a thick band and you see a sliver of the **top surface** (ground plane tilted ~10–15° toward camera). | Introduce the **walk band**: a 30–50 px strip with visible top surface, front lip and underside mass. Actors stand *in* it, not *on* a line. |
| **Layering** | Effectively one plane. Background "decor" (concentric lamp glows, thin diagonal skylight lines) reads as UI glyphs. | 4 clear depths: foreground occluders (posts, plants at left and bottom edge), action plane, mid-back (trees), deep back (mist, dark jungle). Depth by value and haze. | **Four plates**: deep back (low contrast, hazed), back-mid (silhouettes), action band, foreground occluders (partial, dark, at frame edges, never covering actors' interaction points). |
| **Palette** | Desaturated olive-grey void plus saturated toy accents (pink creature, cobalt star, yellow block). The accents pop *against nothing*. | Dominant mid-value greens, browns, slate blues. Full value range. Saturation reserved for small accents (creature purple, LED bits). Everything shares the same light. | Environment carries the colour. Creature and objects are **lit by the same light** and slightly lower in saturation than now. |
| **Creature-to-world scale** | Creature ~52×65 px in an 800 px-tall frame (~8%). Berry ≈ creature head. Nothing in the world gives scale. | Norn ~15% of frame height. Scale is legible because stems, stones and machinery around it have known sizes. | Zoom in (see §4.F). More importantly, add **scale anchors**: pebbles, stalks and a doorway the creature fits through. |
| **Object readability** | Objects are icons: a glossy circle, a star with sparkle, a block with lines. They bob in place (`terrarium_view.gd:953`) and wear halos. | Objects are small *things* with weight. They sit on the ground, cast contact shadow, and match the world's rendering. | Objects rest, don't bob. Same lighting and texture density as the world. |
| **World/UI coherence** | Godot default dark theme toolbar, emoji buttons, a teal CRT panel and a grey translucent log box, each in a different language. | UI is chunky organic-tech bezels in the same material family as the world, docked at the frame edges. | One UI material language. In player mode, UI is **edge-docked and small**. |
| **Motion vocabulary** | Hop, spring squash, waddle tilt, tail wiggle, blink, gaze wander, blush pulse, ear twitch, sparkles, bob. Everything moves all the time. | Mostly still world. The creature walks with planted feet. Events are discrete (bend down, pick up). | **Stillness is the default.** Motion should mean something happened. |

**Why Creatures feels like a world:** enclosure + mass + density + shared lighting + a visible ground plane. The creature is *subordinate* to the place.
**Why Mochi feels like a system:** what you see is literally the collision geometry (lines) and the data (panels), with ornament attached. The creature is *superimposed* on the place.

---

## 3. Design diagnosis

### 3.1 What is wrong

1. **Collision geometry disguised as scenery.** The renderer draws the walkable segments as thin beams at hardcoded coordinates (`terrarium_view.gd:681–703`). It never reads `topology_data` (stored at :460, unused). Everything else is ornament floating in the gaps.
2. **Void instead of interior.** The large dark areas aren't rooms. They're the absence of drawing. Concentric lamp-glow discs and diagonal skylight lines then read as radar rings and stray vectors.
3. **Impossible architecture.** 45° unsupported planks spanning 4.5 m of height, brackets that look like spikes, beams with no supports. The eye rejects it as structure.
4. **The creature is a front-facing sticker in a side-view world.** It never turns into profile. It slides sideways while facing the camera. That alone breaks embodiment.
5. **Mascot design language.** Head bigger than torso (head r = 26 px vs torso 25×21 half-extents), huge low eyes with specular glints, blush cheeks, "w" cat mouth, pastel pink. This is the generic "cute indie mobile creature", not an artificial organism.
6. **Locomotion is a bounce.** `|sin(phase)|·5.2 px` at ~12 rad/s gives about **3.8 hops/s**. The hop's vertical velocity drives a spring (k = 150, d = 12), producing about ±20% squash every step (`mochling_view.gd:205–241`, duplicated in three draw layers at :364, :559, :601, :644). Waddle tilt ±0.12 rad and feet oscillating ±4 px vertically complete the jelly. Gait phase also advances on *time* with a fallback rate even when authoritative velocity is ~0 (:207), so the feet don't match ground travel. Result: slide + bounce.
7. **Too much ambient motion.** Object bob, gaze wander, glint wobble, tail wiggle at rest, 24 dust motes, pulsing glows. With everything moving, the creature's meaningful motion has no contrast.
8. **Objects read as tokens.** Floating, bobbing, haloed, drawn at icon fidelity. The "Sparkle Star" sparkles.
9. **Instrumentation dominates.** In the reference screenshot, toolbar + telemetry + engram log + talk bar cover about 45% of the frame. The shelf cabinet is drawn *in the world* with labels ("Playful Toy", "Nutritious Fruit") and is half-hidden behind the science panel.
10. **Leftover affect signalling (an integrity concern, not just taste).** These pass current tests but violate the spirit of the presentation-integrity invariant:
    - **sweat drop + `> <` squint** on rejected action (`mochling_view.gd:790–797`) — signals embarrassment or anxiety.
    - **blush pulse** on touch (:696) — signals affection or pleasure.
    - **`zZz`** whenever `fatigue > 0.70` *or* in the nest (:179, :798) — asserts "sleeping" although the sim has no sleep state or verb.
    - **touch sparkles** (:327) — reward/delight iconography.
    - The "tiny cute cat mouth" is a fixed smile — a constant positive-affect display.

### 3.2 What is worth preserving

- **Side-view stacked habitat with multiple levels, ramps and zones.** The topology (`mochi/terrarium/topology.py`) is a good skeleton. Keep it as the single source of truth.
- **The presentation-integrity architecture.** Event-sequence-keyed EAT/PUSH/recoil, gaze driven only by `attended_target_id`, no replay on reconnect, pointing never steers gaze, science arcs only in science mode (`playtest_validator.gd:553–972`, `tests/terrarium/test_visual_epistemic_integrity.py`). This is the project's best asset. The redesign must *extend* it, not route around it.
- **The genome coat shader** (`turing_coat.gdshader`). It is honest (driven by `pattern_seed`), is on the MVP-1 path, and procedural pattern on authored form is exactly the right hybrid. Keep it; re-target it to the new body mask.
- **Observable-only object rendering.** `_draw_entity` dispatches on `shape`/`color` only, never `kind` (:928–973). Keep this rule as law.
- **Continuous 20 Hz position stream + 0.4 s cognition cadence.** That's good for grounded animation.
- **Science mode as a toggle** (`is_science_mode`, F1) and memory viewer (F2). The *content* is valuable; only its default presence is wrong.
- **Caretaker interactions**: pointing, holding, the spawn shelf as a mechanic.
- **CPU-only, GL Compatibility renderer.** Painted plates + a small rig are *cheaper* than today's per-frame procedural `_draw()` of the whole habitat.

---

## 4. Art-direction spec (design bible)

### A. Overall direction

**"A living cross-section."** A small, enclosed, hand-made habitat seen in side cut-away, like a terrarium sliced open or a burrow-and-greenhouse diorama inside some older research apparatus. Painterly / prerendered illustration with baked light and occlusion. Dense, tactile, slightly damp, slightly overgrown. The mood is **quiet, biological, a little strange**: a place built *for* an organism by someone careful, then partly reclaimed by moss and roots.

Lighting: one warm key from a high source (a grow-lamp or skylight), cool ambient fill, deep occlusion in crevices, mild atmospheric haze toward the back. Light is *baked into plates*. Dynamic light is limited to an optional slow day/night tint, and only if the sim ever models it (it doesn't now, so don't add it).

Reference words: *diorama, burrow, greenhouse, root cellar, specimen cabinet, wet stone, felt, lacquered wood, brass gone green, lichen.*
Anti-reference words: *mascot, kawaii, sticker, glossy, vector, neon, sparkle, bouncy, mobile.*

### B. Do / Do not

**Do**
- Give every walkable surface a **mass**: soil, stone, root or timber that visibly continues down to the next level or the frame.
- Show a **sliver of ground plane** (the walk band) so things stand *in* the world.
- Make every empty region an **enclosed interior** with a back wall, haze and light falloff.
- Use **four depth plates** with value/haze separation and **frame-edge foreground occluders**.
- Put **scale anchors** everywhere: pebbles, stalks, doorways, a drip, a tiny ladder-root.
- Give each zone **one landmark** you could navigate by (see §D).
- Light creature and objects with the **same key/fill as the world**. Contact shadows always.
- Make objects **look like things with weight**, derived only from observable shape + colour.
- Keep the creature **in profile**, facing its direction of travel.
- Make **stillness the default**. Motion must be caused by authoritative state.
- Aim for **uncanny-but-endearing**: small eyes, odd proportions, a body built for this world.

**Do not**
- No hop, bounce, spring squash, jelly wobble or idle bob — creature or objects.
- No floating platforms, thin beams, spike-brackets or unsupported 45° planks.
- No flat-filled void; no radial glow discs; no thin vector lines as "decor".
- No sparkles, halos, auras, hearts, sweat drops, `> <` eyes, blush, `zZz`, or fixed smiles.
- No pastel-pink mascot palette; no oversized head; no huge glossy eyes.
- No generic cozy-indie flatness, no vector minimalism, no bevel-gloss "game asset" look.
- No in-world text labels. Nothing in the *world* says "Playful Toy".
- No instrumentation in the default player view beyond a slim edge strip.
- No copying of Creatures assets, compositions, creature anatomy or UI shapes. No prompting image models with "Creatures", "Norn" or "Albia".
- No visual cue that encodes hidden truth (edibility, nutrition, `kind`).

### C. Creature direction

The Mochling is **an organism built for a burrow**, not a plush.

- **Posture & axis:** low, **horizontal body axis**, quadrupedal or "loaf-on-short-legs". Body length about 1.6× height. Reads in silhouette as *an animal walking*, not *a face*.
- **Proportions:** head about 35–40% of body length, set forward and slightly low. Eyes **small** (≤ 1/6 head height), set to the side of the head in profile, dark and wet rather than sparkly; one specular point max, no wobble. Ears/tufts become **sensory structures** (antennal tufts, soft fronds) with phenotype variation kept (`ear_shape`, `ear_size`, `tail_shape`).
- **Silhouette principles:** recognisable at 40 px tall. Asymmetric front-to-back (heavy head end, tapering tail end). Legs readable as separate from body. No perfect circles or ellipses.
- **Surface:** matte, soft, faintly translucent at thin edges (rim light through ears and tufts), with the **genome coat pattern** from the existing shader on the body mask. Base colours move from pastel to **natural pigments**: warm ochre, dusty rose, slate, moss, cream. Phenotype keeps choosing among them; saturation sits about 20% below current values.
- **Expression philosophy:** **expression = body mechanics, never emoticon.** Allowed: head orientation toward `attended_target_id`; eyelid lowering scaled continuously by authoritative fatigue (no symbolic "sleep" state); breathing rate from fatigue/energy; ear-frond flattening on authoritative recoil; mouth opening only during an authoritative successful EAT. Neutral face has **no mouth line**, or a barely visible seam. No smile.
- **Cute vs strange:** about **60/40 endearing/strange**. Endearing through softness, smallness and careful movement. Strange through anatomy (fronds, an extra pair of tiny forelimbs, a tail used as a balance limb, a faintly bioluminescent coat seam — static, not pulsing).
- **Sitting in the habitat:** feet sink 1–2 px into the walk band. Contact shadow. Same light. Body pitch follows surface slope on ramps (clamped ±25°). Partially occluded by foreground grass when passing behind it, but never at interaction points.
- **Facing:** derive `facing = sign(velocity.x)` (fall back to the sign of target direction while stopped). Turn-around is a short (~0.2 s) authored pose swap, not a mirror-snap. Presentation lag vs authoritative position must stay **≤ 150 ms**.

### D. Habitat direction

Map the existing topology to **stacked rooms in one carved section** (all coordinates stay as in `topology.py`):

| Topology | Visual identity | Landmark |
|---|---|---|
| `surf_nest` (L0 west) | Low **burrow nook** in packed earth, roots overhead, felt/straw lining | The nest: a woven hollow sunk *into* the floor, not a disc on top |
| `surf_main` (L0 centre) | **Floor of the hall**: packed soil with flagstones, a shallow water seep | A stone basin / drip |
| `surf_alcove` (L0 east) | **Cool stone alcove**, darker and quieter (matches `quiet_factor`) | Lichen-covered pillar |
| `surf_nursery` (L1 west) | **Planting shelf** carved into the wall: wooden trays, soil, seedlings | Clay pots row |
| `surf_bridge` (L1 centre-east) | **Root bridge**: a thick living root spanning the gap, bark texture, moss | The root itself |
| `surf_lookout` (L2 west) | **High ledge** under the lamp, warm-lit, dry | Old brass lamp housing |
| `surf_garden` (L2 east) | **Greenhouse terrace** behind fogged glass panes | Fogged glass + leaning plants |
| Ramps | **Slopes of earth, fallen branches, root-stairs** with mass underneath — never bare planks | — |

- **Thickness:** the walk band is 30–50 px at target zoom. The mass below fills down to the room below. Ceilings are the underside of the next floor (dripping roots, hanging moss).
- **Back wall everywhere:** earth/stone/panelling with niches and texture. Deep back only shows through deliberate openings (glass, cracks) with haze.
- **Density:** about 70%+ coverage of detail. Concentrate high detail near walk bands and landmarks; quieter (but not empty) mid-wall.
- **Texture logic:** one material family per zone, transitions through wear (moss creeps from damp zones, soil spills over ledges). Materials justify the *sim's* zone parameters (warmth → lamp-lit, sheltered → overhang) without adding new semantics.
- **Place, not layout:** each zone should be answerable to "what would you call this spot?" and be visible from the neighbouring zone through an opening.
- **Topology fidelity:** plate walk-band top edges must coincide with topology surface lines within ±2 px at target zoom. The renderer must read `topology_data` and add a check (see §5).

### E. Object direction (category-honest)

Rule: **visual archetype = f(shape, color, size, is_movable, is_held)** — the same observable cues the creature perceives — never `kind`, `is_edible`, nutrition or ID. Shape picks the **form family**, colour picks the **pigment/material tint**, so all 16 combinations (including counterfactual/held-out ones) render plausibly and *identically regardless of hidden affordance*.

| Shape → form family | Rendering | Example renders by colour |
|---|---|---|
| **circle** → round **pod** | Matte-skinned rounded pod with a tiny stem scar and slight flattening where it rests | red: berry-like pod · blue: bluish pod · green: unripe-looking pod · yellow: pale gourdlet |
| **triangle** → **leaf/sprig cone** | Folded leaf cluster or cone-shaped sprig lying on its side | green: herb sprig · red: red-veined leaf · blue: bluish frond · yellow: dry-ish leaf |
| **square** → **block** | Hand-made block of **ambiguous** material: lacquered wood/clay brick with worn corners — *not* a rock, *not* a crate of food | yellow: ochre lacquered block · blue: blue-glazed tile block · etc. |
| **star** → **spiked shell / seed-star artifact** | Matte radial shell like a seed-head or urchin test — strange, tactile, clearly *not food-like but not "toy" either* | blue: slate shell · yellow: bone-pale shell · etc. |

- **Why category-honest matters:** in the seeded curriculum a **yellow square is a toy in some seeds and an obstacle in others** (`mochi/sim/world.py:135–136`). If we drew it as a "rock" we'd be leaking/asserting hidden truth. A neutral lacquered block is correct.
- **No glossy highlights, no sparkle, no bob, no halo.** Objects rest on the walk band with a contact shadow. Movable objects can show tiny wear marks; immovable ones sit slightly embedded (driven by `is_movable` — observable).
- **Caretaker selection feedback** (pointed/held) stays but becomes a **thin, desaturated outline or under-glow on the ground**, styled as UI (caretaker's hand), not as an object property.
- **Wandering mote:** a drifting dust/seed fluff, no orbiting sparkles.
- **Scale:** objects at about 0.3–0.5× creature body height, so the creature visibly *has to bend to eat* a pod.

### F. UI / overlay direction

- **Player view privileges the world.** Target: **≥ 90% of the frame is world** in player mode.
- **Top toolbar → slim edge strip** (≤ 28 px) or a corner cluster: pause/speed, a menu button (save/load/reset/help inside), science toggle. No emoji. One material language (dark oiled wood/brass or matte instrument panel — pick one, apply everywhere).
- **Shelf → caretaker tray**, docked at the bottom or right edge *outside* the habitat frame. Item names are fine (it's the caretaker's knowledge, and the spawn command carries `kind` as caretaker authority), but **move affordance claims ("Nutritious", "Playful Toy") into the help/tooltip**, not permanent cards.
- **Talk bar → collapsed** to a small icon that expands on demand, still marked "experimental".
- **Science mode (F1) becomes "Lab scanner" mode:** a distinct visual register (slight desaturation of the world, crisp instrument panels, gaze arc). Its *only* job is to be obviously a separate instrument. Panels dock to one side and never float over the action band.
- **Memories (F2):** same register as science; never shown by default.
- **Camera:** raise from 50 px/m to about **80–90 px/m** (creature ≈ 90–110 px tall). Follow on **both axes** with a deadzone and slow ease. Show about 1.5 levels at a time. Keep an overview zoom toggle (e.g. `Z`) for the full section. Existing `_sim_to_screen` stays the single transform.

### G. Motion vocabulary

**Principle:** *motion is evidence.* Every visible movement of the creature must be attributable to an authoritative field. At rest, the creature is nearly still.

**Remove immediately:** vertical hop (all four copies), hop-velocity squash spring, approach-stretch, chewing bounce squash, waddle body tilt, vertical foot oscillation, idle tail wiggle, gaze wander, glint wobble, ear twitch, blush pulse, touch sparkles, sweat drop, `zZz`, object bob, mote orbit sparkles, pulsing lamp discs.

**Motion states (small, closed set):**

| State | Driven by (authoritative) | Look |
|---|---|---|
| **stand** | `motor_mode == stopped` | Planted. Breathing only: ≤ 1.5% body scale, rate from fatigue/energy. Head holds orientation. |
| **walk** | `motor_mode in {walking, retreating}`, velocity | Foot-planted cycle, **gait phase advances by distance travelled** (`phase += |Δx_px| / stride_px`), never by time. Body vertical travel ≤ 1 px from leg compression. Pitch follows slope. Retreat = same cycle, head kept toward target if attended. |
| **turn** | sign change of velocity.x | ~0.2 s pose swap. Must not delay position. |
| **attend** | `attended_target_id` | Head/neck orients to target (clamped). Eyes follow head, not independently. |
| **eat** | successful EAT event seq | Head lowers to object, 2–3 jaw cycles over the existing 0.70 s window, small crumbs only. Nothing on rejection. |
| **push** | successful PUSH event seq | Feet planted, shoulder lean into object, 0.5 s. |
| **recoil** | rejected/illegal action event seq | Short step back + frond flatten, 0.55 s. **No sweat, no squint.** |
| **rest** | in nest + stopped | Settle low into nest hollow; eyelids lowered **proportional to fatigue**; slower breathing. No `zZz`, no "sleep" claim. |
| **touched** | `is_touching` | Local fur compression under the cursor + slight lean. No blush, no sparkle. |

Secondary motion: at most **one** passive follow-through channel (tail/fronds lag behind body acceleration, heavily damped, ≤ 3 px). No springs on the body volume.

---

## 5. Implementation plan

### Phase 0 — Cheap immediate cleanup (1–2 days, cheap model)
1. Delete the hop: `_prev_hop_height`, `hop_amp/cur_hop/hop_vy` (:80, :216–219), `waddle_hop` in all layers (:364/366, :559/572/575–576, :601/611, :644/654). Remove hop terms from squash target (:225–226). Set squash spring target to 0 except touch compression.
2. Gait by distance: `_waddle_phase += distance_moved_px / STRIDE_PX`. Remove the time fallback (:207). Remove body tilt (:212) and vertical foot oscillation (:660–661); feet alternate *horizontally*.
3. Remove object bob (`terrarium_view.gd:953–954`, use `screen_pos`), mote orbit sparkles (:986–990), lamp glow discs and diagonal skylight lines.
4. Remove affect signals: sweat drop and squint branch, blush pulse, touch sparkles (update `playtest_validator.gd:607–612`, which references `_sparkle_particles`), `zZz`. Replace with continuous fatigue-scaled eyelid. **Add validator/pytest assertions** that these stay gone: no sweat/blush/`zZz` draws, creature root y-offset constant while walking on flat ground, gait phase static when position static.
5. Player-mode defaults: F1/F2 hidden at start (already), talk bar collapsed, toolbar slimmed, shelf cards moved out of the world.
6. Camera: 80–90 px/m, two-axis follow with deadzone.
7. **Screenshot harness:** fixed seed, fixed camera stops (each zone + one walking frame), saved PNGs under `artifacts/visual/` (gitignored), run via Xvfb. This is the review currency for every later gate.

Expected outcome: still ugly, but calm and grounded. Gate: Opus + human review of harness screenshots.

### Phase 1 — Art-direction prototype (1 week, human + image model + Opus review)
1. **Creature concept sheet:** profile, 3/4, silhouette at 40 px, 3 phenotype variants, walk key poses (contact/passing). 10–20 concept generations, human picks one, Opus checks against §4.C.
2. **One habitat key frame** at target zoom: `surf_main` + nest nook + one ramp, with creature and three objects. Overlay the real topology lines to confirm fit.
3. **Object sheet:** 4 form families × 4 pigments, at game scale, on the walk band.
4. **Decide production method** (human call):
   - (a) image-gen concept → human paint-over → layered PNG plates;
   - (b) **Blender kitbash diorama → prerendered plates** (deterministic, re-renderable, clean licensing — recommended if anyone can drive Blender);
   - (c) commission a human illustrator for 3–4 plates plus the creature parts (often best quality per euro for this tiny asset count).
5. Write `terrarium/art/PROVENANCE.md`: per asset, record tool/model, version, licence/ToS, prompt or source, date and author of paint-over.

Gate: the key frame must look like *a place* at thumbnail size, with no copied Creatures elements.

### Phase 2 — Implementation pass (1–2 weeks, cheap model, Opus review)
1. **Habitat plates:** `Sprite2D`/`TextureRect` layers (deep back, back-mid, action band, foreground) under a `HabitatPlates` node. Parallax only on the two back plates (factors 0.3/0.6). Delete the procedural habitat draw code (`_draw_layered_habitat` and helpers) once the plates cover it. Keep `flat_debug` procedural as a debug profile.
2. **Topology alignment:** the renderer reads `topology_data`. Add a test asserting the plate manifest's walk-band polylines match topology surfaces within tolerance, so visuals can never silently drift from sim again.
3. **Creature rig:** cut-out parts (body, head, 4 legs, tail, fronds) as textures on `Polygon2D`/`Skeleton2D` or simple transformed sprites. Coat shader re-targeted to the body texture mask (keep `pattern_seed` and `fatigue_softness` uniforms). Phenotype → part variants + tint. Facing and slope pitch.
4. **Motion state machine** exactly per §4.G, every transition keyed to an authoritative field. **Preserve the introspection properties** the validators use (`eat_animation_active`, `push_exertion_active`, `gaze_source`, `active_feedback_kind`, `speech_bubble_visible`) and extend validators for new states.
5. **Object renderer:** form family × pigment textures (or one greyscale texture per family + tint), contact shadows, `is_movable` embed. No `kind` access, enforced by a test that greps for `kind`/`is_edible` in render paths.
6. **UI reskin** in one material language; science mode as a lab scanner register.

### Phase 3 — Polish under constraints
- **Integrity review pass** (Opus): enumerate every animated channel → its authoritative driver. Anything unattributed is removed.
- **CPU budget:** measure frame time on a 4-core laptop iGPU/software path with the screenshot harness scene. Target ≥ 60 fps rendering; plates are static textures, so this should *improve* on the per-frame full-habitat `_draw()`. Texture memory ≤ ~64 MB total (plates at 2× target resolution, compressed).
- Sparse ambient life in plates, *static*: water stain, a cobweb. Optionally **one** looping ambient element per zone (a drip), deterministic and clearly environmental.
- Speech bubble restyle (authoritative utterances only; keep TTL and sequence logic).

---

## 6. Model / tooling allocation

| Work | Who |
|---|---|
| Art direction, this spec, gate reviews vs spec, integrity attribution review | **Opus-class** |
| Phase 0 edits, harness, plate integration, rig plumbing, state machine coding, tests, UI layout | **Gemini / cheap coding model** |
| Concept exploration (creature sheets, key frame, object sheet) | **Image-generation model** (provenance recorded; style words only, never "Creatures/Norn") |
| Picking the concept, taste veto, "does this feel like a place?", production method choice, any paint-over | **Human** |

- **Should Gemini invent the visual direction?** No. Left alone it converges on exactly the current look: tidy procedural vector + cute mascot + sparkles. That's what produced commit `5bdc83a`.
- **What should Gemini implement?** Everything in Phase 0. Phase 2 plumbing against frozen assets and this spec. Tests and validators. The screenshot harness. Mechanical refactors (deduplicating the 4× repeated offset math into one pose struct).
- **Minimum expensive involvement:** three touchpoints. (1) This spec. (2) Phase 1 gate: review the concept sheet and key frame against §4. (3) Phase 2 gate: review harness screenshots plus a diff-level integrity attribution. About 3 sessions total; everything else is cheap.

---

## 7. Top 5 immediate actions

1. **Delete the hop and the squash spring; drive gait phase by distance travelled.** Biggest feel win per line of code.
2. **Remove the leftover affect signals** (sweat/squint, blush, sparkles, `zZz`, fixed smile) and add tests that keep them out.
3. **Clear the player view:** slim toolbar, collapsed talk bar, shelf out of the world, zoom to 80–90 px/m with two-axis follow.
4. **Build the screenshot harness**, so every later step is reviewed from images, not descriptions.
5. **Commission/generate one habitat key frame + creature profile sheet** against §4, with provenance, before any Phase 2 code.

---

## 8. What I would tell the next implementation model

```
You are implementing a visual redesign of the Mochi terrarium (Godot 4.6, GL Compatibility).
Read docs/visual_redesign_art_direction.md §4 and §5 first. You do not make aesthetic decisions;
when the spec is silent, choose the stiller, plainer, more physical option and leave a TODO.

Hard rules:
- Never change backend semantics, protocol fields, topology coordinates, or tests' intent.
- Every animated channel must be driven by an authoritative field from the snapshot
  (position/velocity/motor_mode, attended_target_id, action_status+action_event_seq,
  fatigue/energy, is_touching, last_utterance_seq). If you cannot name the field, delete the motion.
- Object visuals depend only on shape, color, size, is_movable, is_held. Never read kind,
  is_edible, nutrition, names or ids for rendering.
- No hop, bounce, squash spring, idle bob, sparkles, halos, hearts, sweat drops, blush,
  zZz, smiles, or in-world text labels. Stillness is the default.
- Gait phase advances by distance travelled, not time. Creature faces travel direction.
- Keep validator introspection properties working; add tests for anything you remove.
- CPU only. No new dependencies. Assets go in terrarium/art/ with PROVENANCE.md entries.
- After each step, run pytest + the Godot playtest validator, regenerate harness
  screenshots, and report what changed visually with the image paths.

Start with Phase 0, items 1–7, in order. Stop and ask for review after Phase 0.
```

# Phase 1 concept round v1: reviewer notes (gate input, not a decision)

Generated 2026-10-16. There are 3 variants per brief, using the verbatim brief text from `art/concepts/briefs/`.
Generator: Antigravity CLI `generate_image` tool. It is Google's image service, but the tool does not report the underlying
model. The direct Gemini API key was at quota (HTTP 429). Each file is listed in `provenance.jsonl`.
**Status: concept/reference only.** None of these is a shipping asset.

Contact sheets: `v1/contact_habitats.png`, `v1/contact_creatures.png`, `v1/contact_objects.png`.

## Habitat keyframe (brief 01, with `art/guides/guide_idle_follow.png` as layout reference)

| file | verdict | notes |
|---|---|---|
| habitat_v1 | **candidate champion** | Reads as a *place*. Nest sunk into the floor, root-stairs with mass under them, flagstone hall with a water seep, thick planting shelf, back wall with niches, hazy deep openings, lamp key light upper right, dark foreground silhouettes at the frame edges. The walk-line layout matches the guide. Defect: the guide's red/orange lines are painted into the image, so the reference copy must be cleaned. The shelf is carried on one post and a beam, which is acceptable as timber mass. |
| habitat_v2 | reject | Raw guide bands (white/grey slabs) leak into the painting. |
| habitat_v3 | reject | Same leak, plus grey guide background visible around the frame. |

Against §4.D: enclosure, mass, density and layering are all satisfied in v1. This is the first image in the project that answers "looks
worse than Creatures". It does not copy the reference game: there is no machinery level, and the palette and architecture are different.

## Creature sheet (brief 02)

All three variants converge on one design: a low loaf body, tapering tail, small side-set eyes, feathery fronds instead of ears,
and a natural ochre coat with a reaction-diffusion-like pattern. No smile, no blush, no big glossy eyes. Phenotype variants map
cleanly to existing genome fields (`ear_shape` tuft/round/floppy → feathery/rounded/drooping fronds; `tail_shape` puff/curled; coats).

| file | verdict | notes |
|---|---|---|
| creature_v2 | **candidate champion** | Most horizontal and least mascot-like. Its profile is the best match to §4.C proportions. |
| creature_v1 | alternate | Good variants. The body is shorter and more rabbit-like. |
| creature_v3 | alternate | Has the walk key poses (contact/passing), which are useful as rig reference. Some frames are rabbit-like. |

Risk to decide at the gate: at 40 px the silhouette reads as "rabbit with feather ears". Either accept that (endearing, legible), or push the
strange axis further in round v2 (e.g. longer neck, frond shape less like rabbit ears, an extra pair of small forelimbs per §4.C).

## Object sheet (brief 03)

| file | verdict | notes |
|---|---|---|
| objects_v3 | **candidate champion** | Matte, consistent light. Within each row, the shapes are identical across pigments, which satisfies the category-honest rule. |
| objects_v2 | alternate | Similar result, rendered on a grey ground. |
| objects_v1 | alternate | Includes painted grid labels ("1a" …), so it is reference only. |

Category-honesty check (§4.E):
- **Blocks** are good: their material is ambiguous, and they read as neither rock nor food.
- **Seed-stars** read as starfish or urchin tests. They are strange and not food-like, so this is acceptable.
- **Pods and leaves** read as *fruit/herbs for every pigment*. The look does not vary with hidden affordance (honest), but it tells the
  *player* "circles and triangles are food", while the curriculum has red/green circles/triangles as food and other combinations not.
  Decide at the gate whether that player-side bias is acceptable. If not, ask round v2 for a pod family that is less fruit-like (seed capsule, gall).

## Open decisions for the human gate (bible §5 Phase 1)
1. Pick champions: the reviewer suggests habitat_v1 / creature_v2 / objects_v3.
2. Creature "strange" axis: accept the rabbit-adjacent silhouette, or run a v2 round.
3. Pod/leaf food-read: accept, or run a v2 round.
4. Production method (bible §5 Phase 1 item 4): (a) paint-over of AI concept into layered plates, (b) Blender kitbash prerender,
   (c) commission an illustrator. Generated images stay reference-only under every option until licensing is recorded in
   `docs/licensing_third_party.md`.

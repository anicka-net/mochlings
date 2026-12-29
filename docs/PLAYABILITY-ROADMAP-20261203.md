# Playability Roadmap: From "Stand and Stare" to a Loop Worth Watching
**Date:** 2026-12-03
**Status:** Proposal for review, not an implementation authorization
**Author:** Vibe (Le Chonk), synthesizing the existing playability record

---

## 0. What this is

A consolidated, phased plan for making the default play session genuinely fun, built on top of the existing playability work:

- [Playability audit (2026-10-26)](PLAYABILITY-AUDIT-20261026.md) — three ranked findings
- [Activity diagnosis (2026-10-29)](ACTIVITY-DIAGNOSIS-20261029.md) — why Mochlings stand and stare
- [Playability release (2026-11-14)](PLAYABILITY-RELEASE-20261114.md) — engineering fixes that made it end-to-end playable
- [Causal sandbox proposal (2026-11-27)](PLAYABILITY-CAUSAL-SANDBOX-PROPOSAL-20261127.md) — player-authored environments
- [Alignment vet ideas (2026-11-28)](PLAYABILITY-ALIGNMENT-VET-IDEAS-20261128.md) — emergent quirks as gameplay

This document does not duplicate those. It sequences them into a concrete path from the current state to a satisfying play loop, and adds the pieces that are still missing.

---

## 1. The core problem, stated plainly

The science is solid. The play is not yet. The [activity diagnosis](ACTIVITY-DIAGNOSIS-20261029.md) proved the creatures are not broken — they are gated, hungry, and confused by a frozen-controller/world mismatch. But from a player's seat, the first 10 minutes read as:

> "I paired two Mochlings, a baby appeared, and now everyone is standing still. I hand-fed the baby once and it worked, but the baby never learned to feed itself. I don't know what to do next."

The missing ingredient is a **core loop with visible stakes and satisfying feedback**: something the player does → something visibly changes → the player wants to do it again.

---

## 2. Design principles for the plan

1. **Player agency first, creature autonomy second.** Until the binding/memory work matures, fun must come from what the *player* can do and see, not from waiting for the creature to learn.
2. **World reacts visibly.** Every player action should have an immediate, legible consequence in the world (not just in a debug panel).
3. **Three depths** (from the [spec](../project_mochi_spec_v0.1.md)): pet mode (default, readable, cute) → naturalist mode (inspection panels) → scientist mode (full telemetry). Don't mash them together.
4. **Honesty over theater.** No fake emotions, no scripted cooperation, no hidden scores. If the creature is confused, let the player see *why* — that's the game.
5. **Build on what exists.** The garden, the motor adapter, the family demo, the save/load — these are foundations, not things to replace.

---

## 3. Phased plan

### Phase 1 — "The first 10 minutes must not feel broken" (1–2 weeks, presentation + small mechanics)

**Goal:** eliminate the "stand and stare / looks broken" impression. No brain changes.

| # | Change | Why | Effort |
|---|--------|-----|--------|
| 1.1 | **Visible exhaustion state on the creature itself** — a "Zzz" overlay, color shift, or progress ring when the physiology gate is active, with a plain-language label ("recovering...") | The [activity diagnosis](ACTIVITY-DIAGNOSIS-20261029.md) showed 70% of a newborn's life is gated. Right now it's invisible except in F1. | Small (Godot scene + one IPC field already exists: gate status) |
| 1.2 | **Needs indicator above each creature** — small hunger/energy bars that change color as they deplete, visible without opening any panel | Stakes become visible before hitting zero. The care card numbers exist but require selection. | Small (Godot HUD) |
| 1.3 | **Satisfying hand-feed feedback** — when the player hand-feeds (F6), show a brief, juicy success animation on the creature (hearts, glow, happy wiggle) plus a "+energy" float. Optionally write a *caretaker-tagged* memory so the Memories counter visibly ticks. | Hand-feeding is currently the only satisfying action; make it *feel* satisfying. The [newborn memory provenance](NEWBORN-MEMORY-PROVENANCE-20261027.md) rule forbids fake self-eat memories, but a caretaker-tagged memory is honest. | Medium (animation + one memory write path with provenance tag) |
| 1.4 | **Target stickiness (motor-level)** — once a creature commits to an APPROACH target within 3m, lock the target for 5–8 decisions so it actually arrives instead of oscillating | The [playability audit](PLAYABILITY-AUDIT-20261026.md) Finding 2 measured 0.16–0.53 net-displacement efficiency. This makes movement look purposeful without touching the brain. | Medium (motor/physics layer only, no neural change) |
| 1.5 | **Fix the "Hunger 8% is good" confusion** — invert or re-label the hunger display so higher = better-fed, or add a plain-language word ("well-fed", "peckish", "hungry", "starving") | Documented confusion in [PLAYING-TODAY](PLAYING-TODAY-20261029.md). One-line UI fix, big comprehension win. | Tiny |

**Exit criteria:** a first-time player can launch, pair, watch a birth, see the baby's state at a glance, hand-feed with satisfying feedback, and see the baby move with purpose. No more "is it broken?"

---

### Phase 2 — "There is something to do" (2–4 weeks, core loop)

**Goal:** give the player a reason to keep playing past the first birth.

| # | Change | Why | Effort |
|---|--------|-----|--------|
| 2.1 | **Birth / lineage reveal moment** — when a newborn appears, show a side-by-side of both parents' and the baby's inherited traits (coat pattern, metabolism allele, recovery allele) with a "what will it be like?" framing. Add a generation counter and a simple family tree view. | Breeding is the spec's core fantasy and the most inherently satisfying loop. The [family demo](DEMO-FAMILY-20261022.md) already produces births with inherited alleles; make the reveal *feel* like an event. | Medium (UI panel + lineage data already exists) |
| 2.2 | **Garden as a visible cycle** — expand the [garden build](GARDEN-20261031.md): more renewable food sources, visible depletion/regrowth states, maybe a resting spot. Let the player place/adjust bushes. | The [causal sandbox proposal](PLAYABILITY-CAUSAL-SANDBOX-PROPOSAL-20261127.md) Direction A. Visible world cycles = something to watch and tend. | Medium (extends existing garden module) |
| 2.3 | **One interactive sandbox toy** — a pushable block or a simple dispenser that the creature can move/trigger and that visibly changes the world (blocks a path, drops food). | Gives the player something to *build with*. Even random pushing is fun to watch when the world visibly reacts. | Medium (physics already supports push; needs a world-mechanic trigger) |
| 2.4 | **A simple goal/quest card** — e.g. "Help the newborn eat on its own once" or "Have 3 healthy Mochlings". Not a hidden score; an explicit, optional checklist the player can see and dismiss. | Gives direction without scripting. The [playtest kit](PLAYTEST-KIT-20261028.md) question 6 ("what did you want it to do?") shows players need goals. | Small (UI card + a few world-event hooks) |

**Exit criteria:** after the first birth, the player has at least two things to do (tend the garden, pursue a goal) and one thing to look forward to (next birth / lineage reveal).

---

### Phase 3 — "I want to understand them" (4–8 weeks, depth and personality)

**Goal:** make the science *playable*, per the spec's naturalist/scientist modes.

| # | Change | Why | Effort |
|---|--------|-----|--------|
| 3.1 | **Plain-language captions on the F1/F2 panels** — alongside the raw telemetry, add one-line interpretations ("It retreated from the berry — it has no memory of eating one yet"). | The [alignment vet ideas](PLAYABILITY-ALIGNMENT-VET-IDEAS-20261128.md) idea #1 (detective loop). Makes inspection rewarding, not just diagnostic. | Medium (caption templates driven by existing telemetry fields) |
| 3.2 | **Memory viewer as a story** — show engrams as a timeline of "things that happened" with outcome tags (success / rejected / caretaker), not just vectors. | Episodic memory is the creature's personality. Making it readable turns "watching memories form" into gameplay. | Medium (F2 panel redesign) |
| 3.3 | **Opt-in "Mochling Clinic"** — a structured mode presenting one creature's real, reproducible quirk and asking the player to diagnose and (reversibly) intervene | [Alignment vet idea #5](PLAYABILITY-ALIGNMENT-VET-IDEAS-20261128.md). Longer-term; depends on control-lab tooling. | Large (needs snapshot/replay + steering) |

**Exit criteria:** a player can spend 30+ minutes because they're invested in understanding and caring for specific individuals, not just because the UI is pretty.

---

## 4. What we are deliberately NOT doing (yet)

- **No new model training or checkpoint promotion.** The frozen mvp-0.11 + motor adapter is the runtime; this plan works within it.
- **No scripted cooperation, fake emotions, or narrative wrappers.** Per AGENTS.md and the spec's "no consciousness theatre" rule.
- **No replacing the brain with heuristics.** The creature stays a real neural organism; we only add presentation and world mechanics around it.
- **No population explosion as a fun fix.** Six residents is a parallel effort, not a substitute for a loop.

---

## 5. Suggested order of implementation

1. Phase 1.5 (hunger label) → Phase 1.1, 1.2 (visible states) → Phase 1.3 (hand-feed juice) → Phase 1.4 (target stickiness)
2. Phase 2.1 (birth reveal) → Phase 2.4 (goal card) → Phase 2.2 (garden) → Phase 2.3 (sandbox toy)
3. Phase 3.1 (captions) → Phase 3.2 (memory timeline) → Phase 3.3 (clinic, later)

Each phase is independently mergeable and independently testable with the existing [playtest kit](PLAYTEST-KIT-20261028.md) observation sheet.

---

## 6. How to measure "fun" without fooling ourselves

- Use the existing [PLAYTEST-COZY-V3](PLAYTEST-COZY-V3-20261031.md) seven-question sheet, especially question 7 ("does it feel meaningful?").
- Add one new question to every playtest: **"What did you want to do next?"** — if the answer is "nothing / I don't know", the loop is not there yet.
- Track the activity metrics from the [activity diagnosis](ACTIVITY-DIAGNOSIS-20261029.md) as proxies: exhaustion-gate share, meals per 100 free decisions, net-displacement efficiency. They should move in the right direction as we ship.
- Human playtest only — no automated run substitutes, per the repo's own rule.

---

## 7. Open questions for discussion

1. Should Phase 1.3 write a caretaker-tagged memory on hand-feed, or keep memory strictly self-sourced? (Scientifically cleaner without, but feels deader.)
2. Is target stickiness (1.4) acceptable as a motor-layer heuristic, or does it violate the "no scripted behavior" invariant? It is a motor cadence fix, not a decision override — but worth an explicit ruling.
3. Do we want goal cards (2.4) to be diegetic (a "to-do" nest note) or UI (a quest panel)?
4. How does this interact with the [causal sandbox proposal](PLAYABILITY-CAUSAL-SANDBOX-PROPOSAL-20261127.md)? Phase 2.2/2.3 overlap with its Direction A — should they be one effort?

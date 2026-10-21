# Playable demo focus — 21 October 2026

Anna wants something well playable to show next week. Research fitting and new
experiments are paused. This is a proposed demo scope for discussion, not a claim
that the acceptance checks below have been completed. Exact day, audience and
target machine/platform are still to be confirmed.

The existing game already has a painted multi-level habitat, a visible creature,
caretaker pointing/touch/object placement, food and toys, day/night rest, episodic
memory and optional science panels. Keep that foundation and the tested default
MVP-0.11 checkpoint. Experimental dialogue remains opt-in; fluent conversation
must not be the demo's main promise. No new model is needed to make the existing
interaction legible and pleasant.

## Proposed five-to-ten-minute experience

**Help one creature settle into its habitat, then discover what it remembered.**

1. Start in a calm, readable view with one clear invitation to interact. Let the
   player place an object or offer food immediately, without opening a lab panel.
2. Let the player point, move an object and offer a different object. Show actual
   attention, movement and interaction outcomes clearly enough that the player
   can understand the effect of their action. Choose the final sequence through
   a short human playtest rather than promising a scripted creature response.
3. Make rest and the passage of a day understandable. The creature can remain
   autonomous; the player should know how to help and what is happening.
4. Offer an optional “what did it remember?” moment through the existing memory
   viewer. F3's detailed decision timeline is a presenter/developer aid. It records
   real events and can help explain them; it does not prove an internal causal
   explanation, online neural training, feelings or general reasoning.
5. End with a reliable save/resume or quick restart, so the presenter can hand
   the demo to another person and recover without a terminal intervention.

## Proposed priorities before adding features

| Priority | Deliverable | Acceptance check |
| --- | --- | --- |
| First | A dependable start on the actual demo machine | Launch offline from one documented command/shortcut; no missing model/assets; recover from a fresh start. |
| First | A legible first minute | A new player can find the creature, place an object and understand the basic controls without the presenter operating the mouse. |
| First | A short repeatable interaction loop | Ten minutes of feeding, moving objects, observing, resting and restarting without stuck input, unexplained state changes or crashes. |
| Next | Clear feedback and pacing | A player can distinguish “my command was received,” “the creature noticed,” and “the creature acted.” Keep decorative animation honest. |
| Next | A memorable reveal | Inspect one actual memory/event from that play session; explain the finite mechanism without relying on experimental free-form speech. |
| Final | A rehearsal and recovery kit | Two full rehearsals on the target machine; pinned baseline/save, launch instructions and a short local recording as fallback. |

Potential UI work should follow the first human playtest: a smaller player-facing
control set, brief contextual help, clearer object affordances and camera/scale
adjustments are candidates, not an automatic redesign. The current inspector is
useful tooling; more telemetry alone will not create a compelling play loop.

## Decisions for discussion

- Is the main draw caring for a creature, discovering its learning/memory, or a
  short guided combination? The proposed combination gives the current mechanics
  a beginning and a payoff without adding another subsystem.
- Will the audience play unaided, or watch a narrated demonstration? That changes
  onboarding and how much of F1/F2/F3 belongs in the normal flow.
- Which platform and date must work? Do packaging and offline setup first if the
  demo machine differs from the development machine.

No breeding, second creature, new training, new simulation architecture or public
release is assumed for next week's demo. Keep those outside the critical path.

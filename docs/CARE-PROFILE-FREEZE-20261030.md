# Care-profile freeze (2026-10-30)

**Decision recorded on 2026-10-30 by Anna.** During the binding study that follows the training experiment,
world pacing is frozen:

- **`cozy-v3` stays an opt-in research profile.** Its authored constants keep the values set on 29 October 2026
  and must not be edited: `movement_expense_scale = 0.6`, `exhaustion_recovery_energy = 0.0045`,
  `exhaustion_exit_energy` unchanged from the shared constant. It is reachable only by naming it on the command
  line (`--care-profile cozy-v3`).
- **`cozy-v2` stays the default** for the prepared family demo; `legacy` stays the default otherwise. No profile
  resolution logic changes.
- **No further physiology tuning or gameplay rebalance** while the study runs. Not the exhaustion gate, not the
  expense scales, not nutrition, fatigue or curiosity dynamics, not the rest reflex, not the day cycle.
- Historical profiles (`legacy`, `cozy-v1`, `cozy-v2`) keep their original constants exactly, so any previously
  captured replay stays valid.

**Why.** A care profile only scales authored pacing numbers — it is not a neural input and grants no new
behaviour — but it does change how many decisions a body gets before exhaustion, and therefore what a capture
contains. Freezing it removes pacing drift as an explanation for anything measured in the binding work.

**Enforcement.** `tests/terrarium/test_care_profile_freeze.py` pins the constants, the default profile names, the
opt-in ordering, the shared expense scale and the nonlethal gate. Those tests fail if a constant is edited during
the study; that is the purpose of a freeze.

**Open question this freeze does not answer.** The `cozy-v3` freeze question from the activity audit — whether the
gated stillness reads as tired-stillness or broken-stillness to a human observer — still has no answer, because
no human playtest has happened. Freezing the constants does not decide that question.

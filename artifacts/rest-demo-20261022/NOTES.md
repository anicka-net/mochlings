# Rest/pacing engineering artifacts

Base: be00573. Read `PROTOCOL.md` for the acceptance target frozen before
integration. Training and research sweeps remained paused.

Reproduce from repository root with the usual offline CPU environment:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
 .venv/bin/python artifacts/rest-demo-20261022/play_rest.py
```

This explicitly changes the old genuine newborn save's WORLD profile to cozy-v1
before stepping. New family launches select cozy-v1; old saves otherwise stay
legacy. This is a scripted player moving existing food and hand-feeding, not a
human playtest or autonomous-policy benchmark. The previous218-feed check uses
the same save and caregiver rules. Gates passed with11 assisted feeds, real
rest/sleep/consolidation for each actor, no depletion and midpoint reload equality.
`scripted-cozy-first.json` and `scripted-cozy-care.json` match except wall time;
`repeat-check.json` records the comparison. Wall times under concurrent local
verification are not evidence of performance improvement.

`legacy_sleep.py` / `legacy-sleep-eligibility.json` record450 steps/180 simulated
seconds under the old profile. Every actor had241 night ticks and zero night/nest
ticks. `sleep-positive-control.txt` shows the existing controlled night/nest WAIT
case still consolidates once. This separates eligibility from broken bookkeeping.

`capture_rest.py` restores the genuine committed `sleeping-family.json`, runs
the actual Godot client over TCP and captures normal/F1/F3 views. It requires
Godot/Xvfb and local socket access. `capture-final.txt` and `capture-receipt.json`
record the actual frame. `sleeping-decision.json` is the actual seven-dimension
child audit from the final run. Final images in docs/images are actual1280x800
renders; sidebar bounds also fit within720 vertical pixels. Gemini's earlier
synthetic renders remain in its worker checkout and do not supply these images.

Negative attempts and review:

- `backend-review-before.txt`: missing profile/multiplier in audit configuration;
  incoherent rest state accepted on restore. Root fixed explicit audit metadata,
  strict flags/counters/profile/motor coherence and staged rejection.
- `ui-review-before.txt`: legacy snapshots retained old sleep/rest flags. Root
  corrected field defaults and physical pose source, and wrapped sidebar text.
- `full-before-snapshot-assertion-fix.txt`:660 passes, two old exact-field
  assertions failed. Tests now explicitly include the four additive state fields
  and check their legacy defaults; legacy fixture remains unmodified.
- `capture-before.txt`: the first live capture checked F3's oldest row as if it
  were newest; assertion left the window until the90-second timeout. The corrected
  latest-row check and all captures passed. No product behavior was substituted.
- One focused invocation used an incorrect test function name and ran no tests;
  it was corrected before the negative UI check. Final suite passed662/4 xfailed.
- Both GLM/Vibe invocations reached local token caps with no tests delivered.
  Backend code was a draft. Root implemented tests, reviewed/fixed it and ran
  full validation. The resumed long context spent3.5M input tokens on4.9K output;
  future bounded follow-ups should use a fresh small context with exact files.
  This is an orchestration/budget observation, not a model-capability conclusion.

Provider metadata in `provider-receipt.json` is whitelisted only. Actual allowance
balance is unverified. Existing allowance only: no purchase, provider fallback,
GPU job, new dependency or public publication. Native exports/configs/transcripts
remain local in /tmp/mochi-rest-20261022 and provider logs. Console copies here
normalize trailing whitespace; original local command outputs are unchanged.

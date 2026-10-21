# PR16 review and repository consolidation — 21 October 2026

Anna requested locating GLM/Vibe's work, reviewing PR16 and merging it if sound,
then consolidating the repository and prioritizing a playable demo for next week.
Research fitting and new experiments are paused. The private destination was
verified as `anicka-net/mochlings` before remote mutations. No branches, scratch
files or valuable local data are deleted by this integration.

## What reached the remote

- PR15 already merged the protocol v1.4 learning-plane backend as `c62874c`.
  The older `learning-plane-mvp-0.14` branch's backend implementation matches
  those merged source files, including the deep-copy snapshot repair.
- PR16 contains three commits: `3d84d79` adds the F3 panel/validator; `98e79de`
  wires the scene, toolbar, F3/F4 controls, CI and documentation; `0cd9200`
  updates conversation-validator stubs for the new wiring. Review head was
  `0cd9200e6b70e5d7f156fef72e5bf1cc5cf9b632`. Both GitHub CPU/Godot jobs passed.
  Anna reports using GLM through Vibe for this work; Git author metadata alone
  does not identify the generating model.
- PR16 was merged after review as `e0fe09b621ce9438fb751fee4939571d4c1c9561`.
- PR14's source head `5661531` holds the body/context research, complete cache
  preparation, recorded attempts and the history-count metadata helper fix.
  It changes no selected model/checkpoint and launches no training. Its source
  and numerical evidence were validated previously; this integration adds the
  reviewed current main before another complete test run.

PR14 carries the combined integration, this review record and the
[proposed demo focus](DEMO-NEXT-WEEK.md). Actual final remote merge/check identities
belong in the live repository handoff rather than predicting a merge hash here.

## Review and executed evidence

Local code inspection traced the protocol fields through the main scene,
controller, inspector and existing render/input paths. It found no blocking
correctness issue in PR16. The panel has no command/cognition write path, starts
hidden and preserves proposed-action versus validation-status distinctions.
The bounded backend history and signature check limit redraws; a full history
uses a scroll container within the window. Potential usability changes, such as
newest-event navigation and a simpler player toolbar, belong in the demo playtest
rather than being invented as merge blockers.

Executed on the PR16 source head:

- Focused backend/panel/conversation tests: **13 passed in 7.02 seconds**.
- Existing isolated real Godot/Python playtest: network UTF-8/reconnect/frame
  checks and all 14 pointer/presentation/camera checks pass. It owns its temporary
  backend, port and Xvfb display; no existing service is interrupted.
- Additional local probe instantiates the real `main.tscn`, replacing only network
  transport with an inert stub. Real F3/F4 events show/hide the expected panels;
  the Learning button tracks visibility. A full 32-decision payload remains
  inside the 1280×800 window: panel 544×380, scroll 516×332, content 508×3674;
  Help ends at x=745. No toolbar overflow or unscrollable timeline observed.

The local Godot version is 4.6.2; GitHub checks use pinned 4.6.3. The rendered
playtest reports the existing unsupported-V-Sync warning. Headless editor import
under the restricted sandbox reported local listener denial; the actual scene
probe still completed. Neither is evidence of a failed gameplay assertion.

An independent Gemini Flash pass was prepared under the
[`codex-review` skill](/home/anicka/.agents/skills/codex-review/SKILL.md), with
`gemini-3.8-flash-high` verified in the live CLI catalog. Automatic approval review
rejected exporting private source to that service. **No review inference/source
transfer occurred.** No alternate provider or indirect route was attempted.
This review is local and has no claimed external second-opinion result.

Logs, the disposable layout-probe source and combined-suite output are retained
locally under ignored `artifacts/integration-20261021/`. The temporary real-client
workspace is named in the playtest log. Screenshots were visually inspected;
mechanical checks are not a substitute for a new player's usability test.

## Combined validation

The full CPU suite, including the real Godot visual harness, passed on integration
`9ca0f9b` (PR14 plus reviewed main/PR16): **540 passed, 4 xfailed in 102.56 seconds**.
Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q --durations=15`.
No tests were deselected. The four expected failures are pre-existing. Subsequent
local changes are documentation only. The final PR14 CPU/Godot CI and main-head
checks are separate validations, recorded in the live handoff after completion.

## Provenance and next priority

Frozen research protocols and old manifests remain unchanged. Reproduce each
study at its original frozen Git revision with the preserved local inputs;
merging the new backend intentionally changes current source hashes. Do not
rewrite old hashes to make an archival experiment appear current. The 91-report
history remains a record of research attempts, not 91 accepted gameplay features.

Default MVP-0.11 stays selected; dialogue-20261011 stays opt-in. Bank 94000 remains
consumed, 86000/87000 unscored and 22000 hash-only. No fit, new experiment, paid
inference, service interruption, public release or model upload is part of this
consolidation. The separate `mochlings-agy-care-diagnostic` worktree's unexplained
`terrarium_context_comparison.py` is preserved without absorbing it.

The next workstream is a playable demo: clarify audience/platform/day, run the
first short human playtest and prioritize launch reliability, readable interaction
feedback and a coherent care/memory loop. See the proposal for acceptance checks.

## Late-arriving review repair

A final fetch after the PR14 merge found `c93aa80` on the old PR16 source branch.
It fixes two valid Copilot findings not incorporated by the already-closed PR16:
the hardcoded verb list omitted PUSH and could show a false flat-trace caption;
long decision/engram text was clipped. The initial local review missed these.
Both failures were executed against the old code, then passed against the
imported fix. A rendered long-text regression was added. The small follow-up
integration is documented in [the fix log](PR16-FIXES-20261021.md), with its own
final-head CI gate; retain the earlier review/results above as historical facts.

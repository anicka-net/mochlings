# Vibe / agy readiness — 21 October 2026

Follow-up: [22 October shared-world checkpoint](DEMO-SHARED-WORLD-20261022.md)
records completed cognition ownership, real headless multi-actor stepping and
current remaining gates. The entries below retain the first checkpoint history.

Anna authorized testing both harnesses, then starting the talk-demo implementation
if they work. Agent-side automatic tool approval is allowed for the delegated
work. Host approval and provider-spending boundaries still apply.

## Executed checks

| Route | Check | Observed result |
| --- | --- | --- |
| Vibe 2.26.1 | CLI flags/version | Available; supports model selection through `VIBE_ACTIVE_MODEL`, prompt files, task output directories, time/token limits and `--auto-approve`/`--yolo`. |
| GLM alias `glm-5-3` | Text smoke after explicit allowance approval | Passed; resolved `zai-glm-5-3` through Mistral, estimated cost $0.0094076. |
| GLM / Vibe legacy harness | Read fixture and write sum/count/tag JSON | Passed; exact result, estimated cost $0.0287744. |
| agy / Gemini 3.8 Flash High | Fixed text smoke | Passed; exact requested marker returned. Runtime log selected `Gemini 3.8 Flash (High)`. |
| agy / Gemini 3.8 Flash High | Native image read plus tiny JSON edit | Image tool read succeeded, but the run did not emit the result file before manual interruption. Incomplete, not a passed edit test. |
| agy / Gemini 3.8 Flash Low | Same native image/edit task with exact JSON schema | Passed in 8.8355 seconds; correctly identified a red circle on the left and blue square on the right and wrote the expected JSON file. Runtime log selected `Gemini 3.8 Flash (Low)`. |

The diagnostic image was generated deterministically in a temporary directory;
no private repo source, personal data or model-generated assets were needed.
Sanitized receipt is retained locally at
`artifacts/harness-readiness-20261021/receipt.json`. Native CLI logs and account
configuration are not copied into the repository.

## Invocation findings

- agy `--mode auto` is unavailable for this account and falls back to its default
  mode. The successful edit test used `--mode accept-edits --sandbox` with the
  user-authorized `--dangerously-skip-permissions` flag.
- Explicit mode selection should not be combined blindly with
  `--disable-slash-commands`: the CLI warned that plan mode had no effect in the
  initial text-only test. Pin/check the selected model in runtime metadata.
- Use the Low-effort Gemini variant for simple visual/tool smoke tasks. One
  stalled High-effort run does not establish that High is generally broken.
- Initial automatic approval rejected a proposed spending ceiling. Anna then
  explicitly authorized use of her existing Vibe allowance (approximately $50,
  balance not independently verified); the retried tests passed. No purchases
  or paid fallback providers are authorized.
- Vibe's unified CLI rejected `--time-limit` before inference on one edit test.
  The same model/provider passed with `--legacy-harness`. Pin `VIBE_CLI=python`
  and `VIBE_ACTIVE_MODEL=glm-5-3` for the bounded implementation task.


## Initial implementation assignments

Both text/tool harness checks passed. GLM starts package A in the isolated
`demo/actor-backend-20261021` worktree, with a bounded $10 estimated-cost ceiling
from the existing allowance. Gemini Flash Low starts the selector and actual
screenshot inspection in `demo/creature-ui-20261021`. Shared contract:
`DEMO-ACTOR-CONTRACT.md`. Codex reviews, tests and integrates their output.
Asset generation has not been tested or requested for this first slice.

## First implementation checkpoint

The first backend attempt stopped on Vibe's cumulative token limit after source
inspection: 513,121 input/output tokens, $0.7218794 estimated, no edits. This is
a task-sizing/harness limit observation, not evidence of GLM coding failure.
The continuation narrows scope to per-creature physical-state ownership, uses
the saved conversation and allows up to 3,000,000 cumulative tokens under the
same $10 estimated ceiling. Broader multi-actor stepping follows verified state
ownership. Full unchanged terrarium baseline: 206 passed in 82.69s.

An initial sandboxed baseline run failed because socket send operations were
blocked (`PermissionError` in an MCP test). The host-access rerun passed all
206 tests; no source fix was needed for that environment failure.

Gemini's selector task finished successfully. Independent Godot review reproduced
an explicit unknown-ID fallback defect, then corrected it plus keyboard focus,
selected-toggle state and duplicate IDs. The component's headless validator and
existing learning panel checks pass (4 Python checks, including real Godot).
It remains unwired until actual multi-actor transport exists. Gemini is now
checking which inherited appearance parameters the painted rig really renders;
asset generation and new art remain outside these first tasks.

## Reviewed first slices

The resumed GLM task finished normally, resolved `zai-glm-5-3` through Mistral,
and reported $3.7647592 for the continuation. Including the $0.7218794 first
attempt and both smoke calls, total reported Vibe cost is **$4.5248206**. These
are CLI estimates, not an independently checked invoice or allowance balance.
No purchase or alternate provider was used.

Backend commit `dbb6efe` introduces `CreatureState` and legacy habitat accessors;
brain/memory/context/scheduling still belong to the single session. No second
actor, new IPC/save version, genetics or birth is claimed. Codex removed a
vacuous test assertion, added direct mutable-state/physiology isolation checks,
and made the failed-load test inspect public position/tick accessors rather than
storage layout. Focused reviewer checks: 45 passed in 8.30s. Independent full
backend suite: 548 passed, 4 expected failures in 114.35s. Exact baseline parity:
192 physical snapshots across two profiles and two seeds, all matched.

The reviewed selector (`4c7dfb6`) is included in Godot CI and is intentionally
unwired until real actor envelopes exist. The appearance audit's independent
61-test run establishes source/test contracts; rendered trait differences and
family composition remain unverified. Both workers have finished; their raw
exports/notes stay local. Next backend slice is explicit per-actor cognition
ownership, then one-world multi-actor stepping and transport/save migration.

Final combined-main CPU/Godot verification after integration and reviewer
refinements: **549 passed, 4 expected failures in 103.71 seconds**. No worker is
left running. Research fitting stays paused; the next implementation gate is
actual independent cognition and shared-world stepping.

## Private push transport correction

GitHub rejected the initial HTTPS push because the existing token has `repo`
scope but no `workflow` scope; existing SSH authentication was unavailable.
No credentials or scopes were changed. The complete original commit graph is
preserved locally as `archive/demo-integration-20261021` (tip `6e25cb1`). Final
integration is a normal new commit above remote main with the same reviewed
code, and with the selector's Python wrapper moved into
`tests/terrarium/test_learning_plane_ui.py`, already run by the existing Godot CI
job. The workflow file remains unchanged from remote. References above to
original commits identify preserved development provenance, not final ancestry.

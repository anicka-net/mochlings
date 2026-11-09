# Integration manifest — `integration/organism-foundations-20261109`

**Base** `origin/main` = `a73c5fe6ce50d70a3e6d6dff7770b3e5a06b38bf` (PR #44 merge, 2026-11-09).
`main` is untouched by this work. Nothing was force-pushed, no branch was deleted, and no
existing pull request was merged or closed. Each source branch below remains as recorded
provenance.

| PR | source branch | original head | disposition | integration commit | what was absorbed |
| --- | --- | --- | --- | --- | --- |
| #39 | `design/living-lab-l0-20261102` | `68cacbe2` | integrated, then corrected in place under §3.5 of the L0 document | `781f8c3` (merge) · `2c1d8cb` (correction) | the L0 contract, reconciliation, L1a plan, six recorded fixtures, the reference assembler and verifier, the GEMINI brief, the concept art |
| #41 | `visual/living-lab-card-prototype` | `3a12fed4` | integrated, then corrected in place | `46a4b53` (merge) · `2c1d8cb` (correction) | the Godot explanation-card prototype and its headless test suite |
| #42 | `research/h2-memory-ablation-20261104` | `669d4e60` | research record absorbed; measurement corrected; **no runtime change** | `d0893a4` (merge) · `e6a0ec3` (harness + corrected evidence) | the H2 protocol, harness, original results and the garden-H2 document |
| #34 | `research/negative-outcome-study-20261029` | `b212187a` | research record absorbed; its one runtime hook kept only because it is inert by default | `cdf3a96` (merge) | the negative-outcome protocol, harness, arm captures, and the opt-in `research_rejection_engram_reward` hook with its regression test |

## Why these four, and nothing else

`origin/main` already contained every merged feature branch (#21, #30–#33, #35–#37, #40, #43,
#44). The four above were the only open or stacked branches carrying material that is neither
on `main` nor superseded. #38 is closed as superseded. Branches merged into `main` were not
re-merged (their content is already there), and no branch was cherry-picked from a stale head:
each merge used the original branch tip named in the table.

## What was deliberately **not** absorbed

1. **#34's runtime hook is not a gameplay rule.** `research_rejection_engram_reward` is
   `Optional[float] = None`; with the default, `process_experience` behaves exactly as before
   (world reward, salience and the controller path are untouched), and no CLI flag, care profile
   or playable scenario sets it. It is kept because it is inert and because the experiment's
   regression test is the evidence for the negative result. It must not become the default.
2. **#42's measurements do not alter the frozen controller.** The H2 harness is a measurement
   instrument; `mochi/` is unchanged by that PR. Its corrected evidence is a new artefact; the
   original files are byte-unchanged.
3. **#41's card is a prototype, not a game feature.** It is not wired into the live game loop,
   it renders only assembled fixtures, and it now reads its registry from inside the resource
   tree. Nothing in `terrarium/` outside `scripts/explanation_card*.gd` changed, and the card is
   not activated by default.
4. **#39's fixture evidence is kept, with the contract corrected.** The six recorded cases are
   unchanged (the `cases` array hashes identically before and after the metadata edit); the
   document assembled from them is regenerated under `living-lab-explain/1.1` and the v1
   document is preserved under `superseded/`.
5. **Research runtime semantics from any branch were not merged into the default game.** No
   garden, Living Lab, memory or language experimental mode became a default; the
   `cozy-v2` default and the `#32` opt-in profile constants are untouched.

## Corrections carried on this branch (with provenance)

| commit | subject | evidence preserved |
| --- | --- | --- |
| `2c1d8cb` | Living Lab: make the evidence reference an identity, not a local id | `artifacts/living-lab-20261102/superseded/explanation_events-v1.json` |
| `e6a0ec3` | H2 harness: measure the target head the condition actually produced | original `h2-results-g{1,2}.json` byte-unchanged; corrected `*-targetfix.json` |
| `60c057e` | M-B1: measure whether a remembered experience binds to the perceived target | smoke run kept as defect evidence; protocol amendment A1 |
| _(next)_ | L1v2: single preregistered training run and confirmatory evaluation | `training-report-l1v2.json`, `eval-l1v2-confirmatory.json` |

## Contracts that must not diverge

- `artifacts/living-lab-20261102/explanation_events.json` is the one authoritative copy of
  claim text; the packaged copy under `terrarium/art/guides/living-lab/` is byte-identical and
  verified (`harness/package_registry.py --check`, `verify_events.py`).
- `artifacts/garden-h2-20261104/harness/h2_ablation.py` at evidence version
  `h2-targetfix-20261109/1` is the measurement primitive imported by
  `artifacts/memory-binding-20261109/harness/memory_binding.py`; there is no second copy.
- `artifacts/language-l0-20261107/harness/audit.py` supplies the declared lexicons and session
  helpers used by `artifacts/language-l1-20261107/harness/evaluate_l1v2.py`; the L0 audit
  results are unchanged by this branch.
- Checkpoint identity `mvp-0.11` = `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`
  is pinned by every harness on this branch and unchanged.

# PR #4 final repair and merge handoff

Date: 2026-10-07

Implementer: Codex

PR branch before incorporation: `661e9c17fd1de6b62ff117e5553c087bb52a506d`

Reviewed GLM input: `c2152188bed3a69b9b2aa123925f5145326e4940`

Base checked before publication: `25ee1bdfb1d8081d13facb4cd646031334ee23fe`

Resulting repair head: the commit containing this report; its full SHA and
merge outcome are recorded in the final PR #4 closure comment.

## Disposition

**MERGE.** Anna explicitly requested the three remaining repairs and merging
the combined work before GLM's next phase. That authorization supersedes
the historical reviews' earlier instruction to leave PR #4 unmerged. Those
reviews, including the original Sol review, are preserved unchanged.

The PR branch now includes every commit from GLM's reviewed repair branch
through a fast-forward. The final patch closes the two Medium and one Low
findings in [the third-pass review](codex-glm-phase3-rereview.md).
There are no unresolved findings from that delta. This disposition does not
turn the project's limited synthetic evaluations into stronger scientific
claims.

## Repairs and executed evidence

- Cache identity includes ancestor forward configuration, selected attention
  backend and actual context limit. Cache semantics are version 4. Equal
  weights with changed LayerNorm epsilon force recomputation; unchanged
  configuration reuses the cache.
- Both probability replays use the acting selector's contact/reach settings.
  Four tests establish parity for both controller types under both custom
  thresholds, including mask/probability agreement and replay purity checks.
- The 0.7 report matches the recorded JSON's aggregate counts and CPU
  latencies. Provenance validation binds these metrics to model columns
  and checks the explanatory footnote. Deliberately corrupted reports fail.

[FIXES.md, Round 3](FIXES.md#round-3--codex-closure-before-the-authorized-pr-4-merge)
contains the before/after evidence and exact executed output.

Combined-branch validation:

```
244 passed, 4 xfailed in 30.46s
```

The four xfails are strict historical MVP-0.7a acceptance failures, unchanged
by these repairs. No pytest warnings were emitted. The isolated Godot
validator exited 0: framing/reconnect/frame-bound/drag-cleanup check and all
nine playtests passed. Maximum observed snapshot displacement was 0.0806 m;
the software-renderer V-Sync warning was environmental.

## Remaining scientific and operational limitations

- Heavy synchronous cognition can reduce actual wall-clock physics cadence.
  This patch did not redesign the scheduler or repeat its earlier benchmark.
- Language/pointing results remain restricted synthetic routing and target
  bias evidence, with the previously documented split/generalization limits.
- Memory effects have neural-prefix and authored-gating routes. Aggregate
  memory-use metrics must retain that distinction.
- Speech remains prefix-conditioned ancestral generation without a speech
  training objective. Nonempty output is not semantic speech-grounding proof.
- Existing version-3 result stamps are preserved as historical measurements;
  they are rejected by the new cache rules on future evaluation. They were
  not relabeled or regenerated in this patch. Default selector behavior and
  checkpoint bytes were unchanged, so the final three repairs do not require
  new training or HF publication.

No new features, dependencies, speech training or checkpoint publication were
added. GLM's next phase should branch from the resulting `main`, which contains
both repair histories and this closure, rather than its old c215218 head.
The final GitHub comment records the tested head and merge result.

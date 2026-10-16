# Frozen-controller vocabulary-logit calibration

Completed; frozen source/protocol 7968ba6. Freeze every existing controller
parameter. Add an affine map from the existing 64D joint Tanh speech latent
to corrections for 49 token IDs drawn solely from existing training replies
and EOS. This adds 3,185 scalars in two tensors; the entire original vocabulary
remains available. No question classifier, response lookup or new encoder.
The custom loader is required and returns every parameter frozen.

Fit all 75,175 cached target tokens on CPU with float64 LBFGS, bounded at 100
iterations, 200 evaluations and 300 seconds. Weights aggregate the exact old
2,048-step 16+16 row schedule and per-step token normalization. Objective is
complete-vocabulary CE plus .001 mean-square logit correction. The selected-bank
and outside-bank denominator decomposition matches full vocabulary normalization
on every training token (maximum error 7.11e-15). This is an optimizer and
parameterization package, not an AdamW-step or compute-matched comparison.

Fit completes in 21.806 seconds with 108 closure calls, objective
.01343579→.00551596. Serialize the head as FP32. Whole-reply training fit does
not decrease on either dataset and the original 120-turn/24-episode gate passes
before any new 84000-world scoring.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |212|25|212|47|
| Native continuation |210|24|217|47|
| Calibrated |212|24|218|47|

All original turns and episodes remain perfect. Calibration gains two fresh
turns and one cold turn over native, with no complete-episode gain. Every arm
fails acceptance. This is no substantial held-out progress and does not justify
runtime integration or further tuning on this consumed fixture.

Independent saved-checkpoint audit verifies all 131 old parameter tensors exact,
54 protected payload tensors, two added tensors/3,185 scalars, exact FP64→FP32
head serialization, CPU LBFGS state, closure count, independently reconstructed
full weighted objective, unchanged rows/caches/schedules, 28 raw language losses,
24 motor cases and 15 serialized fresh replies. Source checks first/tail
live/cache CE and both head gradients in each dataset. Raw transcript recount
independently checks every dialogue gate; reserved hash is unchanged.

Initial 1,024 token logits, 15 replies and all serialized state match the parent.
Isolated cached-token head median: 2.9825→3.3041 ms (+10.78%), two CPU threads;
this excludes ancestor forward and whole-reply latency. CPU suite 443 passed,
four existing xfails in 84.66 seconds. Later generation/audits are not isolated
performance comparisons. Runtime/default/MCP/rollback remain unchanged.

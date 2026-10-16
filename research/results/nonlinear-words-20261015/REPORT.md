# Nonlinear current/previous word conditioning

Completed; frozen source/protocol dbf6b0c. Add a zero-initialized residual
1024→64→64 Tanh word network before fusion with world and ancestor hidden state.
The original linear word projection remains. Added 69,696 scalars; total
211,328 optimized scalars in 11 tensors. No question classifier or new encoder.
Same readout4k parent, 7,915 rehearsal and 8,560 contrast rows, caches, schedules,
2,048 fresh AdamW updates and head rates. Canonical MSE1 protects the legacy
linear projection; residual MSE1 protects the complete word-conditioned function.
The experimental loader is required; the ordinary strict loader rejects its keys.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |207|26|207|48|
| Native continuation |206|25|213|48|
| Nonlinear words |206|25|213|48|

All retain 120/120 original turns and 24/24 episodes. No acceptance pass or
measured aggregate benefit. The new channel is nonzero after training; this is
not an unused-channel negative. This trial does not rule out other nonlinear
representations or establish a capacity ceiling.

Independent serialized-checkpoint verification passes: 123 frozen parameter
tensors, 54 protected payload tensors, 28 raw language losses, 24 motor cases,
15 fresh replayed replies, 11 CPU optimizer states at step 2,048, unchanged
training rows/caches/schedules and tail live/cache losses and all 11 gradients.
Precheck weights saved at the final optimizer step equal all final model tensors.
Teacher-forced whole-reply fit is 7,911/7,915 and 8,410/8,560.
Raw transcript recounts independently verify all dialogue gates and paired changes.

Initial 1,024 token logits and 15 replies are exact. Isolated two-thread cached
speech-head median changes 3.0897→3.1321 ms (+1.37%); this excludes ancestor
inference and whole-reply latency. Extra FP32 tensors occupy 278,784 bytes.
Training takes 148.119 seconds; later audits/generation are not isolated timings.
CPU suite: 442 passed, four existing xfails, 82.57 seconds.
Runtime/default/MCP unchanged; reserved data remain closed/hash-only.

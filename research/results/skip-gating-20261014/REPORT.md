# Conditional direct-skip gating

Completed frozenf7344d4, receipt-before-stop-gate amendment5c1d192. Starting from
readout4k, add a zero-initialized64→512 channel gate: effective hidden equals
h + native_delta + tanh(G(LN(world+words)))*h. h contains genuine multimodal
prefix/history. No type annotations, privileged affordance labels, question
routing or genome modulation at inference.33280 extra parameters;174912 runtime
trainable scalars in10 tensors. Retention compares the full effective residual.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |216|29|227|47|
| Native continuation |217|29|229|47|
| Gated continuation |217|29|228|47|

All retain120/120 original turns and24/24 original episodes. Every endpoint fails
full dialogue acceptance. Gating matches native fresh aggregate and episodes,
with one fewer cold turn. This provides no significant heldout quality gain.

Independent saved-checkpoint verification checks actual2048 CPU optimizer steps,
10 optimizer states,123 frozen parameters,54 protected payload tensors,15 exact
serialized replies, unchanged training rows/caches/schedules, nonempty live/cache
loss and all10 gradient matches. Ordinary strict loading rejects the new keys;
custom loader is required. Final training fit7912/7915 and8416/8560 is diagnostic.

The isolated preflight measured cached-hidden single-token speech_logits median
2.910→2.946ms (+1.26%),133120 added tensor bytes. This excludes ancestor forward
and full generation. Later training/generation overlaps independent work and its
wall times are not isolated architecture benchmarks. Full CPU suite437 passed,
4 existing xfails. No runtime/MCP/rollback promotion; reserved remains hash-only.

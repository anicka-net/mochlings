# Independent physiological encoding feasibility — 2026-10-14

Completed standalone CPU experiment; predefined feasibility gate passed. No
controller optimization, runtime/MCP change or reserved dialogue evaluation.
Prospective source/protocol: 2b89ef3. Independent saved-head recount: verify.py.

The independent calibrated head correctly encoded all 576 synthetic test body
vectors, including 441 with hunger/fatigue pairs absent from both training sets.
All 64 hunger/fatigue groups kept identical predictions over nine energy/curiosity
variants. Native training comprises 59 unique observed body vectors; calibration
adds 16 synthetic vectors near the task's hunger/fatigue boundaries. Complete
training/test vectors are disjoint. Test combinations are a numerical grid,
not new physical episodes or dialogue evidence.

| Encoder / training | Train joint | Test joint | Novel H/F joint | Nuisance groups with flips |
| --- | ---: | ---: | ---: | ---: |
| Full affine / native | 59/59 | 483/576 | 348/441 | 28/64 |
| Full affine / calibrated | 75/75 | 540/576 | 405/441 | 0/64 |
| Independent / native | 59/59 | 441/576 | 306/441 | 0/64 |
| Independent / calibrated (predeclared primary) | 75/75 | 576/576 | 441/441 | 0/64 |
| Independent / shuffled calibrated labels | 23/75 | 108/576 | 90/441 | 0/64 |

Supervision is mechanically derived offline from the established observable-body
reply task. The independent architecture assigns hunger and fatigue to their
respective outputs; this dependency is specified, not discovered. Its four
coefficients are learned with full-batch BCE/LBFGS, then folded from standardized
training coordinates to native FP32 body coordinates. All saved test decisions
match the FP64 fitted heads, and serialized FP32 logits replay exactly. This
supports neither emergent semantic discovery nor global threshold equivalence;
exact boundary points are not in the test grid.

The existing three-category priority head remains unchanged: native 57/59,
test 519/576. Its categories combine multiple true hunger/sleepiness classes,
particularly under fatigue. Original raw numeric channels still contain those
values; this is a feature usability hypothesis, not information absence.
The full calibrated head has cross-drive coupling and still misses 36 cases.
The native-only independent head misses 135 near-boundary cases; calibration and
architectural independence both matter in this fixed comparison.

Primary head: four frozen FP32 coefficients, 16 tensor bytes; median isolated
call 8.597 microseconds on CPU. This is not full model memory or decision latency.
Raw fixtures, every optimizer closure loss, fitted/folded coefficients, five
checkpoints, protocol/source snapshots and timing samples remain under
runs/joint-body-feasibility-20261014. Compact results.json and verification.json
are archived here. No test-based retuning occurred.

Next: a separately frozen, matched 2,048-update controller comparison. Preserve
old category/raw features; add the learned four-way code to padded slots with
zero initial outgoing weights. Require exact initial function, frozen-head
serialization and all existing dialogue/retention gates. Standalone accuracy
does not predict dialogue improvement.

# Canonical-language teacher preflight — 2026-10-14

The frozen preflight failed. On the fixed 639 training-support rows, canonicalization improved exact complete reply+EOS fit from 526 to 539. Added rows improved 349→374/462, exceeding the required gain of 23; selected base rows regressed 177→165/177, violating the zero-regression requirement. No distillation optimization followed.

Prospective source/plan commit a876c97. Parent readout checkpoint SHA3739c64bad410c8dd6921b991da48990acef94b524030365790a0eca5cf51418. All 8,560 contrast current-query suffixes were verified before sampling. Selection retained all 462 added rows and the first base row per current question and per kind/target, yielding 177 base rows. Query-type annotations guide this explicitly offline oracle transformation; no dictionary enters runtime. Fully retained known query segments are replaced; partial leading segments stay untouched. Canonical current/previous query features change consistently. Labels, sensory features and all parameters remain exact; raw and active-input contradiction checks pass.

This is exact token matching, not the existing semantic-equivalence score. The twelve base losses must not be called twelve semantic errors without decoding. A separately frozen follow-up examines both generated replies on this same sample; it cannot retroactively pass this failed gate. This training-support result establishes neither generalization nor a capacity ceiling. No new development fixture, optimizer, reserved call, runtime change or promotion.

[Results](results.json); [prospective plan](../../tasks/canonical-teacher-preflight-20261014.json). Raw result retained at runs/canonical-teacher-preflight-20261014/results.json.

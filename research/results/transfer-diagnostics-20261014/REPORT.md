# Frozen teacher and hunger sensitivity diagnostics — 2026-10-14

The direct decoder body pathway responds to hunger; near-boundary accuracy remains unreliable. Canonical teacher semantic follow-up is still running and is reported separately when complete.

| Current hunger | Prefix only /25 | Direct only /25 | Both /25 |
| --- | ---: | ---: | ---: |
| .15 | 18 | 25 | 25 |
| .34 | 16 | 18 | 19 |
| .36 | 9 | 9 | 13 |
| .65 | 16 | 23 | 24 |

All 25 consumed70000 hungry contexts were included, without outcome selection. Every archived full-history response and native first-token prediction reproduced exactly. Current external observation hunger changed while actual history, other observed fields, memories, current/previous word features and token positions stayed fixed. The unrestricted first-token argmax was compared to the expected Yes/No token. Native predictions stayed fixed and merely served as a control; their changing hypothetical correctness is not an intervention result. All parameters remained exact.

Direct-only Yes-minus-No margin rises across all four hunger values in all25 contexts. Prefix-only is monotonic in16/25; combined is monotonic in21/25 and has a larger .36 than .34 margin in24/25. Combined extreme accuracy25/25 and24/25 contrasts with near-boundary19/25 and13/25. These output-logit measurements support examining independent numerical sensitivity and context-dependent boundary offsets. They do not establish information absence, a broken categorical head, a history-only cause or model incapacity.

The four-arm intervention explicitly mixes observation pathways in prefix-only and direct-only conditions; those are off-manifold diagnostics. In every arm the old dialogue history is fixed even as current hunger changes. This is conditional replay on consumed data, not a physiological simulator mutation, fresh episode evaluation, training or a fix. [Summary and raw artifact hash](hunger-summary.json); raw rows remain runs/transfer-diagnostics-20261014/hunger.json. [Prospective plan](../../tasks/transfer-diagnostics-plan-20261014.json), source commit504e168.

The earlier canonical teacher exact-match preflight remains failed. The all639 free-generation semantic follow-up has its own fixed selection and uses the existing equivalence scorer unchanged; it cannot retroactively waive that preflight gate. No reserved calls, deployment or promotion.

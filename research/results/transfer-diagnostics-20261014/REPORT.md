# Frozen teacher and hunger sensitivity diagnostics — 2026-10-14

The direct decoder body pathway responds to hunger; near-boundary accuracy remains unreliable. The canonical teacher also loses accepted answers in free generation; its failed preflight remains binding.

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

All639 frozen selected training-support rows were freely decoded in both actual and canonical forms. Existing-equivalence scores: base177→165/177 (0 rescues,12 harms), added361→374/462 (77 rescues,64 harms). The initial exact-fit gain25/462 reduces to13/462 under this scorer, because actual inputs already produce12 accepted alternate forms. Canonical base errors include wrong Yes/No, play→rest, explanations→greetings and visible-description→unknown/outcome replies. Two tried regressions are Not yet→I do not know yet, whose semantic distinction is narrower; they remain failures under the unchanged scorer. Most regressions are plainly substantive. No alias or threshold was changed. [Summary and every base regression](canonical-summary.json).

The canonical teacher is unsuitable under this predeclared protocol, and no distillation training follows. This excludes this specific normalization/teacher proposal, not all training-only alignment methods. Frozen parameters remain exact. Raw639 paired outputs remain runs/transfer-diagnostics-20261014/canonical.json; source/protocol504e168. No new heldout evaluation or runtime policy.

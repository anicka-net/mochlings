# Previous-question conditioning oracle

Completed frozen2d600b3: fixed readout4k, consumed74000 fixture,240 native contexts,
1200 new conditional draws. Substitute canonical numerical question features from
known training phrases using privileged offline type annotations. Text token IDs,
physical observations, memories and native preceding replies stay fixed. This
is a diagnostic, not a deployable classifier or fresh whole-episode result.

| Features replaced | Correct /240 | Rescues | Harms |
| --- | ---: | ---: | ---: |
| None |201|0|0|
| Previous only |218|25|8|
| Current and previous |218|32|15|
| Wrong previous |178|14|37|
| Correct current, wrong previous |201|30|30|

The archived current-only oracle scored217. Previous-only clears its frozen
8-net-gain and8-wrong-control-gap gate; adding previous to correct current fails
the incremental8-gain gate. These improvements are not additive. Outcome improves
4→14/16 with previous-only, state34→37/37; need remains6/9.

Independent verify.py recomputes all1200 correctness decisions, rescues/harms,
context-token equality,240 native reply matches, first-turn null interventions,
and previous/both gates. Source verifies all model states unchanged. Training
already contains278 of306 query strings in the previous role; this does not
support a claim that previous-role examples were wholly absent. Later constrained
previous-word projection passed its numerical proxy but harmed training behavior.
No runtime/default changes or heldout acceptance claim.

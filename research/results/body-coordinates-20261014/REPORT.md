# Body-coordinate optimizer comparison — 2026-10-14

Centered body coordinates did not improve dialogue behavior. Both trained endpoints emit identical replies on all240 fresh turns despite different weights and correctly serialized optimizer coordinates. No candidate passes the unchanged dialogue gates.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed readout4k parent | 194 | 17 | 207 | 48 | 120 | 24 |
| Native coordinates | 193 | 16 | 208 | 48 | 120 | 24 |
| Centered coordinates | 193 | 16 | 208 | 48 | 120 | 24 |

Prospective55d7be2; fresh72000–72047/22 unambiguous questions now consumed. Parent SHA3739c64bad410c8dd6921b991da48990acef94b524030365790a0eca5cf51418. Both use fresh AdamW2048, existing141632 speech scalars in eight tensors, identical7915 rehearsal+8560 omitted-extension contrasts/caches/schedules, identical learning rates, global clip1 and coefficient1 canonical-word and speech-residual retention penalties. This is6144 cumulative experimental stage steps after the soft and readout stages, not continuation of their optimizer moments.

Only the body final layer's optimizer coordinates differ. For its four raw body columns, label-free means and population standard deviations come from unique native training body vectors; scale=std/10. Other12 columns use mean0,scale1. Native y=W x+b is represented during updates as A=W*scale,c=b+W*mean. Gradients transform before global clipping; AdamW moments and decay live in normalized coordinates. Native weights/bias are folded back after every step. No inference normalization, new parameters, thresholds or runtime operation is added. An independent direct-autograd/AdamW unit verifies gradients, clipping and the update against a separately parameterized reference.

All123 frozen parameters,28 raw language losses,24 matched motor cases and54 payload tensors remain exact. Augmented and unregularized nonempty live/cache losses and all eight gradients agree. Independent reload reproduces15 saved replies per endpoint, verifies actual2048 CPU optimizer steps, the centered optimizer metadata and exact source rows/caches/schedules. Native tensor groups reproduce the previous omitted-extension run exactly: this is a deterministic repeated control scored on a new fixture, not independent evidence for another training approach. [Checkpoint audit](checkpoint-verification.json), [repetition check](repetition-check.json), [gates recomputed from raw outcomes](summary.json).

Training183.429s native,153.908s centered. Native optimization overlaps the separate canonical teacher diagnostic; do not compare these elapsed times as isolated throughput. Both fixed-input CPU benchmarks occur after that diagnostic completes and have no other active experiment arms. Generated latency depends on reply length. Full CPU424 passed, four existing expected failures,76.90s. No hardware upgrade or runtime performance claim beyond this local baseline.

A separately frozen identical offline question-readout recheck4b3ac42 uses306 legitimate training strings and these22 consumed questions, one example per string, fixed ridgealpha1/train-only centering and ten label shuffles. Mean embeddings:304/306 training,22/22 test; shuffled test counts[5,2,1,4,2,0,1,4,2,1]. Contextual means:300/306,21/22; shuffled[1,2,2,3,2,1,0,1,2,1]. All model states exact and synthetic11-class control passes. [Probe](intent-probe.json). This establishes limited current-question availability to this offline readout, not decoder use, a causal locus or universal sufficiency.

The prospectivebc5778e gradient audit uses the final16 exact training batches only, without optimizer updates. Mean CE gradients have norms .03744/.03644 (native/centered); residual gradients .06141/.05912 and canonical gradients .06076/.06115. CE versus summed-retention cosine is−.1585/−.1742, total gradient norm .09762/.09537. [Audit](objective-audit.json). Retention gradients are substantial but not strongly opposite to CE in this local average. This does not establish retention as the main obstacle, justify blindly relaxing it or rule out competition in individual parameters/batches.

The coordinate intervention is closed without benefit. The earlier canonical teacher is also rejected after substantive base regressions in free generation. Existing query features remain accessible to a simple diagnostic. Next work should test a concrete coverage or small decoder-capacity hypothesis with a CPU preflight, rather than extending identical training steps or claiming a backbone capacity ceiling. A larger backbone still requires its own quality hypothesis, CPU/memory preflight and owner decision.

Parent/default/MCP/rollback unchanged; reserved22000–22063 closed/hash-identical. All endpoint selection and gates were frozen before scoring. No GPU, provider spending, public publication, private data export or live-service change.

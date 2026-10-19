# Direct hidden-skip diagnostic — 2026-10-14

Reducing the direct hidden contribution did not improve aggregate first-token decisions. Removing it rescues three hunger errors and one why error, but harms eighteen other previously correct first-token decisions. Uniform scaling is unsupported as a fix under this bounded test. No training or runtime change followed.

| Direct-skip multiplier | Fresh exact gold first token /240 | Rescues | Harms | Hungry /25 | Sleepy /7 | Warm first token /48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (native) | 220 | 0 | 0 | 14 | 7 | 48 |
| .75 | 219 | 1 | 2 | 15 | 7 | 48 |
| .5 | 215 | 1 | 6 | 15 | 7 | 48 |
| 0 | 206 | 4 | 18 | 16 | 7 | 48 |

Prospective1fc26b2 freezes all240 consumed70000 turns and48 warm contexts, alpha1/.75/.5/0, the fixed readout4k checkpoint SHA3739c64bad410c8dd6921b991da48990acef94b524030365790a0eca5cf51418 and input/source hashes. No outcome selection. All288 complete native replies replay exactly, reproducing208/240 accepted fresh replies and48/48 native warm greetings. Captured native first logits recompose exactly across every vocabulary entry. Every arm uses identical native hidden h, sensory and current/previous word features; delta is computed once and held fixed. The intervention is Wout(alpha*h + delta), while delta still receives h. Text positions, actual prior replies, observations and memories remain fixed. [Prospective plan](../../tasks/direct-skip-probe-20261014.json).

These are unrestricted first-token predictions, not altered-alpha full replies or complete-episode scores. Exact gold first-token matching is not generally equivalent to complete semantic acceptance. On this native sample, the joint partition is208 first-correct/complete-correct,12 first-correct/complete-wrong,20 first-wrong/complete-wrong and zero first-wrong/complete-correct. Of the12 errors after a correct first token, six are why, four happened, one need and one tried. The20 wrong initial tokens include11 hungry, five why, three happened and one tried. [Per-kind partition](native-error-partition.json). Thus correcting initiation alone would leave a material part of the observed deficit.

At alpha0 the hunger gains are three native No→Yes corrections and one previously correct No→Yes error. This shows a conditional contribution to binary decision margins, not broad grounding recovery. Other harms span state, see, happened, tried, thanks and why. At alpha.75 the one hunger first-token rescue is offset by a happened and a why first-token mismatch. All altered-arm warm *first* tokens remain correct; their complete greetings were not generated or tested here.

The captured hidden vector comes from a multimodal prefix and carries observed-world/body information as well as text. This is an intervention on a known decoder path, not a pure language-prior, whole-LM, history or feature-localization ablation. The residual still has access to the complete native hidden vector. The finite consumed sample and one checkpoint do not establish a model-family capacity ceiling or exclude a separately trained balance parameter. They do not justify another training run on their own.

All model parameters and buffers remain exact. Positive, negative and null arithmetic controls verify that only the direct skip is scaled and output bias is retained; archive-corruption tests reject invalid labels/prior questions. Full CPU428 passed, four existing expected failures,77.52s; focused2 tests pass. The diagnostic overlaps the CPU suite, so its111.72s elapsed time is not an isolated performance benchmark. An independent raw-row recomputation verifies all population/kind/rescue/harm counts and input/artifact hashes. [Summary](summary.json), [validation](validation.json), [artifact hashes](artifact-sha256.json). All288 raw paired measurements remain in runs/direct-skip-probe-20261014/rows.jsonl, appended during execution.

The scalar-skip direction is closed without a candidate. Keep the accepted runtime and reserved set unchanged. Further work should distinguish body-feature discrimination and joint readout generalization using a concrete controlled hypothesis before allocating more training or proposing a larger backbone. No optimizer, GPU, provider spending, deployment, publication or service mutation occurred.

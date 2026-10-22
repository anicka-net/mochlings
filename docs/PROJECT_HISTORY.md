# Project Mochi: attempts, results and lessons

Retrospective history compiled on **19 October 2026**, through the cold-wording
replay at `dd2a64d`, with subsequent research recorded below. The original
retrospective covers **all 80 tracked experiment reports**
available at that revision, the earlier milestones, major integrity repairs,
and the visual/repository integration. It is a reading map and synthesis;
the linked reports, frozen protocols and machine-readable receipts remain the
authority for exact methods and results. No experiment was rerun to write it.

The account is exhaustive at the tracked-report level. Several reports bundle
multiple training variants or failed preparations; important ones are separated
below. It cannot reconstruct undocumented local trials or certify an unvalidated
draft. A plan file is not evidence that its proposed experiment ran. Raw local
weights, caches and runs are intentionally not copied into this history.

Dates generally follow the study's recorded date. Work often overlapped;
within a day the entries are grouped by question, not asserted to be a precise
execution sequence. Some directory names retain a protocol date while their
reports record completion the next day. Historical “next steps”, live process
IDs, branch states and installation claims describe that time, not current health.

## How to read the results

- **Offline motor accuracy**, **scripted closed-loop care**, **teacher-forced
  reply-plus-EOS fit**, **generated dialogue turns**, **complete exchanges**,
  **conditional replay** and **offline probes** are different measurements.
- A study can complete, pass its numerical/training gate, and still fail product
  acceptance. A frozen ancestral backbone does not preserve behavior when its
  readouts, runtime masks or input histories change.
- Within-study comparisons use matched fixtures where stated. Scores from
  different fresh question/world banks are not a learning curve. A reused bank
  is consumed; repeated cases, templates and worlds are not independent trials.
- Later dialogue studies require fresh and cold turn accuracy at least 90%,
  complete exchanges at least 80% (39/48), greetings at least 95%, other kinds at
  least 80%, plus original 120/120 turns and 24/24 exchanges and warm Hi 48/48.
  Earlier reports define their own gates; none is retroactively relaxed here.
- Targets and intent annotations are authored experimental supervision, often
  mechanically derived from observable body values or experienced outcomes.
  Privileged offline intent oracles are explicitly marked; they are not runtime
  controllers. Alias-grader acceptance is not a human semantic verdict.
- Physiology, memory, attention and workspace names describe computational
  mechanisms. None of these results establishes subjective experience.

## 1. Foundations and motor learning: 1–8 October

| Stage / source | Attempt and observed result | What changed in our understanding |
| --- | --- | --- |
| Initial core, `0a8e599` → `52212a1`; [architectural contract](../AGENTS.md), [architecture](architecture.md) | Established deterministic simulation, structured perception, autonomous body dynamics, typed actions, runner, seven-part telemetry and a reactive memoryless Transformer baseline. | A functioning simulation is the starting control, not evidence of learned cognition. The reactive baseline must remain an ablation rather than silently becoming the claimed final architecture. |
| CPU and perception repair, `7b20d1b` → `6f0fb9f` | Made CPU the default and removed simulator-semantic type/edibility/nutrition fields from neural input. | Successful behavior explained by answer-key leakage is not learning. Runtime must remain usable without CUDA; benchmark claims are host/workload-specific. |
| [MVP-0.4 ancestor evaluation](causal_ancestral_models.md) | Compared three roughly 27M BabyLM ancestors. Corrected prompt-only perplexity to conditional continuation loss, added permutation-null probes and matched steering controls. CHILDES-heavy became provisional, baseline remained a comparator. | Earlier strong semantic-steering claims were retracted; tiny probe samples did not establish robust separability. A slight aggregate language-score advantage is not general embodied superiority. |
| Memory foundation, `a42b52b` → `6da3473`; [architecture](architecture.md) | Added engrams; repaired key/payload separation, retrieval purity, conflicting-episode preservation, stable IDs, action-target binding and matched memory ablations. | A bank being present does not imply it is written, read or causally useful. Authored salience/consolidation mechanisms are not evidence of subjective episodic experience or trained sleep consolidation. |
| [MVP-0.6 initial grounding](../research/milestones/mvp-0.6-grounding.md) | Initial measurements suggested poor Transformer verb routing, apparently strong pointing, no memory-ablation effect, and no closed-loop memories. | Those interpretations were confounded: memory was withheld only from the Transformer offline path, a nearest-slot heuristic already scored 91.33% on targets, and the rollout never inserted memories. |
| [MVP-0.6a repair](../research/milestones/mvp-0.6a-evaluation-repair.md) | Supplying identical memories without retraining raises test action accuracy to 95.33% CHILDES-heavy and 96.00% baseline. Adds meaningful pointer and memory controls. | The apparent architectural verb-routing bottleneck was an evaluation failure. High repaired offline accuracy still left zero-distance APPROACH loops and starvation in rollouts. |
| [MVP-0.7 online experience](../research/milestones/mvp-0.7-online-experience.md) | Added boundary/on-policy data and actual experience formation; later remeasured under fixed definitions. | Offline behavioral cloning and an online organism face different state distributions. Rollout recovery must be measured with actual consequences and explicit memory routes. |
| [MVP-0.7a acceptance diagnosis](../research/milestones/mvp-0.7a-learned-mochling.md) | Random frozen Transformer controls also fit static motor mappings well (reported mean 92.00% ±3.92% over three seeds), while closed-loop policies showed degeneracy. | Static success alone does not establish an advantage from language pretraining. Random, simple learned and information-limited teacher controls remain necessary. |
| [MVP-0.7b working state/exploration](../research/milestones/mvp-0.7b-working-state-exploration.md) | Added explicit recent-interaction state, validity masks, bounded exploratory tasting and route-separated memory controls; the declared learned-Mochling gate passed. Simple MLP also passed key exploration/memory measures. | Giving teacher and student the same available interaction facts and enabling a physical exploratory transition mattered. Authored gating and neural memory-prefix effects must be reported separately. |
| [MVP-0.8 playable slice](../research/milestones/mvp-0.8-playable-terrarium.md) | Connected the Python organism to Godot, persistence, pointer interactions, F1/F2 science views and CPU execution. | Client/protocol success is an engineering result. The renderer and telemetry must not fabricate cognition or make headless science depend on the GUI. |
| [MVP-0.8.2 caretaker embodiment](../research/milestones/mvp-0.8.2-real-caretaker-embodiment.md) | Repaired local pointer tracking, drag reconciliation and caretaker perception; replaced an oracle pointing-to-attention shortcut with observable gesture/geometry inputs and a trained bridge. | A pointing highlight is not evidence the neural policy attended to it. Caretaker state must be sensed rather than directly assigning neural attention. |
| [MVP-0.9 continuous terrarium](../research/milestones/mvp-0.9-living-terrarium-game-feel.md) | Added continuous movement, supplies and replenishment, separating 20 Hz physics from 2.5 Hz cognition. | Smooth rendering does not establish actual scheduler cadence, correct physiology timing, survival or meaningful communication. Later audits had to check those separately. |
| [MVP-0.10 consequential sandbox](../research/milestones/mvp-0.10-consequential-sandbox-grounded-language.md) | Added PUSH and supervised referential motor routing; speech plumbing produced ancestral continuations without a next-token speech loss. | Motor language conditioning is narrower than conversational speech. Early presentation/documentation overstated the speech result; later integrity passes narrowed it. |
| [MVP-0.10.1 integrity](../research/milestones/mvp-0.10.1-integrity.md), [0.10.2 closure history](../research/milestones/mvp-0.10.2-integrity-closure.md), [superseding Codex audit](../research/reviews/codex-pr4-final-integrity-pass.md) | Fixed strict checkpoint/ancestor identity, legacy action capabilities, complete loading validation, save continuation, transport ownership/framing, audit replay and scheduler behavior. Initial Gemini “100% resolved” closure did not survive re-review. | Passing unit/playtest suites is not complete closure evidence. Normal workloads measured about 20 wall updates/s, but heavy synchronous cognition slowed wall time. Matched nonsense controls also moved target probabilities, limiting broad comprehension claims. |
| [MVP-0.11 environment dynamics](../research/milestones/mvp-0.11-environment-dynamics.md) | Added event novelty, need-modulated outcomes and seeded worlds; reported CHILDES test motor accuracy .980, survival .90 and homeostatic success .90 on its defined suite. | Strong task-specific motor/care evidence remains distinct from speech robustness. This named checkpoint remains the normal runtime default, not a later failed research head. |
| [MVP-0.12 layered habitat](../research/milestones/mvp-0.12-layered-habitat.md) | Added authoritative multi-level topology and continuous traversal in the 36×14 m habitat. | A richer visual world must share canonical backend geometry; it does not itself add planning, social understanding or grounded conversation. |

The early milestone numbers retain their original workload and controls. Some
milestone prose is more ambitious than subsequent audits support; the narrower
claims above and linked superseding audits govern this retrospective account.

## 2. Caretaker interface and early care repairs: 9–10 October

[PR 6 review and installation](../research/reviews/sol61-pr6-mcp-handoff.md)
reproduced mismatched/early ACK success, ambiguous malformed connections,
interleaving compound gestures, hidden SDK error messages and science-only data
leaking into player traces. Fixes correlated request sequences and snapshots,
serialized whole gestures, preserved actionable errors and separated player
observations from science inspection. The real SDK and Godot checks passed.
That verified the interface, not an enjoyable game or meaningful dialogue;
the GUI speech trial produced repeated `op` tokens.

The [care repair report](../research/results/terrarium-care-20261010/REPORT.md)
then separates the contributions that would otherwise be easy to credit to
training alone:

| Care attempt or control | Outcome and lesson |
| --- | --- |
| Published bridge under the final runtime | Development feeding 5/24 pointed and 13/24 unpointed; an information-limited teacher achieved 24/24 each. One randomized bridge was weak, but was not a replicated matched motor-baseline study. |
| V2 contact-memory repair | With identical weights, unpointed feeding changed 13/24→23/24. Match harmful memories to the contacted visible cue; do not credit a runtime repair to new neural learning. |
| V7 short versus long care | Good short checks concealed 25/45-tick meal delays at 600 ticks. Test sustained interactions, not only the first meal. |
| V8 and V10 | Energy reached zero. These failed variants remain failed. |
| V9 | Energy fell to .101/.051; survival margins were inadequate. |
| V11 | Food delay reached 565 ticks. High aggregate familiarity did not prevent a long repeated-action stall. |
| Context shortening, query-position changes, broad inspection restrictions | Broke other gates and were not retained. Fixing one symptom by globally removing useful information was not supported. |
| Proposed post-taste data expansion | Found zero qualifying examples and stopped before training. A named proposal is not a fitted model. |
| Inspection cooldown plus V7 and narrow rejection-column update | Shared actor/replay logic suppressed one immediately repeated LOOK; only 512 rejection-column values were later trained on genuine outcomes. This addressed late stalls without hidden edibility labels. |
| Frozen candidate 1 | Toy acceptance failed at 14/18; the evaluation seeds became consumed development data. |
| Frozen candidate 2 | Hungry speech failed at 32/36. A separate body classifier was correct, exposing competition with LM vocabulary logits rather than an incorrect body-class label. |
| Three-word final mode | Reused the trained 131-parameter body classifier with an explicit first-token restriction to Hungry/Sleepy/Play. All three speech labels passed, with no new optimizer steps at integration. This is supervised categorical speech, not ancestral semantic understanding. |
| Selected care-v3 | Passed the declared scripted care and 600-tick gates. Four long traces had identical aggregate behavior; do not present them as four diverse-world replications. Installation was historical dedicated-MCP state, not a current service-health claim. |

The next product request was ordinary conversation, including a simple greeting
at different body states and after dialogue. The three-word care controller
answered `Hungry.` regardless of the question, making its speech limitation plain.

## 3. Early conversation variants: 10 October

These variants are bundled in the
[conversation-first report](../research/results/terrarium-dialogue-20261010/REPORT.md).
They use the same repeatedly examined 120-turn development suite; the sequence
is adaptive development, not independent confirmation or a fresh learning curve.

| Variant | Correct turns /120; complete exchanges /24 | Learning |
| --- | --- | --- |
| Installed three-word head | 0; 0 | Body-state labels do not answer general questions. |
| Speech/body query | 16; 0 | Prompted prefix/query changes alone were insufficient. A later greeting-alias correction yields 31/120 for this result, still no complete exchanges; preserve both definitions. |
| Residual decoder | 91; 8 | Direct speech supervision matters, but most exchanges still fail. |
| More data and cue counterfactuals | 92; 5 | Slight turn improvement can coexist with worse complete exchanges. |
| Numerical conditioner/question contrasts | 55; 2 | Additional conditioning can disrupt a useful solution. |
| Live-tokenization parity/contextual Why | 62; 4 | Training whole transcripts and runtime segmented appends had different ByteLevel token IDs; apparent text equality was not input parity. |
| Native final-text query/fresh decoder | 76; 5 | First-question greetings passed 144/144 but post-exchange greetings only 15/24: generation ability was not the same as history robustness. Its first preparation failed before training because query removal occurred too late. |
| Stronger constant learning rate | 50; 0 | Stronger optimization on the same cache degraded behavior. |
| Nonlinear body encoder | 88; 9 | Improved local body fitting, not accepted conversation. |
| Upper speech QKV adapters/balanced turns | 89; 10 | A local adapter result without a matched positive advantage. |
| Fixed-history question contrasts/repeated greetings | 90; 10 | Repeating greetings did not solve body answers or contextual reasons. |
| Actual current/previous word projection | 106; 16 | Genuine word features helped more than several earlier additions, but complete dialogue remained weak. |
| Further body-only fit | 106; 16 | Category gains traded off; no reliable aggregate improvement. |
| Paired physiology contrasts/rehearsal | 108; 15 | Better turn counts did not preserve complete-exchange counts. |
| Distinguishing-token continuation | 101; 11 | Focused continuation regressed the measured suite. |
| Complete body-combination coverage | 110; 18 | Better coverage helped locally without passing all gates. |
| Own-generated-history recovery | 113; 17 | History-aware training improved turns, but the most complete dialogue result did not automatically follow. |

Motor and raw ancestral-language preservation checks accompany these trials,
but the speech readouts themselves changed. Those checks do not guarantee
speech retention, closed-loop care parity or unfamiliar dialogue.

## 4. Study-by-study ledger

Every tracked `research/results/*/REPORT.md` through the stated revision has one
numbered row below. Each row distinguishes the attempt, its observed endpoint
and the narrow lesson. Source links preserve richer methods, hashes, failed
setups and stage-specific gates; “no benefit” means no measured benefit under
that declared test, not an impossibility claim.

### 4.1 Care, interface and intent contrasts — 10–11 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [01. terrarium-care-20261010](../research/results/terrarium-care-20261010/REPORT.md) | Repair and train feeding, toy interaction, touch and a three-word body readout. | Selected care-v3 passes pointed feeding 24/24, unpointed 23/24, toy/compound 18/18, each speech label 36/36, and 48/48 meals across four 600-tick runs. | Engineering acceptance under active scripted care; shared/cosmetic worlds and no matched motor MLP control prevent broader comparative claims. Runtime fixes contributed materially. |
| [02. terrarium-dialogue-20261010](../research/results/terrarium-dialogue-20261010/REPORT.md) | Develop five-turn conversation from the three-word care controller; test query, readout, body, word and history variants. | Development improves from 0/120 to 113/120 across the variants detailed below; the latter completes only 17/24 exchanges. | Conversation needs its own objective and whole-exchange gate. Greeting generation, token accuracy and body classification are insufficient. |
| [03. agy-care-context-20261011](../research/results/agy-care-context-20261011/REPORT.md) | Compare care-v3 and dialogue motor behavior at captured contexts using a Gemini-drafted diagnostic. | Pilot toy interaction falls 3/3→2/3; all 24 matched-input raw motor-logit comparisons and 33 shared non-speech tensors are exact. | Changed dialogue inputs can alter care despite identical motor weights. Failed permission/empty-SUCCESS and edit-loop delegation attempts were not successful jobs. |
| [04. agy-plan-20261011](../research/results/agy-plan-20261011/REPORT.md) | Deliver broader dialogue data, motor rehearsal, context diagnostics and correlated UI feedback. | Broader continuation improves 169→192/240 turns and 7→16/48 exchanges; greetings 46→47/48, Why 9→14/32. All four implementations delivered. | Useful implementation and local gains do not pass conversation acceptance. Checkpoint identity, token-exact rehearsal and ACK sequencing make failures inspectable. |
| [05. dialogue-failure-audit-20261011](../research/results/dialogue-failure-audit-20261011/REPORT.md) | Replay all consumed development cases with gold history, familiar current wording, or both. | 192/240 original; gold history 189; familiar current question 231; both 234. | Current wording mattered more here than prior-answer correction. The fixed grader also rejects some indirect/ambiguous answers; substantive wrong facts remain. |
| [06. dialogue-intent-contrast-20261011](../research/results/dialogue-intent-contrast-20261011/REPORT.md) | Add matched state/request/reason/action/outcome contrasts; run a declared 4,000-step continuation. | Fresh 165→204/240, complete exchanges 8→25/48; fails unchanged gates despite improved exact training fit. | Contrast supervision helps but does not solve unfamiliar conversation. Numerical question features and transcript text both remain sensitive. |

### 4.2 History and question representations — 12–13 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [07. speech-adapter-20261012](../research/results/speech-adapter-20261012/REPORT.md) | Match readout continuation against upper-two-layer rank-8 speech QKV adapters. | Both finish 174/240 fresh turns; complete exchanges 11/48 readout, 10/48 attention, versus parent 9/48. | No benefit under this short fixed budget. This does not rule out adapters generally; the shared warm failures motivated history isolation. |
| [08. history-path-20261012](../research/results/history-path-20261012/REPORT.md) | Separate transcript history, previous-question features and absolute positions. | History masking fixes both warm greeting failures; global history removal rescues 18 but harms 22 readout turns. Previous-feature removal rescues 6, harms 21. | History interference is real in particular prefixes, but a universal history mask is contradicted by controls. Position alone does not explain the two greetings. |
| [09. self-history-contrast-20261012](../research/results/self-history-contrast-20261012/REPORT.md) | Compare current-question contrasts under gold versus parent-generated training histories. | Fresh parent/gold/generated 186/194/200 of 240; complete 11/19/20 of 48. Generated-history arm loses five original turns; both fail acceptance. | Generated history can help fresh scores while damaging retained behavior. Almost perfect selected training fit does not justify blind continuation. |
| [10. question-encoding-preflight-20261012](../research/results/question-encoding-preflight-20261012/REPORT.md) | Benchmark frozen contextual question means against embedding means before training. | Contextual short pairs cost about 37 ms; capped pairs 113–116 ms fail the 100 ms pair gate. A system-Python attempt is preserved; the project-venv repeat is canonical. | Measure tail cost before changing representations. Order sensitivity is not semantic-quality evidence; silently swapping features would invalidate trained readouts. |
| [11. question-reuse-preflight-20261013](../research/results/question-reuse-preflight-20261013/REPORT.md) | Reuse the exact previous-question contextual vector under explicit identity/reset conditions. | Ordinary capped new-question encoding about 56 ms passes; recovery recomputation about 112 ms does not meet an unconditional 100 ms bound. All 500 outputs match recomputation. | A bounded 2 KiB vector cache can address ordinary cost; recovery needs a separate allowance. No runtime cache or semantic benefit was established. |
| [12. question-encoding-training-20261013](../research/results/question-encoding-training-20261013/REPORT.md) | Train matched embedding-mean and frozen-contextual question readouts. | Fresh 202/240 embedding versus 178 contextual; original 111/120 versus 105. Both fail acceptance. | The costlier representation was worse in this configuration. Recoverable/order-sensitive features do not guarantee useful decoder integration. |
| [13. question-budget-20261013](../research/results/question-budget-20261013/REPORT.md) | Double representation-training steps from 2,048 to 4,096. | Matched fresh embedding 193→201/240, contextual 192→203; original retention still fails and cold counts do not improve consistently. | Extra budget had measurable local value, but near-complete fitting still coexisted with transfer and retention failures. Budget is a testable factor, not a universal remedy. |
| [14. question-initialization-20261013](../research/results/question-initialization-20261013/REPORT.md) | Preserve versus zero the learned word-conditioner initialization. | Fresh 199→208/240 and original 111→115/120 with preservation; cold 201→194/240. | Retaining a useful prior helps some gates but has tradeoffs; initialization does not explain the entire generalization gap. |
| [15. word-retention-20261013](../research/results/word-retention-20261013/REPORT.md) | Adapt only word weights, with versus without hard protection of canonical conditioning. | Fresh plain/anchored 198/196 of 240; original 119/120 versus 120/120; all other required gates still fail. | Finite canonical behavior can be preserved while adapting other directions. That protection is narrower than unfamiliar-dialogue robustness. |
| [16. word-coverage-20261013](../research/results/word-coverage-20261013/REPORT.md) | Broaden training wording under anchored word-only adaptation. | Matched narrow/broad fresh 193/210 of 240; complete 12/23 of 48; cold both 212. Original retention passes. | Broader wording helps, but two degree questions with Yes/No labels are unsuitable. Preserve the scores and correct supervision prospectively. |
| [17. word-hygiene-20261013](../research/results/word-hygiene-20261013/REPORT.md) | Remove the two unsuitable questions, including their occurrences in retained history; completed 14 October. | Broader/corrected fresh 203/202 of 240, cold 199/194; original retained. Exactly 177 affected rows removed. | A justified data-integrity correction need not improve a small measured endpoint. It does not follow that cleaning data is harmful. |

### 4.3 Wording, retention and explanation coverage — 14 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [18. word-path-anchor-20261014](../research/results/word-path-anchor-20261014/REPORT.md) | Factorially substitute familiar current text and numerical features in 19 selected cases. | Original/features/text/both accepted 11/15/15/16 of 19, with non-additive rescues and a new harm. | Both routes affect behavior. Selected-prefix oracle rescues are not a runtime paraphrase mapper or population-wide explanation. |
| [19. word-optimization-20261014](../research/results/word-optimization-20261014/REPORT.md) | Compare genuine AdamW continuation to twice the steps against a threefold learning rate. | Control/continued/higher-rate fresh 206/212/210 of 240; cold 199/206/211. All retain original answers; all fail full acceptance. | Optimization matters locally but does not settle capacity. A requires-grad digest-order failure preceded the valid rerun; endpoint weights from the failed attempt were not saved. |
| [20. question-position-audit-20261014](../research/results/question-position-audit-20261014/REPORT.md) | Audit wording association with transcript position and source history. | All 34 new state/hunger/sleepiness phrases occur at one index/style each; need phrases already span all six indices. | This is a real data-design confound, not proof the model exploits it. A matched data intervention is needed to test its effect. |
| [21. question-counterbalance-20261014](../research/results/question-counterbalance-20261014/REPORT.md) | Rotate wording within world and intent while preserving frequencies, physical inputs and prior history. | Control/counterbalanced fresh 214/212 of 240, complete 32/31 of 48; cold 206/208. | Removing a demonstrated corpus association yields small mixed effects, not a general repair. New-word vectors still had directions outside the protected span. |
| [22. soft-retention-20261014](../research/results/soft-retention-20261014/REPORT.md) | Replace exact canonical-vector protection with a soft MSE penalty. | Hard/soft fresh 208/214 of 240, exchanges 24/26 of 48, cold 197/202; old answers remain perfect. | Allowing internal drift can improve fitting while preserving measured behavior, but acceptance remains unmet. An overlap guard rejected four phrases before scoring. |
| [23. semantic-retention-20261014](../research/results/semantic-retention-20261014/REPORT.md) | Align training paraphrases to frozen canonical within-type conditioning means. | Soft-control/alignment fresh 196/201 of 240; complete 15/20 of 48; cold 198→188. | A small fresh gain is offset by cold losses. Canonical means may discard distinctions; the alignment proxy is not semantic success. |
| [24. readout-retention-20261014](../research/results/readout-retention-20261014/REPORT.md) | Compare word-only continuation with adaptation of existing speech modules under residual retention. | Initialization/word/readout fresh 207/205/208 of 240; readout cold 226/240 clears cold rate and per-kind gates, but fresh episodes stay 24/48. | One clean subsystem gate is insufficient. Broader readout adaptation can improve cold behavior without solving complete generated conversation. |
| [25. why-gold-replay-20261014](../research/results/why-gold-replay-20261014/REPORT.md) | Replace actual prior replies with gold replies for all 32 consumed Why turns. | Explanations 18→21/32: three rescues, no harms. Cold clarification 32/32 is a different target. | Error propagation contributes but leaves eleven gold-history failures. Clarifying absent context must not be scored as explaining a prior answer. |
| [26. generic-transfer-advice-20261014](../research/results/generic-transfer-advice-20261014/REPORT.md) | Seek generic transfer advice, then triage against local evidence. | One Gemini advisory completed; an additional reviewer was blocked before launch and was not bypassed. Local coverage audit found 42 omitted prefixes. | Useful advice must survive repository checks. No two-model consensus existed; additive inputs, probes and oracle rescues alone do not prove incapacity. |
| [27. why-coverage-audit-20261014](../research/results/why-coverage-audit-20261014/REPORT.md) | Check inherited eligibility filtering for gold-history explanations. | 42/107 valid gold-history body prefixes omitted because an old parent previously answered incorrectly. | A correctness filter appropriate for own-history comparisons was inappropriate after inserting gold priors. Omission is evidence of coverage, not its downstream effect. |
| [28. why-coverage-20261014](../research/results/why-coverage-20261014/REPORT.md) | Match omitted gold-history explanation prefixes against repeated eligible ones. | Eligible/omitted fresh 203/207 of 240, exchanges 21/23 of 48; Why 21→24/32; both still fail. | Coverage repair helps modestly but does not explain everything. A verifier initially used the wrong child receipt; correcting it did not change training or scores. |
| [29. recent-history-20261014](../research/results/recent-history-20261014/REPORT.md) | Keep only the immediate previous question/reply pair uniformly. | 208→203/240 conditional replies, eight rescues/thirteen harms; warm greetings remain 48/48. | Global context shortening is unsupported. Removing older text also changes positions; this is not a pure visibility or layer-localization result. |

### 4.4 Body signals, decoder alternatives and offline oracles — 14 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [30. body-channel-audit-20261014](../research/results/body-channel-audit-20261014/REPORT.md) | Audit the existing categorical head and direct numerical body pathways. | Priority head matches 57/59 training and 49/50 consumed development states; hunger changes direct-conditioning vectors even without category changes. | Numerical information was not absent. Category accuracy and column norms do not establish independent hunger-answer reliability or a causal failure locus. |
| [31. transfer-diagnostics-20261014](../research/results/transfer-diagnostics-20261014/REPORT.md) | Intervene on prefix/direct hunger paths and decode the failed canonical teacher. | Combined hunger first-token accuracy is 25/25 at .15 but 13/25 at .36. Canonical teacher loses 12/177 base replies under free decoding. | Numerical sensitivity is present, boundaries depend on context, and canonicalization can produce substantive errors. Neither a missing-signal story nor distillation is established. |
| [32. canonical-teacher-preflight-20261014](../research/results/canonical-teacher-preflight-20261014/REPORT.md) | Test an offline canonical-language teacher before distillation. | Exact base fit drops 177→165/177 while added fit rises 349→374/462; the zero-regression gate fails. | A proxy gain cannot waive known-good losses. No distillation follows; later free decoding confirms substantive base regressions. |
| [33. body-coordinates-20261014](../research/results/body-coordinates-20261014/REPORT.md) | Change only body-layer optimizer coordinates to centered/scaled inputs. | Both trained endpoints emit identical 240 fresh replies, scoring 193/240 versus parent 194. A separate intent probe reads 22/22 consumed questions from word means. | Correct coordinate transformations and available query labels do not imply better behavior. Local retention-gradient observations did not establish the dominant obstacle. |
| [34. joint-body-feasibility-20261014](../research/results/joint-body-feasibility-20261014/REPORT.md) | Fit independent hunger/fatigue encodings with boundary calibration. | Calibrated independent head gets 576/576 synthetic test vectors, including 441 novel H/F pairs; shuffled-label control 108/576. | Dependency assignment and label thresholds are supervised priors. Numerical feasibility, even perfect on the grid, is not dialogue or episode success. |
| [35. joint-retention-20261014](../research/results/joint-retention-20261014/REPORT.md) | Supply that frozen joint physiology code to the existing speech decoder. | Native/joint fresh 204/205 of 240, complete 19/20 of 48, cold 208/209. All gates do not pass. | Cleaner body features alone provide no substantial repair. Nonzero feature use is not evidence of a causal quality gain. |
| [36. language-readout-20261014](../research/results/language-readout-20261014/REPORT.md) | Apply a frozen offline intent probe to consumed 74000 questions. | Embedding/contextual features classify 21/22 and 20/22 questions, above shuffled controls. | Much task-type information is accessible to this readout. This does not establish the controller uses it or authorize runtime intent classification. |
| [37. binding-retention-20261014](../research/results/binding-retention-20261014/REPORT.md) | Add 64 continuous multiplicative word/world binding gates. | Native and binding endpoints both 209/240 fresh and 25/48 exchanges; cold both 218. Pre-construction loader failure fixed before updates. | The new channel is used but yields no measured quality gain. Additive fusion alone was not proof that interactions were impossible. |
| [38. conditioning-oracle-20261014](../research/results/conditioning-oracle-20261014/REPORT.md) | Replace only current numerical question features using privileged offline task annotations. | Conditional correct replies 201→217/240, 28 rescues/12 harms; wrong-type control 19/240. | The current-conditioning path offers a useful diagnostic direction. An oracle consuming intent annotations is not an acceptable runtime router. |
| [39. conditioning-projection-20261014](../research/results/conditioning-projection-20261014/REPORT.md) | Fit and fold a constrained continuous current-word projection toward canonical conditioning. | Target MSE falls 75.78%; rehearsal unchanged, but contrast exact fit drops 8267→7903/8560. Numerical preflight passes; fresh behavior evaluated separately. | Matching a conditioning proxy can damage decoding. A typed-row preparation failure was repaired before fitting, without changing solver or gates. |
| [40. projection-validation-20261014](../research/results/projection-validation-20261014/REPORT.md) | Evaluate the fixed current-word projection on a new fixture without further fitting. | Native/projection fresh 211/204 of 240, complete 23/19 of 48; projection harms visible descriptions 16→7/16. | A 76% training-proxy MSE reduction does not imply better fresh dialogue. The earlier privileged oracle is a different experiment. |
| [41. projection-recovery-20261014](../research/results/projection-recovery-20261014/REPORT.md) | Give the projected controller a matched 2,048-step readout-recovery stage. | Projected/native/recovery fresh 197/213/202 of 240; complete 20/25/19 of 48. All fail acceptance. | Recovery improves the poor initializer but remains worse than the native comparator. More recovery steps are not justified by this endpoint. |
| [42. previous-conditioning-oracle-20261014](../research/results/previous-conditioning-oracle-20261014/REPORT.md) | Factorially canonicalize numerical previous/current question features, offline only. | 201→218/240 for previous-only and for both; wrong-previous 178. Adding previous to current fails its incremental-gain gate. | The two useful directions are non-additive. Previous-role examples were already present; complete absence was not the explanation. |
| [43. previous-projection-20261014](../research/results/previous-projection-20261014/REPORT.md) | Fold a constrained canonical previous-word projection into the ordinary matrix. | Numerical/rehearsal preflight passes, but contrast fit 8267→7621/8560 loses 646 known responses; no fresh scoring. | Behavioral regression overrides an attractive proxy result. Do not relabel the original numerical gate or advance the candidate. |
| [44. semantic-auxiliary-20261014](../research/results/semantic-auxiliary-20261014/REPORT.md) | Add training-only learned intent prototypes, with a fixed-prototype control. | Native/learned/fixed fresh 204/204/205 of 240; all 21/48 exchanges; cold worsens with auxiliaries. | A better auxiliary classification loss does not establish better decoding. Prototypes were never runtime classifiers. |
| [45. readout-width-preflight-20261014](../research/results/readout-width-preflight-20261014/REPORT.md) | Test function-preserving 64→128 speech-readout expansion on CPU. | All 1,024 checked logits initially exact; +141,120 parameters; isolated decoder latency ratio 1.01149 passes. | Initial function and local CPU feasibility justify a matched quality trial, not a promise of later retention or better conversation. |
| [46. wide-retention-20261014](../research/results/wide-retention-20261014/REPORT.md) | Train the 128-unit speech head against the unchanged-width control. | Initializer/native/wide fresh 200/198/197 of 240; complete 18/15/15 of 48. No acceptance. | More trained units improved fit but not transfer. A post-update audit-count failure was recovered without refitting; individual step losses were unavailable and remain a stated limitation. |
| [47. direct-skip-probe-20261014](../research/results/direct-skip-probe-20261014/REPORT.md) | Scale the known decoder direct-hidden contribution on exact consumed prefixes. | Native gold-first-token count 220/240; removing the skip gives 206, rescuing four and harming eighteen. | Uniform skip suppression is unsupported. These are first-token counterfactuals, not full replies; the hidden vector is multimodal, not a pure language prior. |
| [48. skip-gating-20261014](../research/results/skip-gating-20261014/REPORT.md) | Learn zero-initialized conditional direct-hidden gates. | Native/gated both 217/240 fresh and 29/48 exchanges; cold 229/228. Gate adds 33,280 parameters. | Active learned gating gives no material improvement in this trial. Neither its small isolated overhead nor function-preserving start establishes product value. |
| [49. error-retention-audit-20261014](../research/results/error-retention-audit-20261014/REPORT.md) | Inspect residual-retention gradients on 32 wrong and 32 matched correct training rows. | Median wrong-row retention/CE gradient ratio 3.31%, below the declared 10% trigger, despite opposing directions. | The gate for a correct-only-retention trial fails. Do not turn a local gradient correlation into a global objective diagnosis. |
| [50. cold-history-20261014](../research/results/cold-history-20261014/REPORT.md) | Append 7,150 training-only dialogue resets at genuine stored physical states. | Cold 212→218/240 versus native continuation; fresh 203→202, complete exchanges unchanged at 22/48. All original answers retained. | A real coverage gap can be partly filled without overall acceptance. Amount, history and target distributions changed together, limiting causal attribution. |

### 4.5 Cache provenance, live adapters and calibration — 15 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [51. cache-integrity-20261015](../research/results/cache-integrity-20261015/REPORT.md) | Reconstruct original feature-cache batching and padding lineage. | Two naive regrouped replays fail at roughly 2e-6 hidden drift; 49 creation-geometry batches covering 165 selected rows then replay bit-exact. | Batch/padding geometry affects tiny CPU numerics. Preserve failed audits and recover provenance rather than silently loosening tolerance or claiming every row was replayed. |
| [52. body-phrase-coverage-20261015](../research/results/body-phrase-coverage-20261015/REPORT.md) | Audit whether enough body questions lack near-boundary physiology combinations to justify a curriculum. | 36/91 noncanonical questions miss a cell, 39.56%, below the declared 50% trigger. | The feasibility gate fails; no factorial curriculum is generated. Missing coverage alone is not evidence it caused the dialogue errors. |
| [53. live-attention-preflight-20261015](../research/results/live-attention-preflight-20261015/REPORT.md) | Measure live gradients/retention and reduce padding with exact accumulation. | Full batches fail the 2 s step gate; bucketed microbatches pass at 1.4838 s attention. An unstarted 1,024-update preparation fails row coverage; revised 1,280 covers all rows. | The student must use live hidden states, and retention must protect the full effective hidden output. Exact accumulation can cut cost without dropping examples. |
| [54. live-attention-20261015-v2](../research/results/live-attention-20261015-v2/REPORT.md) | Run a much larger matched live-hidden attention/readout comparison. | Both trained arms emit identical 223/240 fresh replies and complete 35/48 exchanges; initializer 224/240 and 36/48. Still fails. | A 20× response-exposure pilot did not establish adapter benefit. Adapters were active; contention-contaminated timings are not comparative CPU benchmarks. |
| [55. semantic-mix-20261015](../research/results/semantic-mix-20261015/REPORT.md) | Train on genuine word features plus training-only interpolations toward canonical features. | Native/mixed fresh 208/204 of 240, exchanges 24/22 of 48, cold 208/203. | This off-manifold numerical augmentation harms the measured endpoint. Added views also add compute, so it is not an equal-compute augmentation comparison. |
| [56. nonlinear-words-20261015](../research/results/nonlinear-words-20261015/REPORT.md) | Add a residual nonlinear current/previous-word network. | Native/nonlinear both fresh 206/240, exchanges 25/48 and cold 213/240; new channel nonzero. | The negative result is not explained by an unused channel. Additional nonlinear parameters did not help this fixed trial, not necessarily all possible designs. |
| [57. sentence-probe-20261015](../research/results/sentence-probe-20261015/REPORT.md) | Compare a frozen MiniLM sentence encoder with existing word means on an offline intent probe. | 197/198 versus 191/198; +3.03 percentage points misses the declared +8-point integration gate despite passing CPU/storage gates. | Existing features already expose most annotated intents. A better probe score is insufficient to add another encoder, and no controller integration followed. |
| [58. logit-calibration-20261015](../research/results/logit-calibration-20261015/REPORT.md) | Fit a 3,185-scalar affine correction on 49 training-derived vocabulary IDs. | Native/calibrated fresh 210/212 of 240, complete both 24/48; cold 217/218. No acceptance. | A small full-vocabulary-normalized optimization package can preserve old behavior and fit efficiently, without delivering substantial generalization. |

### 4.6 Physiology-gated fitting and retention mechanics — 16–17 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [59. body-gated-logits-20261016-v2](../research/results/body-gated-logits-20261016-v2/REPORT.md) | Compare raw versus learned physiological interactions on a frozen speech latent; fit a 9,457-scalar correction. | Raw/learned fresh 207/217 of 240; learned training fit 7914/7915 and 8551/8560; all acceptance gates do not pass. | Supervised physiological gates improve fitting and some scores without proving generalization. V1 stopped on a phrase-schema key before fitting; V2 preserves that failure. |
| [60. fusion-probe-20261016-v2](../research/results/fusion-probe-20261016-v2/REPORT.md) | Probe previous-question type across known speech-fusion representations. | Raw previous words 32/32, projected words 27/32, joint Tanh 19/32, gated latent 14/32; probe and actual replies disagree in both directions. | Decodability is not decoder use or causal localization. Five probe errors share unseen fatigue wording; inverse/clipped follow-ups do not authorize a representation fix. |
| [61. language-coverage-20261016](../research/results/language-coverage-20261016/REPORT.md) | Match novel body wording against repeated source rows on the fixed 9,457-scalar head. | Novel added fit 416→507/512, but old fit drops to 7911/7915 and 8530/8560; control also loses old fit. | Learning new rows does not imply preserving old decisions. Both arms fail before fresh scoring, so 86000 is not consumed by evaluation. |
| [62. coverage-backtrack-20261016](../research/results/coverage-backtrack-20261016/REPORT.md) | Test fixed positive interpolations after the failed wording update. | Control passes retention at alpha .5; no novel step in [.5,.25,.125,.0625] preserves both old counts. | A tiny positive step is not automatically safe. Both arms had to qualify, so 87000 stayed unscored; no zero-update fallback was called success. |
| [63. fit-replay-20261016](../research/results/fit-replay-20261016/REPORT.md) | Freely decode the 54 training cases selected from exact-fit losses and controls. | Grader accepts baseline/control/full-novel/small-novel 46/43/22/44 of 54; the small step flips two correct No answers to Yes. | Some exact-fit losses are real wrong answers, not merely EOS differences. Directional alias omissions also exist; do not relax retention by dismissing all losses as formatting. |
| [64. decision-retention-20261016](../research/results/decision-retention-20261016/REPORT.md) | Add an explicit old-decision penalty, with a matched longer-budget unconstrained arm. | Unconstrained added fit 507/512 loses 28 old correct rows; penalty preserves all but stays at 416/512. | A retention-aware objective can stall while a larger unconstrained budget still forgets. This does not prove joint constraints are infeasible. |
| [65. retention-slack-20261016](../research/results/retention-slack-20261016/REPORT.md) | Shift all corrected-token biases by a fixed +1 before matched fits. | Penalty arm preserves old fits and reaches 418/512 added; unconstrained reaches 507 but loses 27 old correct rows. | Initial outside-token slack is not enough to repair the learning gate. Keep the original reference anchors and failed outcome. |
| [66. exact-retention-20261016](../research/results/exact-retention-20261016/REPORT.md) | Replace a conservative outside-token guard with actual full-vocabulary margins. | Old 7914/7915 and 8553/8560, zero new losses; added 421/512 remains below 487. | The less conservative criterion helps slightly, but a high final gradient contradicts convergence or capacity-limit claims. Fresh scoring remains closed. |
| [67. retention-precision-20261016](../research/results/retention-precision-20261016/REPORT.md) | Tighten both optimizer and line-search progress floors, preserving the same objective and caps. | Added fit 421→434/512 with no old losses; 78 iterations/601 actual evaluations hit the nominal 600-evaluation boundary. | Numerical stopping thresholds mattered. Report the actual extra closure; the two floor changes are coupled, not separately identified effects. |
| [68. retention-budget-20261016](../research/results/retention-budget-20261016/REPORT.md) | Raise only allowed evaluations/wall time after a demonstrably evaluation-limited fit. | 1,600 closures and 591.27 s still give 434/512 added fits; objective improves only about 5.47e-9. | Here a concrete larger-budget test gave no additional fit gain. Further blind cap increases lack support; this is stronger than guessing from a plateau. |
| [69. retention-rival-audit-20261016](../research/results/retention-rival-audit-20261016/REPORT.md) | Test maximum-rival ties and finite-difference gradient behavior at the saved head. | No active rival ties; minimum rival gap 9.27077 logits. Small-step finite differences agree with autograd. | The local tie explanation is falsified. Strong curvature remains plausible; a numerical probe point is not a retained model or a global feasibility result. |
| [70. retention-conditioning-20261016](../research/results/retention-conditioning-20261016/REPORT.md) | Measure feature conditioning and gate a whitening fit. | Supported Gram condition 29,217.8 is below the 1e6 trigger; transform parity passes, whitening fit does not run. | Feature conditioning and penalty curvature are different questions. A numerically valid transformation is not a reason to ignore a failed feasibility trigger. |
| [71. retention-curvature-20261017](../research/results/retention-curvature-20261017/REPORT.md) | Measure the active retention penalty curvature and local descent directions. | Two active constraints give eigenvalues about 699,774 and 718,615; stiffest-direction penalty/base curvature ratio about 31 million. | Large local stiffness and available descent are measured, not a proof of the global cause. Changing sum to mean is an objective tradeoff, not equivalent preconditioning. |
| [72. retention-scale-20261017](../research/results/retention-scale-20261017/REPORT.md) | Use a mean instead of summed retention penalty over a fixed token set. | Added fit reaches 496/512 with no old correct losses; fresh 199→200/240, episodes unchanged at 19/48, cold 200→183/240. | Training qualification finally passes, yet held-out behavior still regresses: cold Why accounts for 16 of the 17 lost cold turns. Training retention is necessary, not sufficient. |

### 4.7 Cold wording, channel interactions and new coverage — 17–19 October

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [73. cold-why-replay-20261017](../research/results/cold-why-replay-20261017/REPORT.md) | Replay all 32 consumed cold Why cases with frequency-selected familiar wording. | Original baseline/candidate 24/32 and 8/32; either familiar phrase gives 32/32 for both. | The same head can clarify absent history on the same physical inputs. The failed original acceptance gate remains failed; this is a wording diagnosis. |
| [74. cold-why-channels-20261017](../research/results/cold-why-channels-20261017/REPORT.md) | Complete the text/features factorial for cold Why. | Familiar features alone restore 32/32 for both heads; text-only gives mixed/worse scores depending on phrase. | The explicit question-feature route is locally sufficient here. Mixed-channel probes are outside ordinary runtime and do not establish a universal causal locus. |
| [75. why-history-coverage-20261017](../research/results/why-history-coverage-20261017/REPORT.md) | Match new Why wording versus familiar wording across paired warm/cold examples. | Novel training 399→506/512; fresh baseline/control/novel 209/209/212 of 240, episodes 22/23/25 of 48; cold 204/203/206. | Why gains coexist with action/outcome harms outside protected training inputs. Historical-file name collision and missing benchmark schedule were corrected before relevant stages, with receipts preserved. |
| [76. cold-action-feature-replay-20261017](../research/results/cold-action-feature-replay-20261017/REPORT.md) | Swap familiar explicit question features on all 32 cold action/outcome cases. | None of five new Why-clarification errors is rescued; one phrase rescues the separate outcome-content regression. | A feature-only explanation successful for cold Why does not transfer to every task. Text and feature routes remain deliberately inconsistent in this diagnostic. |
| [77. cold-action-channels-20261019](../research/results/cold-action-channels-20261019/REPORT.md) | Complete the wording-channel factorial on the 32 consumed cold action/outcome cases. | Novel original 19/32; joint familiar variants 17/32 and 21/32. Text-only rescues some known harms while creating other errors; two known regressions never recover. | Channel interactions and phrase choice matter. Neither a universal wording fix nor erased grounded knowledge follows from this finite factorial. |
| [78. cold-action-margins-20261019](../research/results/cold-action-margins-20261019/REPORT.md) | Decompose token margins at matched prefixes; audit action-history coverage. | All six known regressions diverge at token one. Weight-only swap reproduces novel argmax in 32/32; bias-only preserves starting choices in 32/32. No cold tried/happened training rows. | This is an input-dependent readout-weight effect, not a bias-only shift. The coverage census motivates a matched data test, not a claim it already works. |
| [79. action-history-coverage-20261019](../research/results/action-history-coverage-20261019/REPORT.md) | Match added cold/warm action examples against warm repetition, retaining old/body/Why decisions. | Cold training 218→255/256; control 213. Fresh starting/control/coverage 181/179/178 of 240; cold 195/196/193. All fail. | Filling a real one-class history gap does not guarantee new-wording transfer. No positive evidence here supports more optimizer budget. |
| [80. cold-wording-replay-20261019](../research/results/cold-wording-replay-20261019/REPORT.md) | Replay every consumed 92000 cold case with two frequency-selected familiar phrasings per intent. | Original starting/coverage 195/193 of 240; familiar starting 231/236, coverage 234/234. All 480 controls and 66 clean-load repeats match; all 1,506 calls finish. | A large joint wording effect is established on this cohort. Three description cases per head fail both familiar variants, in different sets that include original successes; no fresh-conversation fix or pure grounding deficit is proved. |

## 5. Parallel visual work and repository consolidation: 15–19 October

Sources: [art-direction plan](visual_redesign_art_direction.md),
[concept review](../art/concepts/REVIEW_v1.md),
[dated Phase 2 work history](PHASE2_HANDOFF.md), and
[executed integration record](INTEGRATION-20261019.md).
These are presentation/engineering attempts, not additional language-training
studies or evidence of an organism capability gain.

| Attempt | Result | Lesson / remaining boundary |
| --- | --- | --- |
| Presentation-integrity cleanup / PR 7 | Removed or constrained cues that could falsely imply cognition or affect; neural gaze, action-status animations and event identities were tested. | A convincing response animation cannot substitute for an actual neural/action response. Keep science-only information out of blind player observations. |
| Phase 0: calm motion, camera and player chrome | Replaced hopping/ambient decoration with grounded motion, introduced the follow/overview camera, slimmed controls and kept F1/F2 opt-in. | Make meaningful physical events legible without inventing emotion, sleep, memory-retrieval sparkles or background organism behavior. |
| Habitat concepts v1/v2/v3 | Habitat v1 became the approved direction; v2/v3 leaked guide bands/background into the painted scene. | Generated concept fidelity must be inspected against layout constraints. A pleasing illustration can still be unusable as world-aligned scenery. |
| Creature concepts v1/v2/v3 | Creature v2 was selected for the more horizontal profile; v1/v3 remained alternates, with v3 useful for walk references. | A character concept is not an animation rig; phenotype and motion channels still need explicit technical drivers. |
| Object concepts v1/v2/v3 | Objects v3 selected; v2 remained an alternate; v1 contained painted labels. The review also noted player-side fruit/herb associations. | Render from observable shape/colour, never hidden edibility. Consistent appearance across pigments avoids one leakage route but does not eliminate player expectations from art. |
| Asset-generation routes | Initial API quota failures left three textures and flat fallbacks; another 16-asset attempt also failed. A later recorded OpenRouter run supplied the remaining habitat/object assets. | Preserve the failed quota attempts. Asset provenance, model identity and post-processing matter; do not infer an image model identity that its tool did not report. These were historical calls, not calls made for this write-up. |
| First topology-driven painted renderer | Initial branch had a legacy parity-test failure. Review replaced hardcoded-call parsing with a contract for canonical topology use; added continuous ground mass and fixed texture aspect. | Replace an obsolete test with an equally meaningful invariant, rather than deleting the failure. Painted walk surfaces must remain tied to authoritative simulation geometry. |
| Habitat refinement | Props skip ramps; arch rims softened; pillars moved clear of ramps; foreground layering and sprite/procedural fallbacks retained. | Scenery must not hide physical routes or interaction points. Art refinement does not authorize changes to backend affordances. |
| Painted cut-out rig | Added four painted parts, phenotype tint/pattern and grounded gait/turning, keeping the procedural fallback. | Body motion, gaze, fatigue and successful EAT/PUSH cues need authoritative drivers. A deterministic coat pattern is not a completed genome-to-phenotype research milestone. |
| Three-quarter turn trial | A second generated pose was rejected because proportions/flashing did not match; the accepted rig uses mirror/width easing. | Reject an authored asset that breaks temporal continuity. There is still no accepted authored three-quarter turn frame. |
| Seam/ear/rig refinement | Reprocessed the body/leg contours, softened joins and constrained turn width; pale ear plumes remain on very light coats. | Document remaining visual limitations instead of claiming a complete animation vocabulary. Genome-driven variation remains future work. |
| F1/F2 and Talk revisions | Fixed collapsed probabilities, unsupported BBCode, memory-card layout/churn, unreadable Talk background, discoverability and foreground occlusion. | Test the real rendered control, not only node existence or script exit status. Instrumentation should be legible and optional. |
| Screenshot determinism, first pass | Pinned facing, gait and gaze. | Repeated captures exposed presentation-time state that ordinary simulation seeding did not control. |
| Screenshot determinism, follow-up | Found stale foreground geometry after camera placement and unsnapped presented position; fixed both. Live CPU-latency text still varies legitimately. | Control camera/presentation clocks and redraw dependencies. Do not erase genuine telemetry variation merely to obtain identical screenshots. |
| Asset-provenance shipping | A narrow ignore exception ships all 23 runtime records; 9 concept and 23 runtime asset hashes matched at integration. | Hash provenance and redistribution rights are separate. Development assets marked licensing unrecorded remain unresolved for public redistribution. |
| PR 8 reconciliation | Combined learning tip `29fda72`, visual tip `372361a` and already-included committed AGY work. Merge `6621743`, validation docs `c4db051`, canonical main `ad28528`. | Preserve both histories and unexplained dirty work. The separate AGY untracked diagnostic draft was retained rather than silently imported. |
| Talk merge conflict | Combined the visual controls with pending-submit guards, matching ACKs, timeout, reconnect recovery and shared gesture/speech sequences. | UI restyling must preserve asynchronous protocol semantics. Disconnect errors remain visible when science mode closes. |
| Paused F2 regression found in review | Opening memory inspection while paused initially showed a blank panel; now immediately renders the latest authoritative snapshot. Real headless Godot regression added. | Screenshot review found a behavior missed by static contracts. Tests must reject script errors even when Godot returns exit code zero. |
| Integration validation | CPU suite and real pointer/framing checks passed; final 23-frame capture passed. An earlier standalone capture ended SIGTERM after 20 frames; unchanged retry passed. | Preserve the interruption without calling it a model/test assertion failure; its cause was not established. Twenty-one final frames matched the initial capture; the repaired F2 view and real latency text account for the other two. |

PR 8 was deliberately held apart while visual work proceeded, then merged at
Anna's request. Those earlier “keep draft/separate” notes are historical. This
integration changed neither the organism model nor the default checkpoint.
PR 9 subsequently recorded the full-cohort cold wording diagnostic; it was open
for review at the cutoff of this history.

The four-job AGY package also included a bounded **motor-preserve-speech smoke**:
one epoch on 420 collected decisions plus rehearsal preserved the independent
parent's speech and passed its reused motor checks. The broader speech child and
motor-smoke child were separate candidates; their good individual results were
never evidence that a combined candidate passed. The package's raw harness
ERROR/recovered output and earlier empty-SUCCESS attempts are retained in its
[report](../research/results/agy-plan-20261011/REPORT.md).

## 6. What the sequence has taught us

### Measurement and information parity come before architecture explanations

The clearest early reversal required no new weights: fixing withheld offline
memories overturned the apparent verb-routing bottleneck. Later, a ByteLevel
append mismatch, cache batch geometry, phase-specific receipt selection, model
loading order and optimizer stopping floors each changed what a result meant.
These are distinct mechanisms, not one blanket “harness bug” explanation. A
claim about model incapacity must survive the relevant controls first.
Sources: [evaluation repair](../research/milestones/mvp-0.6a-evaluation-repair.md),
[tokenization history](../research/results/terrarium-dialogue-20261010/REPORT.md),
[cache audit](../research/results/cache-integrity-20261015/REPORT.md),
[precision check](../research/results/retention-precision-20261016/REPORT.md).

### Preserve behavior explicitly; weight freezing protects only part of the system

The same motor weights can receive a different dialogue prefix. Raw ancestral
language can remain exact while speech answers regress. Training-only projection
constraints, residual retention and full-vocabulary margins address different
objects. Actual old-reply checks remain essential: small proposed updates really
did reverse correct No answers. Even zero new losses on protected training rows
did not preserve every held-out action/Why response.
Sources: [care-context pilot](../research/results/agy-care-context-20261011/REPORT.md),
[fit replay](../research/results/fit-replay-20261016/REPORT.md),
[mean-penalty trial](../research/results/retention-scale-20261017/REPORT.md),
[balanced Why](../research/results/why-history-coverage-20261017/REPORT.md).

### Training fit, probe quality and numerical proxies are not conversation gates

Perfect synthetic body classification did not yield accepted dialogue. Better
canonical-conditioning MSE sometimes damaged known answers. Accessible intent
labels in word means or sentence features did not guarantee decoder use. Wider
readouts, nonlinear words, multiplication, learned skip gates and two matched
attention pilots all had bounded negative or mixed outcomes. None of those
finite trials proves a universal ceiling for a component or ancestor family.
Sources: [body feasibility](../research/results/joint-body-feasibility-20261014/REPORT.md),
[projection validation](../research/results/projection-validation-20261014/REPORT.md),
[sentence probe](../research/results/sentence-probe-20261015/REPORT.md),
[live attention](../research/results/live-attention-20261015-v2/REPORT.md).

### Coverage and wording matter, but narrow repairs can transfer errors elsewhere

The corpus audits found unsuitable Yes/No supervision, wording/position
associations, omitted valid gold histories and absent cold action/outcome rows.
Some fixes helped locally; some barely changed behavior. Filling cold action
training coverage to 255/256 still failed fresh acceptance. The latest replay
showed a much larger recoverable wording effect at unchanged weights and physical
snapshots. That supports a wording-robustness problem under the tested conditions,
not a runtime lookup table, oracle intent router, or proof that all residual
errors are failures to encode world facts.
Sources: [data hygiene](../research/results/word-hygiene-20261013/REPORT.md),
[coverage audit](../research/results/why-coverage-audit-20261014/REPORT.md),
[action coverage](../research/results/action-history-coverage-20261019/REPORT.md),
[latest wording replay](../research/results/cold-wording-replay-20261019/REPORT.md).

### History should be tested, not globally removed

Deleting history fixed particular greetings while damaging action/reason answers.
Gold prior replies rescued only part of the explanation failures. Empty-history
Why questions have a different correct task—clarification—and training that task
can overgeneralize clarification to other intents. A strong cold score is not
proof of contextual explanation competence.
Sources: [history-path test](../research/results/history-path-20261012/REPORT.md),
[gold-history Why](../research/results/why-gold-replay-20261014/REPORT.md),
[cold Why factorial](../research/results/cold-why-channels-20261017/REPORT.md),
[balanced Why trial](../research/results/why-history-coverage-20261017/REPORT.md).

### More budget is sometimes useful; its benefit must be measured

Early step extensions improved some fresh scores. Later, tighter numerical
progress floors improved added fit from 421 to 434/512, but a larger evaluation
budget left it at 434. Mean penalty scaling then reached 496 while preserving
old training decisions, yet cold generalization regressed. This separates real
optimizer mechanics from a generic request for more compute. An iteration cap,
small loss change and above-tolerance gradient do not establish convergence.
CPU-head microbenchmarks and contended run durations also do not certify laptop
or whole-game latency.
Sources: [doubled budget](../research/results/question-budget-20261013/REPORT.md),
[numerical floors](../research/results/retention-precision-20261016/REPORT.md),
[larger evaluation budget](../research/results/retention-budget-20261016/REPORT.md),
[scaling intervention](../research/results/retention-scale-20261017/REPORT.md).

### Engineering success and scientific interpretation need separate acceptance

A well-functioning MCP call can return meaningless speech. A four-minute scripted
care pass does not establish human playability. A beautiful creature rig can
invent behavioral evidence if its animation is disconnected from executed
outcomes. A successful delegate exit does not prove it edited or tested anything.
Protocol correctness, observational honesty, artifact provenance, measured model
behavior and product experience require their own evidence.
Sources: [MCP review](../research/reviews/sol61-pr6-mcp-handoff.md),
[care acceptance](../research/results/terrarium-care-20261010/REPORT.md),
[delegation package](../research/results/agy-plan-20261011/REPORT.md),
[visual integration](INTEGRATION-20261019.md).

## 7. State at the cutoff and questions still open

| Item | Recorded state on 19 October 2026 |
| --- | --- |
| Canonical integrated repository | PR 8 merged; main `ad28528`, including the committed learning and visual histories. |
| Latest research | Full-cohort cold-wording replay at `dd2a64d`, PR 9 open for review. This history is being added alongside that research. |
| Normal runtime checkpoint | `mvp-0.11`. |
| Optional dialogue catalogue release | `dialogue-20261011`, explicitly experimental and still short of unfamiliar-conversation/care acceptance. |
| Later research candidates | Failed overall acceptance; none promoted or exported as a replacement. Historical “selected” research endpoints are not silently renamed accepted models. |
| Latest conditional result | Starting head 195/240 original →231/240 and 236/240 familiar; coverage head 193/240 →234/240 with either familiar phrase variant. All original controls and clean repeats pass. |
| Persistent description cases | Three per head fail both familiar variants; sets differ and include an original success for each head. This does not establish that no wording works or a pure grounding failure. |
| Newest regression evidence | 494 CPU tests passed, four existing expected failures, one unchanged visual-harness test excluded; the previous integrated real Godot/screenshot checks remain recorded separately. This write-up adds no new model run. |
| Consumed late exploratory banks | 88000, 90000 and 92000; these cannot be reused as fresh confirmation. |
| Prepared but unscored late banks | 86000 and 87000. A prepared fixture or failed qualification attempt does not count as a completed evaluation. |
| Reserved dialogue bank | 22000..22063 remains hash-only, unevaluated. Earlier 16000 and some care “reserved” sets were consumed and are not fresh evidence. |
| Next proposed diagnostic | All 16 description cases, retaining successes/harms, compared under original/generic controls and two prospectively selected source-only shape-and-colour-specific phrases. Not frozen or run at this cutoff. |
| Remaining product evidence | Unfamiliar generated exchanges and fresh whole-episode care with any new voice still need their declared gates and untouched confirmation. Neither conditional replay nor improved training fit substitutes for them. |
| Remaining visual limits | No accepted authored three-quarter turn; light-coat ear plumes; unresolved licensing on development assets. Genome-to-phenotype work remains deferred. |

The main open question is how to make the existing useful behavior reliable
across wording, history and physical contexts together, while retaining old
correct decisions. The evidence does not presently establish a need for a larger
ancestor, a successful universal wording normalizer, or an accepted new dialogue
controller. Those remain hypotheses or proposals requiring their own controls.

## Subsequent integration checks on 19 October

PR 10 was already merged remotely as `5f245b7` when Anna requested its review.
It repairs sequenced speech retries and truthful pointer acknowledgements.
The new tests detect four failures in pre-fix code; all 16 focused tests pass
on the combined PR 9/10 tree. Real-session persistence checks confirm cache
clearing after reset/successful load and preservation after a missing-file load.
The combined CPU suite passes 501 tests with four existing expected failures,
including the real Godot screenshot harness. These are engineering checks;
no research candidate was promoted. See the
[executed PR 10 review](../research/reviews/pr10-validation-20261019.md) for
commands, receipts and the bounded cache's scope. The experimental cutoff and
80-report inventory above remain the historical research snapshot.

## Research continued after integration

| Study / source | What was tried | What happened | What we learned / decision |
| --- | --- | --- | --- |
| [81. description-specificity-20261019](../research/results/description-specificity-20261019/REPORT.md) | Replay all 16 consumed description cases and both research heads with two source-frequency-selected shape/colour questions, preserving physical evidence and empty history. | Specific 1 gives 13/16 for both heads; Specific 2 gives 16/16 for both, versus original 11/16 and 10/16. All 96 prior raw/token controls and 160 clean repeats exact; 320 calls, 55.91 s. | Both heads can emit every accepted description under one fixed tested phrase on this cohort. The other explicit phrase retains three errors, so generic explicitness, universal wording robustness and a grounding-capacity limit are not established. Next test both ranks in full generated exchanges on fresh physical seeds. |
| [82. familiar-exchanges-20261019](../research/results/familiar-exchanges-20261019/REPORT.md) | Test original and two fixed familiar phrase sets in complete generated exchanges on 24 new physical seeds, preserving actual reply history. | Starting original 88/120 turns and 1/24 exchanges; coverage 92/120 and 4/24. Familiar sets give 116/120 and 20/24, then 117/120 and 21/24 for both heads. All 480 archived parsed controls and 90 clean repeats exact. Initial audit catches omitted projection hashes; a separately frozen 134-call exact-replay repair supplies every missing memory capture and corrected audit passes. | The wording effect transfers to new physical worlds and complete exchanges under known questions. It does not establish unfamiliar language or autonomous-care acceptance. Preserve failed instrumentation evidence and repair it explicitly; do not silently backfill captures. Remaining errors involve Why and unattempted actions/outcomes. |
| [83. description-channels-20261019](../research/results/description-channels-20261019/REPORT.md) | Factor transcript text and numerical question features independently, retaining all 16 description cases, both phrases and both heads. | Feature-only gives 16/16 in all four head/phrase conditions; text-only 15/16 except coverage phrase 2 at 16/16. Joint phrase 1 remains 13/16. All 96 prior controls and 224 repeats exact; 448 calls, 79.30 s. | Familiar numerical question conditioning alone suffices for these accepted descriptions. A helpful feature change can interact adversely with changed transcript states. Improve learned joint wording invariance; this is no authorization for a privileged runtime router. |
| [84. why-local-history-20261019](../research/results/why-local-history-20261019/REPORT.md) | Keep all 16 now-consumed new-world Why cases, three wording conditions and both heads; remove only dialogue older than the preceding actual question/reply. | Familiar Why 14→15/16 for either phrase/head, one rescue and zero harms. Original starting 9→12, coverage 10→12, but each introduces one harm. All 96 prior controls and 192 repeats exact; 384 calls, 126.31 s. | Earlier history contributes to some errors; local context neither fixes all cases nor justifies a blanket history filter. Familiar remaining errors follow correct previous replies. Next audit joint wording/history/body-label coverage before proposing a balanced training intervention. |
| [85. why-supporting-rows-20261019](../research/results/why-supporting-rows-20261019/REPORT.md) | Replay every source row matching any new-case Why question pair, target and hunger/fatigue threshold stratum, using exact stored tokens. | All 40 selected rows are generated correctly by both heads; all 40 serialized inputs distinct, all 80 clean repeats exact. 160 calls, 49.94 s. Across 118 matched source/new-case pairs, numerical question features match throughout; sensory matches twice and first-hidden hashes never match. | The represented supporting rows are actually learned. Residual errors involve transfer across other physical/context inputs; neither missing query-pair exposure nor failure to fit these source rows explains them. Hash differences are not causal localization. Next isolate observable physical/body variation from transcript context under a prospectively fixed matched comparison. |
| [86. why-input-factorial-20261019](../research/results/why-input-factorial-20261019/REPORT.md) | Cross source/new structured observations with source/new transcript tokens for every supported new Why pair; source selection ignores model outcomes. | Source/source 23/23, new/new 19/23 for both heads. Source transcript with new observation gives 22/23 and three rescues/zero harms for both; source observation with new transcript gives 20/23 starting, 19/23 coverage with harms. All 92 prior controls and 184 repeats exact; 368 calls, 116.94 s. | Both observation and transcript contribute under this matching; no single context window or scalar cause is established. One rejected negative explanation is a plausible alias absent from the fixed rubric. Next isolate body versus other observed cues and prospectively calibrate semantic aliases, without retroactively changing gates. |
| [87. why-body-factorial-20261020](../research/results/why-body-factorial-20261020/REPORT.md) | Cross four body scalars, remaining observation and transcript for all 23 matched pairs and both heads, retaining successes and the fixed rubric. | Source body alone reproduces whole-observation raw replies: 20/23 starting, 19/23 coverage, with harms. Source body plus source transcript gives 23/23 both; other cues can introduce separate harms. All 184 prior controls and 368 clean repeats exact; 736 calls, 352.87 s, seven tamper rejections; 17 focused tests pass. | Body variation within matched hunger/fatigue strata and dialogue context jointly affect these conditional replies. Other features differ in only seven pairs. No scalar or neural pathway is identified, no fresh conversation or promotion. Next split hunger/fatigue from energy/curiosity with transcript/success controls; calibrate negative aliases separately. |
| [88. why-drive-factorial-20261020](../research/results/why-drive-factorial-20261020/REPORT.md) | Separate hunger/fatigue, energy/curiosity and transcript with new non-body observations fixed; retain all 23 pairs and both heads. | HF only: 19/23 starting, 18/23 coverage with harms; EC only: 21/23 both with two rescues and zero harms. Source HF plus source transcript: 23/23 both while EC stays new. All 184 old controls and 368 clean repeats exact; 736 calls, 218.72 s, eight tamper rejections; 17 focused tests pass. | Neither subgroup alone explains every earlier body effect; EC changes have no reply effect under source transcript, while HF plus that transcript suffices for the conditional rescue. No scalar/neural localization or new physical conversations. Move to a prospective balanced body/query/history curriculum specification with target-policy, retention and fresh whole-exchange gates; alias calibration stays separate. |
| [89. body-context-curriculum-audit-20261020](../research/results/body-context-curriculum-audit-20261020/REPORT.md) | Audit all five consumed training sources and specify a balanced body/query/history curriculum before another fit. | 18,011 rows/2,235 Why rows; no conflicting recorded-input labels, 1,723 aligned and 512 missing-context Why rows, none with inconsistent/unrecognized body replies. Fixed 655 stale history-length annotations at their shared helper; two before-fail cases, 25 after-pass tests. A proposed actual-supported-claim rule preserves all 2,235 Why labels. Independently checked 12,544 symbolic recipes and matched controls, max 87/128 tokens; zero model calls or training. | The omission after incorrect prior replies is a coverage gap, not a full explanation of existing Why failures. Separate truthful non-priority claims from unsupported claims. Next build real physical observations and a 112-row cache/CPU pilot; symbolic recipes are not training-ready data, no fit or acceptance claim. Preserve historical rows/inputs/hashes and all old gates. |

| [90. body-context-fixtures-20261020](../research/results/body-context-fixtures-20261020/REPORT.md) | Instantiate the balanced recipes as physical observations and test cache fidelity/cost before a fit. | 128 deterministic initial conditions; 12,544 distinct numerical/context curriculum inputs plus matched source repeats; all frames/rows reconstructed and recounted. A 112-row pilot per arm passes all live/cache loss and calibrator-gradient checks, exact full-vocabulary compression and bitwise clean-load replay. 41.60 s total, zero weight updates/free generation. | Plain seed resets were sensory-identical; explicitly seed-randomized observable appearances before construction. Full two-arm cache cost extrapolates to 22.32 min, proposed ceiling 44.63 min. Preparation only; authored mistakes, two appearances and empty pilot memories limit scope. Next freeze a bounded full-cache protocol before a separately reviewed matched fit; all behavioral gates remain. |

| [91. body-context-full-cache-20261021](../research/results/body-context-full-cache-20261021/REPORT.md) | Scale the verified CPU preparation to all physical curriculum/repetition rows under frozen resource ceilings. | 25,088 rows/116,736 response-EOS positions cached and compressed; 1,300 rows per arm pass live/cache parity, every position receives full-vocabulary compression/gradient checks, 28 rows per arm replay bitwise after clean loading. All saved labels/offsets/hashes independently verified. 15.14 min construction, 18.39 min total, 2.17 GiB peak; parameters unchanged. | Preparation gate passed, no fit or generated behavior. Clarification is 67.35% of matched targets, so later fitting needs supported-reason retention and false-clarification checks. Next concrete matched parent/repetition/curriculum fit proposal using only the existing small calibrator; preserve all primary/fresh-exchange gates. |

The later studies and preparation audits above add eleven reports to the original 80-report cutoff.
They retain the existing research heads and model/default selection. The 94000
physical-seed bank is now consumed; 86000/87000 remain unscored and 22000 hash-only.
No new language-normalization or history-filter runtime is accepted. The strongest
new evidence is complete-exchange transfer to new physical seeds under fixed
familiar questions, with residual errors and existing unfamiliar-language gates
still intact. The fifth study narrows the next question from training fit to
transfer across physical/context inputs under represented numerical queries.
The sixth isolates effects from replacing those two input groups and records a
negative-explanation rubric limitation without altering the primary score. The
seventh separates body variation from remaining observations and retains the
context interaction, successes and harms; source-input rescue remains diagnostic.
The eighth separates the two body groups and narrows sufficient source input to
hunger/fatigue plus transcript, leaving energy/curiosity and non-body cues new.
The next curriculum must balance these legitimate inputs rather than assume
one group is irrelevant or replace it from an oracle at runtime. The ninth
records a concrete curriculum/data-preflight specification, a source coverage
gap and a metadata-only helper repair; it runs no new model or fit. Its numerical
recipe checks do not establish physical dataset readiness or behavioral progress.
The tenth instantiates and verifies physical fixtures and passes a small CPU cache
pilot. It establishes preparation fidelity/cost for the selected rows; no full
cache, fit or new generated behavior was measured.
The eleventh completes full two-arm cache preparation and numerical checks within
the measured resource ceilings. It establishes a reproducible fit input, with
clarification imbalance documented; fitting and generated behavior remain untested.

## Demo implementation checkpoint — 21 October 2026

Research fits/sweeps were paused for the October 28 talk screenshot. Anna
approved the [implementation plan](DEMO-IMPLEMENTATION-20261028.md), GLM through
Vibe for backend work, Gemini through agy for visual work, agent-side automatic
approvals and use of the existing Vibe allowance. No purchase/fallback budget or
public publication was introduced.

The [harness record](HARNESS-READINESS-20261021.md) separates several failures:
initial spending approval rejection (before inference), a unified Vibe CLI flag
rejection (before inference), a Gemini High image/edit run stopped incomplete,
and a GLM task stopped at its cumulative token ceiling during source inspection.
After explicit allowance authorization, GLM text and file edits passed on the
same Mistral route via the legacy harness. Gemini Flash Low passed native image
reading and editing. A narrower GLM continuation produced the physical ownership
slice. Lesson: cumulative prompt tokens include repeated context; narrow file
ownership and task scope before increasing the token ceiling. CLI/limit failures
do not establish inability of the underlying model.

Gemini produced a creature selector and an [appearance call-path audit](DEMO-APPEARANCE-AUDIT-20261021.md).
Codex reproduced and fixed an unknown-ID fallback defect and corrected keyboard
focus, active-toggle state and duplicate identities. The Godot validator passes.
Coat/pattern and ear/tail parameters reach the painted rig; head scale does not.
Changed-trait pixel comparisons are still required before screenshot acceptance.

GLM extracted physical state into `CreatureState` with legacy habitat accessors.
Codex checked 192 exact pre/post physical snapshots across two profiles/two seeds;
all matched. The full backend suite passed 548 tests with four expected failures; final
combined main passed 549 tests with the same four expected failures.
An earlier sandbox run's socket PermissionError was environmental: the unchanged
host-access baseline passed all 206 terrarium tests. These are implementation
checks, not new behavioral/scientific results. Multi-actor cognition, once-per-world
stepping, actor transport/persistence, genetics/birth and family capture remain
open gates. See the live repository handoff for commits and active worktrees.

## Shared-world backend — 22 October 2026

The [shared-world checkpoint](DEMO-SHARED-WORLD-20261022.md) adds explicit
cognition ownership and a headless population of actual frozen controllers.
GLM-5.3/Mistral through Vibe implemented the cognition container and compatible
session accessors ($2.297022 CLI estimate). Codex implemented actor-bound habitat
operations, once-per-world physics/time, common pre-action observations, rotating
commit priority, independent experience/consolidation and seven-part actor audits.
No research fitting, weights update or new protected-bank scoring ran.

Checks match 192 physical baseline snapshots and eight complete decision/save
snapshots with dialogue. Real single-actor population replay matches legacy
session actions/bodies/working state/memories; two real two-actor populations
replay identically. Scripted conflict tests consume the last item once and
rotate the winner. A reproduced per-actor reset bug reseeded ambient Torch RNG;
CPU RNG forking fixes it while legacy world reset explicitly seeds as before.
The full-suite check also found a constructor-bypassing dialogue fixture; it
now initializes the cognition owner and keeps the original word-history check.
Final local CPU/Godot verification passed 575 tests with four expected failures.

A real 12-step preview yields 24 actor audit records. At tick 3, the second
creature's EAT-rock proposal is rejected to WAIT and written to its memory;
tick 4 retrieval includes that engram. This records computation/outcomes, not a
complete causal explanation or evidence of subjective experience. The CLI can
emit complete numeric records; the game client remains single-creature.

Sequential 40-step local capacity measurements with two Torch/MKL threads show
p95 brain decisions around 24 ms, per-actor throughput 39.42/19.68/13.24 Hz for
1/2/3 founders, and peak RSS 985/1129/1242 MiB. They exclude loading time, disk
logging and the Godot client, and do not certify the target laptop/UI gate.
The unattended default flat layout still lets the primary reach zero energy,
including in the one-creature baseline; do not blame that basic feeding problem
solely on population scheduling or call the capacity run a playability success.
Next are multi-actor IPC/client/save integration, mutual perception and an actual
feeding/play loop, then genetics/birth and the family screenshot.

## Population transport, Godot inspection and saves — 22 October 2026

The [two-founder integration guide](DEMO-POPULATION-TRANSPORT-20261022.md) records
actual CPU controllers driving two Godot rigs over one loopback TCP connection.
IPC 1.5 actor envelopes preserve primary compatibility views; local stable-ID
selection binds camera, dialogue, touch and F1/F2/F3 inspection to the actor.
Population save1.5 stores one shared world and independent actor continuation;
legacy1.2–1.4 loads yield one primary, and population reload restores actor count.
The default one-creature launcher/IPC/save remains compatible. No fits or new
scientific sweeps ran, and no genetics/birth or playability acceptance is claimed.

GLM/Vibe produced backend helpers, adapter, persistence and tests. Codex found
and corrected a boundary scheduling regression, implicit-target SAY replay,
physical touch validation, stale retrieved-memory views and late metadata
conversion during save commit. The latter reproduced as a rejected corrupt save
changing live tick1 to21; staged cognition validation now leaves the whole saved
live state unchanged. A real seed137 two-brain session saves mid-frame after
dialogue and continues identically after loading into seed999, excluding only
wall timing fields. Additional checks cover malformed second actors, actor count
migration, common pre-action proposals and once-only shared world advancement.

Gemini/agy produced frontend rig lifecycle/selection/projection and validators.
Codex reproduced null-initial-telemetry failure, replaced a local/tmp test-fixture
dependency with a labelled repository fixture, cleared stale actor content,
added actor identity to every inspector and fixed toolbar overflow. The toolbar
negative control fails without clipping and passes with it. Twenty-five actual
TCP frames and a fresh four-decision capture verify the runtime; the guide
includes the corrected engineering screenshot. Final complete local CPU/Godot
suite: **597 passed, four pre-existing expected failures in128.84seconds**.
A portability follow-up made both Python contract checks require the committed
fixture; the two affected checks passed in4.20seconds.
A first full run had596 passes and the expected failures plus a test-import
integration error; that was corrected. The TCP timeout was a test waiting for a
command field absent from pause ACKs, rather than a backend routing failure.

Harness stops remain part of the record. Vibe's token cap and cumulative session
turn cap stopped two invocations; the later continuation produced runnable code
and was interrupted during a stalled provider call. This slice reports
$23.5383524 in CLI estimates, cumulative$30.360195 including earlier harness work;
no balance/invoice was verified or purchase/fallback made. Gemini initially made
more than120 successful inspection calls without edits; a preserved, narrowed
same-conversation continuation produced the frontend. These observations do not
establish model capability limits or a controlled cause of the stall. Repeated
large-context discovery costs money; narrower implementation slices and concrete
review findings are preferable to simply raising ceilings.

The longer unattended capture still depletes bodies. Next work is mutual
perception, reachable food and an engaging caretaker loop, followed by genuine
inheritance/birth and final family capture. A capacity or transport check is not
a fun-game result. The prototype F3 layout also needs final screenshot framing.

## 8. Keeping this history useful

Add an entry when an attempt reaches an informative result or stops at a declared
gate. Record the source report, intervention, matched comparator, result type,
failed preparations and decision. Preserve old failures when a later method
succeeds; label a superseding measurement instead of rewriting the past.

Update the cutoff/state section when acceptance, runtime selection or a reserved
bank's status changes. Keep detailed raw runs and protocols in their established
locations, and keep operational health in the live handoff. Do not import chat
transcripts, private personal material or every optimizer step into this document.


## 22 October — feeding patches, peer targets and normal-view care

[Implementation and evidence](DEMO-PLAY-LOOP-20261022.md). The transport-only
population could deplete while repeatedly approaching a nest. A real diagonal
motor endpoint was 0.2500000000000001m from its target: the strict 0.25m selector
boundary kept contact-only exploration off. A common 1e-9 absolute tolerance fixes
motor/validator/selector agreement; a negative regression reproduces the failure.
Contact correction alone did not prevent depletion in the original resource
layout. Nearby ordinary berries caused actual feeding at tick 2; distant random
replenishment still left both founders depleted in the 100-tick diagnostic.
Prepared local four-second regrowth patches enabled repeated successful feeding.

GLM/Vibe added peer-inclusive observations and existing typed LOOK/APPROACH/
RETREAT targeting, with safe EAT/PUSH rejection. Body snapshots remain separate
from shared objects; visible coats map into existing circle/color inputs, with
identity and simulator affordances excluded from neural tensors. This provides
co-presence/targeting, not demonstrated social understanding. Gemini/agy added a
read-only selected-actor care card and validator. Codex integrated, corrected
save-test session metadata, stale layered moving-target routes, peer gaze and
null card states, and measured real controllers on CPU. No model weights changed.

The short 100-decision feeding regression passes with peers present. The first
600-simulated-second unattended run recorded 113/122 meals but primary energy
reached zero at tick 1358; neither creature slept. That draft preceded the route
review fix. After that fix, the same seed fed 116/124 meals but the primary
again depleted, at tick 1467 (586.8 simulated seconds), with repeated late WAIT
proposals away from food; no sleep was observed. Banks remained bounded at 50.
Final long-run output and full suite counts are in the
[acceptance receipt](../artifacts/play-loop-20261022/acceptance.json). Initial-world
preparation and replenishment changes are disclosed rather than attributed to
learning. Breeding, inherited traits and the full interactive family play loop
remain open; historical fits/sweeps stay paused. Both delegated tasks stopped;
usage estimates and token-cap stops are recorded without native private configs.


## 22 October — diploid traits, real birth and an inspectable family

[Family implementation and evidence](DEMO-FAMILY-20261022.md). GLM/Vibe added
explicit diploid coat/metabolism/recovery loci, recorded one-from-each-parent
allele origins, an eight-second world-owned birth and saved family state.
Gemini/agy added selected-actor lineage/traits, authoritative eligibility reasons,
a pairing button, pending timer and real event display. Codex integrated the
contracts and reproduced legacy-scale loss and acceptance of corrupted primary
physiology; both were fixed, including migration re-save/reset, primary phenotype
commit, same-parent allele forgery, model/checkpoint portability, parent order,
pending-parent validation and UI command/error/layout behavior. Child histories
start genuinely empty; the frozen learned controller and weights stay unchanged.

The original layout did not reliably bring both parents into the nest. Nearby
food/pointing preparations failed several short engineering checks. Moving the
founder/meal scenario two metres left yielded two actual learned meals at tick 2
and immediate eligibility, without body/action overrides. That layout regressed
the existing unattended feeding check, so it is explicit `--family-demo`, while
the standard layout retains its regression. A genuine Godot button capture pairs
at 0.8s, births once at 8.8s, shows the zero-history juvenile and then its own
three decisions. Pending/post-birth saves resume deterministically and reset
returns the original founders. The child expresses actual 1.025 metabolism and
recovery factors from 1.0/1.05 parental alleles; no neural weights are averaged.

Final CPU/Godot suite647passed/4pre-existing xfailed141.19s. Three-controller
headless throughput was11.75 decisions/s/creature, p95~27–28ms, peakRSS1244.47MiB
on Ryzen7PRO4750G with2threads. This is runtime engineering evidence, not a model
capability/generalization result. Forty simulated seconds without caretaker
intervention depleted one adult and the child; the child ate no meals. A nearby
ordinary food offer and an offset spawn-position diagnostic also failed to make
it feed in their short windows. Feeding/rest/playability remain open; family
capacity and a screenshot do not certify the planned ten-minute game session.
Research fits/sweeps remain paused. Curated receipts include both the implemented
mechanisms and these negative attempts, without private native provider logs.


## 22 October — explicit care and reviewed newborn diagnostics

[Care guide and engineering evidence](DEMO-CARE-20261022.md). Ordinary food plus
pointing failed to produce a newborn meal over twelve decisions. GLM/Vibe's
saved-state replay exposed the at-contact APPROACH mask renormalizing tiny
alternative probabilities into PUSH/EAT on the nest, followed by the berry
being pushed out of reach. Codex rejected a counterfactual target claim that
remapped slots while retaining old logits. A corrected fixed-slot, captured-
logit check predicts a different first choice only; it does not establish a
feeding fix. The controller, masks and learned weights remain unchanged.

Codex added typed, physical hand-feeding: validated actor/hand/item distances,
real resource consumption/regrowth, actual nutrition/body change and a separate
caretaker receipt. No simulated neural action, reward or memory supplies credit.
History is bounded and saved; malformed histories reject atomically. Gemini/agy
drafted the Godot control and validator. Its final harness status retained a
503/error after completing the draft/tests. Root review reproduced stale feed
labels after reset, corrected snapshot history rebuilding and single-primary
selection, and replaced fixed placement with layout below the actual lineage
panel. F6 allows care without moving the physical mouse hand to the HUD.

Three actual CPU controllers completed a scripted caretaker engineering run for
600 simulated seconds/1,500 decisions, with midpoint save/reload equality, no
zero energy, memories <=50 and final regrowth queue two. Assisted feeds were
83/60/75; actual neural meals were 6/30/10. All ended at fatigue one and zero
sleep episodes. The script moves existing food and explicitly supplies care;
it is neither unattended survival nor a completed human playtest. Frequent care
and missing rest remain the next playability problems. No new training, provider
purchase, fallback or public publication occurred. Curated artifacts preserve
these negative outcomes and the corrected method alongside the implementation.

Actual mouse/F6 capture first failed despite successful pointer acknowledgements:
paused hand movement published no snapshot, so the UI retained old readiness.
Codex fixed paused hand/pointer/grab broadcasts and added a TCP regression. The
repeated capture then consumed the real 0.45-nutrition berry, changed the newborn
from energy0.55/hunger0.75 to1.0/0.075, and retained zero decisions/memories.

Final local CPU/Godot suite:653passed/4pre-existing xfailed141.14s; focused
feeding/UI/server checks17passed11.46s. Previous family CI39793109769 completed
SUCCESS after retrying only its cancelled Godot system-package setup job.


## 22 October — versioned rest and calmer care

[Rest guide and evidence](DEMO-REST-20261022.md). A 180-second continuation of the
actual legacy family had 241 night ticks per actor, no night/nest ticks and no
sleep episode. The controlled night/nest WAIT test still consolidated once.
This separated eligibility from broken consolidation bookkeeping; it did not
explain the neural policy's nest avoidance.

The explicit new family scenario now uses cozy-v1: quarter energy expenses/basal
hunger growth (full food benefit), plus deterministic fatigue rest with hysteresis
and a25-tick minimum. Brain proposals remain computed/audited while the body
executes typed WAIT/source physiology; no engram or reward credits the overridden
intent. Night fatigue rest may sleep in place and uses the existing 25-tick sleep
consolidation path. Legacy worlds and old missing-profile saves retain behavior.
Genotype parameters, controller, weights, encoder and selector remain unchanged.

GLM supplied a backend/save draft, hitting local token limits twice before tests;
Gemini completed source-aware UI and synthetic checks. Codex added backend checks
and reproduced missing profile metadata in audits, acceptance of incoherent rest
save state, and stale rendered rest/sleep after legacy snapshots. Fixes include
staged profile/counter/motor validation, explicit audit configuration, stale flag
clearing and wrapped/dynamic sidebar layout. The learning header now counts
consolidations, since multiple rest episodes can occur within one night.

In the frozen 600-second/1500-step assisted check, hand-feeds fell from 218 to 11
(4/2/5); actual neural meals were 27/63/24. Rest episodes 16/11/11, actual sleep and
consolidations 4/4/3, minimum energies.4460/.4463/.4437. Midpoint saved state matched;
banks 10/28/16, regrowth queue 1, care ring 11. A post-review repeat matched every
statistic apart from wall time. The combined profile changes task difficulty and
trajectory; no separate causal contribution or learned improvement is claimed.

Actual TCP/Godot capture at tick 323/129.2s shows the offspring proposing APPROACH
while physiology executes WAIT, zero memory write for that transition and its
first consolidation receipt. An initial capture incorrectly checked the oldest
F3 row as if it were newest and timed out after its assertion; the corrected
chronological check passed. Full initial regression found 660 passes plus two
obsolete exact-field snapshot assertions, updated for four additive fields and
legacy defaults. The human family playtest remains open; research stays paused.

Final CPU/Godot suite: 662 passed, 4 pre-existing xfailed, 145.69s. Focused
rest/transport/UI checks: 38 passed in 16.62s. Curated receipts preserve both
Vibe token-cap exits and original failed checks without exporting native logs.

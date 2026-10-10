# Conversation-first development — 2026-10-10

The installed care controller answers `Hungry.` regardless of the question.
Anna's laptop trial made conversation the next product gate, including a plain
`Hi!` greeting at different body states and dialogue positions. This report
records local development, not a successful conversational release.

## Method

Authored five-turn supervision is paired with actual numerical observations,
legitimately retrieved engrams and recorded physical outcomes. Experience
fixtures cover an untried object, rejected eating, successful pushing and a
successful meal. Constructor IDs locate objects for experimental interventions;
the shared encoder excludes hidden type, edibility, nutrition and object names.
Cue counterfactuals vary actual visible shape and colour while preserving body,
questions and physical intervention. Body questions include both sides of the
hunger/fatigue thresholds, and `Why?` requires the preceding question.

The ancestor and motor parameters are frozen. Speech experiments first train
the existing query, then an optional residual decoder (66,112 parameters), and
then a numerical observation conditioner (8,896 parameters). Frozen features
can be cached only for the latter experiments. Complete-prefix and cached loss
and gradients are compared in tests. Final training verifies every frozen
parameter and all 28 raw ancestral-language retention losses exactly.

Evaluation greedily generates complete responses and appends those generated
responses to subsequent history. It resets history between worlds and isolates
stored memories. Scoring uses bounded complete-utterance equivalents, not keyword
presence or a model judge. Development phrasing was used adaptively; its scores
are not blind phrasing-generalization evidence. The separately prepared 48
reserved worlds, seeds 16000–16047, have not been evaluated.

## Negative results

| Experiment | Correct development turns | Complete five-turn episodes |
| --- | ---: | ---: |
| Installed three-word head | 0/120 | 0/24 |
| Speech query/body query | 16/120 | 0/24 |
| Residual decoder | 91/120 | 8/24 |
| More data/cue counterfactuals | 92/120 | 5/24 |
| Numerical conditioner/question contrasts | 55/120 | 2/24 |
| Live tokenization parity/contextual Why | 62/120 | 4/24 |
| Native final-text query, fresh decoder | 76/120 | 5/24 |
| Stronger constant learning rate, same cache | 50/120 | 0/24 |
| Nonlinear numerical body encoder | 88/120 | 9/24 |
| Speech-only upper QKV adapter / balanced turns | 89/120 | 10/24 |
| Fixed-history question contrasts / repeated greetings | 90/120 | 10/24 |
| Actual current/previous word projection | 106/120 | 16/24 |
| Further numerical/body fit, other speech weights frozen | 106/120 | 16/24 |
| Paired physiology contrasts with original rehearsal | 108/120 | 15/24 |
| Focused distinguishing-token continuation | 101/120 | 11/24 |
| Complete body-combination contrast coverage | 110/120 | 18/24 |
| Own generated-history recovery | 113/120 | 17/24 |

The query result used the original matcher. A subsequently verified greeting
alias (`Hiya`) raises it to 31/120, still zero complete episodes. Keep the
original result and the correction separately; neither passes acceptance.
The parity/Why experiment describes 8/8 pointed visible cues correctly but
answers only 6/16 contextual Why turns correctly. These failures do not establish
that a larger ancestor is required.

A decisive input bug was found: the installed ByteLevel tokenizer adds a prefix
space to each runtime append. Encoding a whole training transcript produced
different token IDs despite the same apparent text. Training now assembles and
caps IDs exactly like live question/reply appends. The native final-text-token
speech experiment scored 76/120 turns and 5/24 complete exchanges, including
22/24 greetings and 8/8 each for visible captions, attempted actions and outcomes.
Its first-question control greets correctly on 144/144 snapshots, but 17/96
non-greeting first questions fail. After a five-turn exchange, only 15/24 added
greetings pass. This is a question/history and body-answer reliability failure,
not a failure to produce a greeting token. The stronger constant-rate pass degraded results to 50/120 turns. Exact
teacher-forced training response fit in the better native checkpoint is only
10,437/11,854 (88.05%), including about 75–77% body answers despite 97.33% token
accuracy. The 1,168-parameter nonlinear body encoder improves to 88/120 turns and 9/24
complete exchanges but still fails acceptance, including 20/24 greetings.
A speech-only rank-8 QKV correction on the last two transformer layers scores 89/120 turns and 10/24 complete exchanges; the ancestral weights
remain frozen and corrections are gated out of raw-language and motor forwards.
The revised objective contrasts current questions at identical longer
histories and observations, instead of mostly empty-history questions. The
new 768 six-turn training dialogues include repeated greetings, unpunctuated
Hi/Hello and the adaptively used Why though? wording. Development and reserved
files remain byte-identical; reserved phrasing is still disjoint and untouched. This run reaches 90/120 correct turns and 10/24 complete exchanges, including 21/24 greetings; body answers and contextual Why still fail.

The actual-word comparison adds a speech-only numerical projection of the actual current and previous caretaker words, using mean frozen word embeddings. It trains from the nonlinear-body checkpoint with attention corrections disabled. The selected 8,000-step checkpoint reaches 106/120 correct turns and 16/24 complete exchanges, with 23/24 greetings. Sleepiness (4/6), needs (3/5) and contextual Why (11/16) remain below acceptance. The ancestor and all non-speech parameters are bitwise unchanged. The repeated Hi! control passes 23/24. Teacher-forced whole-response training fit is 11,213/11,854 (94.6%): all 1,431 greetings and 1,213/1,214 Why examples pass, but body and binary-body fit remain only 2,124/2,485 and 2,036/2,315. The fresh-question control reaches 232/240, including 144/144 greetings; body questions still account for all eight errors. A narrower continuation trained only existing numerical/body conditioners while keeping the word projection and decoder frozen. It ties at 106/120 turns and 16/24 complete exchanges: hungry rises from 9/10 to 10/10 while state falls from 16/19 to 15/19. It is not a reliable improvement.

These are adaptive development results from authored, bounded conversations. Strong first-question and greeting controls do not establish general conversation. Remaining work must improve body-answer fit and robustness under generated history before consuming reserved worlds or replacing the live care checkpoint. No reserved evaluation has
occurred. The native path’s first attempt failed before training
because query removal occurred after embedding concatenation. The fix is exercised by a native-prefix parity test.

## Verification and promotion status

Full CPU suite: **343 passed, 4 expected failures**, 90.63 seconds. Tests cover
motor and raw-language isolation, strict checkpoint loading, old-checkpoint
compatibility, unprivileged feature boundaries, generated-history replay,
chunk-tokenization parity and cached-loss/gradient parity. Wisdom Care Stage A
freeze verifies all 45 files unchanged. No external teacher, reviewer, outcome
judge, paid API, GPU job or remote publication was used.

No dialogue candidate has passed the prospective gates or been installed.
The care-v3 checkpoint and paused MCP backend remain the rollback/runtime.
The gates require at least 90% relevant turns, 80% complete five-turn episodes,
95% greetings and 80% per other response kind, plus first-question/warm-greeting
controls and fresh care regression. Only a passing development candidate should
consume reserved worlds. A hands-on player trial remains necessary afterward.

Canonical live state and full artifact provenance:
`runs/caretaker-mcp/LEARNING-HANDOFF.md`. Compact original measurements:
[DEVELOPMENT.json](DEVELOPMENT.json).

## Paired physiology comparison

Source `mochi/experiments/terrarium_body_contrasts.py`, first run at local commit
95b95db. Adds 1,024 authored responses in existing training worlds14000..14031.
Within each pair, current question, neutral prior words/replies, visible scene,
energy and curiosity are identical. Hunger/fatigue differ across clear and
near-threshold cases. Targets use observed physiology only; no hidden affordance
truth or runtime intent labels. Existing 11,854 dialogue rows provide rehearsal.
Batch: eight complete pairs plus16kind-balanced original responses;6,000steps,
meanCE per response. All existing speech modules train; ancestor/motor frozen.

Selected6,000step candidate9b184bf51d277966af315fba8245e20a9e7b39f8ec36e4430d91d5cdfe9a0c0f:
108/120turns,15/24episodes; greeting24/24,hungry10/10,need5/5,sleepy5/6,
state13/19,Why11/16. Thus the overall turn gate passes but complete exchanges
and state replies fail. Combined body training fit rises4829/5824→5403/5824
(82.9%→92.8%), still incomplete. All frozen parameters/raw28language losses exact.
No promotion or reserved evaluation. A focused follow-up keeps data/modules
unchanged and adds0.5CE on the first differing answer token in each pair.
The unchanged common answer prefix makes that position a direct supervised
physiology distinction; this is a training objective, not a runtime decoding rule.

The focused continuation (sourcef67a6c9, selectedstep2000) fails:101/120turns,
11/24episodes. Body fit5204/5824 declines versus its parent5403/5824.
It is not promoted. This single continuation does not isolate the auxiliary
loss effect from renewed optimization. A coverage defect was then identified:
paired state/need fatigue crossings held hunger at.65, so the new pairs lacked
explicit fatigue-priority crossings at lower hunger. The corrected source7f1c49a
adds all16H/F combinations per question kind (2560responses), balances body
pair kinds, and retains original dialogue rehearsal. New4000step run starts
from the stronger basic-pair parent9b184... with original response loss (no
focused auxiliary). Eight targeted tests pass5.16s, including full grid coverage
and identical question/contrasting target assertions. Reserved remains untouched.

The corrected full-grid run selects4000steps:110/120turns,18/24complete exchanges;
greeting24/24,hungry10/10,need4/5,sleepy5/6,state15/19,Why12/16. Body training
fit7038/7360(95.6%), overall14089/14414(97.7%). All frozen parameters/raw28
ancestral losses exact. Fresh-question control239/240:state19/19,greeting144/144,
all other kinds perfect except sleepy5/6. The same state snapshots/questions
thus produce different answers when preceding dialogue/previous-user features
are present; this does not isolate which of those two history paths causes it.
The installed numerical-only care classifier also gets19/19state classes right;
it is a control on available physiology, not a conversational judge or solution.

Own-history recovery comparison is active. It rephrases32native training worlds
into64exchanges beginning with Hi/Hello where greetings occur, with already-seen
body/Why question wording. Observations, experienced outcomes, and original
correct-answer supervision remain fixed. Actual checkpoint replies (including
mistakes) form subsequent prefixes. Eight such rows plus eight original rehearsal
responses and eight complete body pairs form each32response batch. No external
teacher/judge, runtime intent labels, backbone training, or reserved evaluation.
Recovery here means correct next answers under own history, not explicit error
acknowledgement or a live action-policy rollout. Replay now mirrors the live
empty-response fallback(...); nine targeted tests pass16.74s.

Recovery selectsstep2000(tied4000):113/120turns,17/24episodes; greeting24/24,
hungry10/10,need5/5,sleepy6/6,Why13/16,state15/19. It improves Why/binary/need
accuracy but still fails complete-exchange and state gates. All non-speech
parameters/raw28losses exact. Reserved untouched. No candidate installed.

A follow-up reuses the existing care classifier's frozen4→16ReLU body features
in the speech conditioner's existing16→64 projection. It adds no parameters or
runtime intent rules. Classifier parameters must match original care-v3 exactly.
The original bodyMLP's first layer is unused/frozen in this optional mode; effective
trainable speech parameters141632. The projection is initialized by least squares
to the parent's body conditioner on training bodies only(rcond1e-4,MSE0.000558).
A checkpointed boolean defaultsfalse for old checkpoints. Strict loading rejects
feature mode without its classifier/conditioner, before mutation. Focused67tests
pass11.85s; full343passed4xfail90.63s. State19/19 numerical control supports
trying this representation, not a claim that reuse will improve conversation.


The frozen hidden-feature follow-up selected4000steps (SHA6933a3393a7453f6d4b4ae2e14582cdca1e7cedbdae6cedf94d6af1c1d73b561):114/120turns,18/24episodes;
state16/19,Why13/16,all other kinds perfect. Non-speech parameters and all28raw
ancestral losses remain exact. It failed the complete-conversation gate. Six
failed word comparisons in its saved generated histories were decomposed into
raw LM projection and trained correction: all six raw pairwise margins favored
the expected word, and the correction reversed them toward sleepy. This rules
out raw logits overpowering a correct correction on these selected cases; it
does not establish raw-LM grounding or full-vocabulary accuracy. Diagnostic and
its source are preserved under /var/tmp/mochlings-dialogue-20261010.

The categorical follow-up uses the existing frozen neural care classifier's
predicted class (onehot3), all4rawdrives and9paddingzeros in the existing16→64
speech projection. No simulator answer labels, intent parser, forced replies or
new parameters. It follows the classifier prediction even when that prediction
contradicts an oracle threshold (tested). The original classifier is unchanged.
It starts from the hidden-feature candidate and repeats the4000step schedule,
full factorial body pairs, original rehearsal and freshly collected own-history
recovery. Therefore improvement is a continuation result, not an isolated causal
comparison of representations. Effective trainables141632; LS initialization on
training bodies only has MSE.05273813.

Selected4000step SHA45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84:
118/120turns,22/24complete exchanges; greeting24/24,state19/19,Why14/16,
all other kinds perfect. First-question control240/240,including144/144greetings.
WarmHi after five turns24/24; full six-turn exchanges142/144turns,22/24episodes.
All frozen non-speech parameters and raw28ancestral losses exact. Focused68tests
pass6.31s; CPU344passed4xfail59.08s. Codea47ae2b is local only. Source snapshots
match prospective plan hashes. Frozen manifestcategories-validation-manifest.json
records checkpoint/code/data/scoring hashes before opening reserved48episodes.
Reserved, fresh care and real Godot checks are active; no dialogue candidate
installed at this point. Criteria and literal matcher remain unchanged.


The first and only frozen-candidate reserved evaluation failed:194/240turns
(80.8%),18/48complete exchanges(37.5%). Kind counts:greeting48/48,clarify16/16,
thanks16/16,tried15/16,happened11/16,see12/16,hungry21/27,sleepy5/7,
state32/40,need5/6,Why13/32. Errors include treating the unfamiliar Why wording
as a request, and confusing attempted action with outcome. Some replies are
related to the question, but the existing prospective complete-utterance matcher
and aliases were retained. No posthoc semantic forgiveness/model judge. This
supports bounded development learning and greeting reliability, not robust
conversation across unfamiliar wording. Reserved16000..16047 is now consumed;
do not tune/select another candidate on it. New experiments require prospective
new untouched wording/worlds.

Real Godot validation passed all10in-engine pointer/protocol cases and framing
checks on this exact candidate; its speech check only asserts a nonempty reply.
Fresh care corefeeding48/48 and compoundfeeding18/18/touch100%passed, buttoy
push12/18(66.7%)failed. All6hello→Hi! trials failed; all12without speech or
with lookcue speech succeeded. Failure includes an EAT on the toy rejected as
not edible. Motor weights remain frozen, but generated speech is appended to
shared context. A matching originalcare-v3 comparison is pending. An initial
baseline comparison accidentally used flat_debug instead of layered_habitat;
its results are excluded, preserved and identified as invalid for comparison.
Continuous600tickcare traces are still being completed. No dialogue promotion.


The corrected layered_habitat baseline comparison passes:feeding18/18,
toy17/18,touch100%,same11201..11206worlds/question fixtures. Thus candidate12/18
toy success is a real regression against installed care-v3 in this fixture set.
Exact metric/trace comparison is preserved. Parameter equality alone was
insufficient: generated replies become motor-context input. Future attempts must
rehearse the existing motor heads with actual new speech histories while freezing
the selected speech checkpoint, and add diverse training phrasings before a new
prospectively untouched wording split. Do not merely retrain on consumed reserved
phrases or relax the matcher. The current candidate remains experimental.


Completed600tickcare validation:11401,11402,11404 each consume11/11meals,
minimumenergy.397,maximumhunger.772. Seed11403 consumes8/9,leavesfood pending,
minimumenergy0,maximumhunger1. Final failures:toy_push_rate,continuouscare11403.
These four traces are preserved; no aggregate success claim. All experiment and
validation jobs have finished. Installedcare-v3 and publishedbridge SHA256s
verified unchanged; StageAfreeze.py verifies45files. No dialogue promotion,
paid/external model calls,GPU,push or publication. Code/report/design are local;
portable Git bundle refreshed after the final result commit.

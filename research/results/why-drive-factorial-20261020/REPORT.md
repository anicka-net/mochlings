# Why hunger/fatigue × energy/curiosity × transcript — 20 October 2026

Completed. Protocol, driver, independent audit and descriptive contrasts frozen
at **6736a53** before inference, extending PR 14 at **d1b7b98**. All 736 planned
calls and audit checks passed. No training, runtime change or model promotion.

## Question and fixed comparison

The preceding study established body/transcript input effects but changed four
body values together. Here we separate **hunger/fatigue (HF)** from
**energy/curiosity (EC)** and cross both with the transcript, fixing all non-body
observations to the new case. Neither group is assumed irrelevant. These are
observable inputs, not hidden-state interventions or a neural localization study.

Keep all 23 previously matched pairs, both frozen checkpoints, 19 accepted
baselines and four errors per head. There are 13 physical case/turns and 17
source rows; wording variants and repeated source rows are correlated. Matching
uses exact question pair, authored target, hunger/fatigue threshold stratum and
minimum source path/index, unchanged from earlier studies and independent of
new outputs. Labels select offline diagnostic pairs and grade replies; they are
absent from neural inputs. HF differs between source/new in 16 pairs, EC in 19.

Cell order is **HF / EC / transcript**, with S=source and N=new. These letters
have a different meaning from the prior body/other/transcript table. All cells
retain new non-body observations, empty memories, identical numerical question
vectors and the new-case seed. Source tokens are exact stored training tokens;
new tokens are exact actual previously generated history. Hybrid observations
are counterfactual inputs, not new physical trajectories.

Four conditions reproduce the prior study first: NNN→old NNN, SSN→old SNN,
NNS→old NNS, SSS→old SNS. These 184 controls gate 184 new combinations, followed
by 368 clean-loader repeats. CPU2, greedy, 16 output tokens, 128 context tokens,
540-second cap, no retries or new worlds/phrases. See [PROTOCOL.md](PROTOCOL.md)
and `research/tasks/why-drive-factorial-20261020.json`.

## Results

Accepted replies out of the same 23 pairs, under the unchanged primary rubric:

| HF / EC / transcript | Starting | Coverage |
| --- | ---: | ---: |
| NNN: new baseline | 19 | 19 |
| SNN: source HF only | 19 | 18 |
| NSN: source EC only | 21 | 21 |
| SSN: source full body | 20 | 19 |
| NNS: source transcript only | 22 | 22 |
| SNS: source HF and transcript | 23 | 23 |
| NSS: source EC and transcript | 22 | 22 |
| SSS: source full body and transcript | 23 | 23 |

All eight conditions were specified before generation; this is not a best-cell-
per-case aggregate. [summary.json](summary.json) contains paired counts versus
NNN; [contrasts.json](contrasts.json) contains every fixed-context factor contrast
and each baseline error. `describe.py` was also frozen before generation.

- **HF only, NNN→SNN:** one rescue and one harm for starting; one rescue and two
  harms for coverage. The aggregate score conceals transferred errors.
- **EC only, NNN→NSN:** two rescues and zero harms for each head, 21/23. Three raw
  replies change: two become accepted, while a third becomes the plausible
  negative explanation still rejected by the fixed alias rubric.
- **HF with source transcript, NNS→SNS:** the sole remaining error is rescued
  for both heads with zero harms, reaching 23/23. Familiar2/94023/turn2 changes
  `Because I am curious.` to the authored `Because I am sleepy.`. New EC values
  remain intact; replacing all four body values is unnecessary for this cell.
- **EC with source transcript:** NNS→NSS and SNS→SSS change no raw reply for
  either head. EC replacement effects under the new transcript do not persist
  under this source transcript. This is an input interaction, not global EC
  irrelevance.

Two cases distinguish the groups. Familiar1/94020/turn1 becomes the correct
sleepy explanation under EC replacement but remains hungry under HF alone.
Familiar2/94023/turn2 becomes the correct sleepy explanation under either group
alone with new transcript, but requires HF replacement when the source transcript
is used. Familiar1/94005/turn3 remains sleepy-versus-hungry wrong under all four
new-transcript cells; all four source-transcript cells restore the hungry target.

Familiar2/94011/turn4 becomes `Because I am not sleepy.` under EC replacement.
The unchanged grader rejects that plausible alias for `I am not sleepy.`. It
remains scored incorrect; this is not evidence of a contradictory bodily claim.
No consumed case is rescored and no old acceptance gate is relaxed.

## Verification

All 184 historical controls reproduce exact raw output, token IDs, first-input
captures, observations and seeds. All 368 clean-load repeats match. Six pre/post
parameter digests are unchanged. The independent audit reconstructs source
selection, HF/EC assignments, full observations, actual HF/EC/non-body numerical
hashes, query hashes, token/raw agreement and every expected draw. All eight
corrupted records are rejected. All 736 outputs terminate with EOS; no cap hits,
retries or malformed records. Bound source/checkpoint/reserved hashes match.

Generation: **218.7222 seconds**, within the frozen 540-second cap. This is an
execution receipt, not a CPU latency comparison against the preceding study.
Focused perception/gating/dialogue-audit/body-coordinate tests: **17 passed in
3.58 seconds**. No new full-suite run is claimed; runtime and unit-test source
remain unchanged. PR 14's preceding d1b7b98 head passed Python and Godot CI;
checks for the updated head must be reported separately.

Evidence: [execution.json](execution.json), [validation.json](validation.json),
[generation.log](generation.log), [audit.log](audit.log),
[focused-pytest.log](focused-pytest.log), frozen run.py/verify.py/describe.py.
Raw local attempts: `runs/why-drive-factorial-20261020/attempts.jsonl`; their
SHA-256 is in validation.json. All earlier evidence and manifests are unchanged.

## Interpretation and next decision

**Supported within these matched inputs:** neither body group alone accounts
for every previous body effect. EC replacement can rescue replies under the new
transcript; HF replacement can introduce harms. Source HF plus source transcript
is sufficient for all 23 accepted replies while EC and non-body inputs retain
new-case values. Thus EC replacement is not necessary for that conditional rescue.

The result does not isolate hunger from fatigue, energy from curiosity, one
network pathway, or a unique causal mechanism. Both EC variables are meaningful
physiological inputs, not declared nuisance fields. Fixed authored targets and
matched HF threshold flags do not establish invariance of every legitimate
physical intention. The cohort is consumed and small, and hybrid states were
not physically experienced. No whole-conversation or unfamiliar-language gate
was rerun. No model-scale, pretraining advantage or new broad claim is established;
a random/MLP comparison is outside this within-checkpoint question. Existing
claim-ledger statuses and model acceptance gates remain unchanged.

There is enough input-level evidence to design a balanced body/query/history
curriculum rather than automatically repeat another same-cohort scalar search.
The next useful artifact is a prospective data specification and audit:

1. Construct examples from legitimate observations and explicit dialogue histories;
   labels must follow the information available to the creature. A contradiction
   between prior dialogue and current body must have a declared target policy.
2. Cover HF values within each authored meaning stratum while varying EC,
   remaining observations and transcript length/content jointly. Include existing
   successes, transferred errors and negative explanations. Do not build a
   source-row lookup or a runtime state-to-string rule.
3. Keep every original baseline/retention gate, retain primary scores unchanged,
   and freeze candidate evaluation on genuinely new whole exchanges before a fit.
   Consumed 94000 cases can diagnose or develop, not confirm generalization.
4. Separately calibrate any negative-explanation alias extension with complete
   positive/negative controls before using it in a new prospective score. A
   calibration result must not be retroactively added to old results.

This is a curriculum proposal, not a frozen training run or authorization to
spend or promote a model. Larger backbones or more steps remain unjustified by
this input diagnosis alone. Default MVP-0.11 and opt-in dialogue-20261011 remain
unchanged; research heads unpromoted. 94000 consumed, 86000/87000 unscored,
22000 hash-only. No GPU, paid inference, dependency, service, export or public
publication change.

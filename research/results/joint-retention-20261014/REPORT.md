# Matched independent physiology features — 2026-10-14

Completed; no endpoint passes acceptance. Prospective source/plan commit321d2f0; physiological head
feasibility frozen2b89ef3. No accepted candidate or runtime change.

The standalone independent/calibrated head passed its predefined feasibility
check (576/576 numerical test states;441 novel hunger/fatigue pairs;zero nuisance
flips). Its two affine thresholds are learned from offline observable-body task
labels on59 native vectors+16 synthetic calibration vectors. Dependency assignment
is specified by architecture. This controller trial tests whether those features
help the existing decoder use body values across unseen language/history cases;
feasibility is not dialogue success or emergent grounding.

Four-way joint code occupies formerly padded body slots7:11. Original priority
category3+rawbody4 remain intact. Existing outgoing columns7:11 are zeroed before
training, preserving initial function; no new trainable parameters. Four fitted
FP32 coefficients are frozen registered buffers (16 tensor bytes). Custom loading
is mandatory; ordinary strict loading rejects the extra body-module buffers.
Normal runtime, brain source, default checkpoint, service and rollback are unchanged.

All comparisons use the readout4k initializer3739c64b. The fixed native6k endpoint
is the archived matched continuation; treatment trains the same141632 speech
scalars/eight tensors for2048 fresh-AdamW updates. Same7915 rehearsal+8560 contrast
rows, cached hidden/sensory/word/label tensors, schedules, rates, clipping/decay and
canonical-word MSE1+speech-residual MSE1. No additional dialogue data or controller
steps. The native control's optimization is reused, not rerun. Treatment changes
the observable-body representation and its frozen supervised head only.

Fresh fixture:74000..74047,22 prospectively frozen clear questions with normalized
string disjointness from prior plans. Fresh>=216/240 turns and>=39/48 complete
episodes, greeting>=95%, other kinds>=80%. Original120/120+24/24; warmHi48/48;
cold>=216/240 and everykind>=80%. Reserved22000..22063 remains hash-only even if
all exploratory gates pass; separate frozen confirmation is still required.

Preflight:1024 cached token logits exact;15 original replies exact;all initializer
state values roundtrip exact;54 protected payload tensors unchanged;ordinary
loader rejects. Augmented live/cache losses and eight gradients match on both
training datasets; native residual and frozen teacher exact. Full CPU suite:
432passed,4existingxfails,55.94s. Training/evaluation sequential, no overlapping
model/test job during their CPU measurements.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed readout4k initializer | 201 | 16 | 207 | 47 | 120 | 24 |
| Archived native continuation | 204 | 19 | 208 | 47 | 120 | 24 |
| Joint body features | 205 | 20 | 209 | 47 | 120 | 24 |

Treatment versus native: one fresh rescue, zero scored harms; hungry21/26→22/26.
One subsequent why reply changes wording but both are accepted. All other fresh
kind scores identical: sleepy8/8, happened4/16, need6/9, why26/32. Cold has one
clarification rescue9/16→10/16, zero scored harms. Pairing uses whole episodes
whose preceding generated histories can differ; this is not matched-prefix
causal replay. The low outcome/need rates and episode count independently rule
out acceptance. All endpoints also fail warmHi47/48 and cold aggregate/per-kind
gates. No feature benefit is established beyond this one fixed seed/run/fixture.

Independent verifier reloads the final checkpoint, reproduces15 fresh replies,
checks actual optimizer2048steps/allCPU, all123 frozen parameters,54 protected
payload tensors, both fixed body-head buffers and exact rows/caches/schedules.
Nonempty tail-history unregularized live/cache losses and all8 gradients match.
All28 raw language losses and24 motor outputs remain exact during training.
All2048 optimizer losses are preserved; training elapsed133.6275s. Initial and
final ordinary loaders reject the custom format. Reserved hash is unchanged;
no reserved content was scored.

The new slot weights have norm0.462156; their body-condition contribution over
128 cached training tokens has norm1.614160. Thus the channels are used; this
measurement does not establish causal quality improvement. Complete teacher-
forced response+EOS training fit is7911/7915 rehearsal and8415/8560 contrast;
added why rows349/462→423/462. Training fit is not free-generation acceptance.
The native archive's fit was7911 and8410, including424/462 added why rows.

Two-thread CPU fixed-input batched forward medians: initial0.7412s, native0.7208s,
joint0.7357s. Fresh generation means0.2403/0.2345/0.2255s per reply respectively;
reply lengths differ, and these host measurements are not laptop/RSS certification.
No other experiment/test arm overlapped these measurements. Isolated physiological
head timing is reported separately in the feasibility report.

The inherited constraint-check scope string says “Same inference architecture”:
module parameter shapes are unchanged, but the experimental feature function
and required loader do change, as described above. The original receipt is
preserved rather than rewritten.

This direction is closed at its predefined final endpoint. Cleaner independent
physiology representation alone does not resolve dialogue generalization. The
remaining language/readout integration and coverage explanations are still live;
these results do not establish a backbone capacity ceiling. The next cheap
discriminator is the existing offline question-type readout method on these
newly consumed clear phrasings, before considering another controller change or
larger-ancestor budget. Such a probe must remain offline, with a frozen protocol;
it would measure readout availability, not authorize runtime answer routing.
No additional steps, checkpoint selection, promotion, paid calls or service changes.

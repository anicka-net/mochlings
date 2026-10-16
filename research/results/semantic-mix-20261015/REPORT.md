# Training-only canonical word-feature interpolation

Completed frozen afe4c69. Keep genuine words, multimodal prefixes, observations,
memories, targets, all7915 rehearsal+8560 contrast rows/schedules and four original
cache fields exact. Add a training-only word view: normalize the midpoint of each
nonempty current/previous numerical word vector and the canonical training phrase
for its existing annotated type. Empty roles stay zero. These are artificial
numerical views, not new utterances or world traces. No inference lookup, type
classifier, added runtime parameter or encoder is introduced.

The raw/active paired-input audit covers32950 rows with no contradictory targets:
raw13062 unique+19888 same-target repeats; active26124 unique+6826 repeats.
Mixed features change37145 rehearsal and38030 contrast reply-token vectors.
Objective is half genuine CE+half mixed CE, keeping overall CE coefficient1.
Canonical MSE1 and residual-teacher MSE1 apply to the genuine view only; an
unvalidated off-manifold teacher is not distilled. Same2048 fresh AdamW updates,
16+16 source batches, head rates and fixed readout4k initializer. Archived native6k
is the unchanged original-objective control. Extra views add compute; this is not
an amount/compute-matched augmentation comparison.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |205|24|203|48|
| Native continuation |208|24|208|48|
| Mixed-view continuation |204|22|203|48|

All retain120/120 original turns and24/24 original episodes. All fail acceptance.
Mixed supervision loses four fresh turns/two episodes and five cold turns versus
native. This fixed interpolation experiment provides no heldout benefit; it does
not establish that all semantic augmentation is ineffective.

The independent saved-checkpoint audit verifies ordinary loading, unchanged
141632/eight-tensor runtime,123 frozen parameters,28 raw language losses,24 motor
cases,54 protected payload tensors,2048 CPU optimizer steps/eight states and15
serialized replies. Every augmented cache vector is recomputed exactly and all
original fields remain exact. An independent reconstruction of both CE views,
genuine-only residual MSE and canonical penalty matches live/cache losses and
all eight gradients on nonempty tail histories in both datasets. Source checks
first/tail/per-kind batches before and after updates; the unit regression proves
only the genuine view enters the retention capture. Genuine-view training fit
is7907/7915 and8389/8560. Inherited cache receipt loss values describe the original
view; new paired-objective checks are recorded in objective-preflight/training.

Full CPU suite440 passed+4 existing xfails in94.08s. Training283.866s and some
later generation overlap independent verification; timings are not comparative
performance evidence. Runtime/default/MCP/rollback unchanged, reserved closed/
hash-only. No paid API, GPU, new ancestor, dependency or publication.

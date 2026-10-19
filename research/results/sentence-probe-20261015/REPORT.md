# Frozen sentence-feature probe

Completed prospective a645757. The encoder integration gate fails, so no sentence
encoder is added to the controller or runtime. This is a diagnostic of recoverable
existing intent annotations, not fresh dialogue behavior or general understanding.

Both frozen representations receive306 distinct existing training query strings
and198 normalized-disjoint strings from nine consumed development phrase banks
(18 per type). Those banks are consumed pools; not every string is claimed drawn
in every corresponding episode. Labels are mechanical existing annotations, not
human-reviewed judgments. Same class-balanced ridge probe, alpha0.01, explicit
bias and one seeded shuffled-label control per representation. No tuning or
reserved/new confirmation phrase inputs.

| Representation | Correct /198 | Macro accuracy | Shuffled-label control |
| --- | ---: | ---: | ---: |
| Existing normalized mean word embeddings |191|96.46%|11/198|
| Frozen MiniLM sentence embeddings |197|99.49%|6/198|

The existing features already recover18/18 hungry and18/18 Why intents, despite
those being dominant controller error classes. MiniLM improves3.03 percentage
points, below the frozen8-point gain gate. Other gates pass: macro>=90%, >=15-point
shuffled-control gap, longest-query-pair CPU median<=50ms and tensors<=128MiB.
This supports testing downstream use of existing information before adding this
encoder; it does not prove all relevant semantics are represented or uniquely
locate a causal failure.

Pinned public model sentence-transformers/all-MiniLM-L6-v2 revision
1110a243fdf4706b3f48f1d95db1a4f5529b4d41:22,713,216 parameters,90,852,864 tensor bytes.
Downloaded anonymously with HF CLI into an ignored local experiment asset folder;
all query encoding stays offline/local using existing Transformers, no extra
framework or inference provider. Attention-mask mean pooling then L2 normalization
follows the [official model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

Isolated two-thread CPU encoding of the two longest consumed queries, without
embedding memoization, has16.279ms median after7 warmups/20 repeats. Tensor size
is86.64MiB; this excludes process/tokenizer/allocator overhead and is not a game
latency benchmark. All encoder and ancestral brain states remain exact.
Independent verification recomputes all792 predictions, per-type counts, four
ridge normal equations (residual<1e-9), all gates and three encoder vectors from
the pinned local weights. Unit regression passes. No controller training, runtime
classifier, promotion, hosted inference, paid call, private export or reserved use.

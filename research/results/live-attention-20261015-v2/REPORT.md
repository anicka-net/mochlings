# Matched live speech-attention pilot

Completed prospective b1ea37b after an unstarted1024-update preparation failed
full-row coverage. Both arms start from unchanged readout4k and train1280 fresh
AdamW updates on the same7915 rehearsal+8560 contrast rows, shared balanced
covering schedules and40960 response presentations per arm (20×earlier pilot).
Final checkpoint only; fresh81000..81047,22 disjoint phrases. No interim selection.

The readout control trains141632 existing scalars/eight tensors. Attention adds
32768 existing rank8 QKV parameters in the upper two speech layers,174400/twelve
tensors total. Ancestor and non-speech behavior remain frozen. Student hidden
states are always live; teacher retention compares full effective hidden
h_student+delta_student against cached h_old+frozen readout4k delta. Both use
canonical MSE1 and full-hidden MSE1, identical head rates, attention rate1e-4.
Four length-sorted microbatches of eight accumulate reply-token-weighted losses;
canonical penalty, clipping1 and AdamW occur once per32-response update.

| Endpoint | Fresh /240 | Complete /48 | Cold /240 | Warm /48 |
| --- | ---: | ---: | ---: | ---: |
| Initial4k |224|36|221|48|
| Matched live readout |223|35|223|48|
| Live attention |223|35|223|48|

All retain120/120 original turns and24/24 original episodes. Both trained arms
have identical replies on all240 fresh turns. They fail the39-episode gate,
fresh hungry18/25 and Why24/32; cold hungry18/25 and Why23/32 also fail. The
initializer has one more fresh turn and complete episode than either continuation.
This substantially larger adapter pilot provides no heldout quality benefit;
it does not establish a general capacity ceiling or justify blind extra steps.

The attention module is active: the saved ordinary loader preserves its enabled
flag, trained adapters change live hidden states (max0.05978 on four training
responses), and all twelve optimizer states record1280 CPU updates. Independent
verification checks119 exact frozen parameter tensors for attention/123 for
readout,28 raw language losses,24 motor cases,49 common protected payload tensors
for attention/54 for readout, and15 serialized fresh replies per endpoint. The
four adapter weights and enabled flag are explicit permitted speech changes.
Final full-batch vs accumulated losses and every trainable gradient match,
including the learned nonzero adapters; maximum gradient difference7.08e-8.
Original data/cache values remain exact and both schedules cover every row.
All1280 losses/optimizer/candidate receipts were saved before post-training gates.

Isolated CPU feasibility is recorded in ../live-attention-preflight-20261015.
Training uses four CPU threads; all evaluation uses two. Concurrent work pushed
attention close to its unchanged3600-second wall cap, so the verified own CPU
readout process was paused600.085 seconds and resumed automatically. No GPU or
service was interrupted. Actual wall times include contention/pause: readout
3288.319s, attention3260.253s. These are not comparative performance measurements.
Generation benchmarks also overlap and their raw “no other arms” scope boilerplate
is inapplicable here. The initializer evaluation uses an explicit two-thread
wrapper because the frozen training CLI otherwise selects four globally.

Full CPU suite439 passed+4 existing xfails in56.95s. All training/evaluation jobs
and the resume helper closed successfully. Runtime/default/MCP/rollback remain
unchanged; reserved22000..22063 stays closed/hash-only. No paid API, GPU job,
new ancestor, dependency, publication or private export. No candidate is promoted.

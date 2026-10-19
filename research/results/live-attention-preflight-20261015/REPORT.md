# Live-attention feasibility and preserved failed preparations

No optimizer updates or heldout scoring in these checks. Parent is unmodified
readout4k. Existing rank8 QKV corrections act only in the upper two speech layers;
ancestor and motor weights remain frozen. Full effective hidden retention compares
live student h+delta with cached frozen teacher h+delta, not raw residuals after
changing h. Initial live/cached hidden maximum difference2.384186e-6 matches the
previously diagnosed CPU batching drift (declared gate1e-5).

| Configuration | Readout step seconds | Attention step seconds | 2-second gate |
| --- | ---: | ---: | --- |
| Full32, two threads |2.0865|2.9867|Fail|
| Full32, four threads |1.6706|2.4532|Fail|
| Bucketed8 accumulation, four threads |1.0475|1.4838|Pass|

Both failed timing protocols remain failed; their receipts and logs are preserved.
Zero enabled adapters preserve live hidden states exactly, both adapter output
matrices receive gradients, and all model states restore exactly. Isolated
speech-hidden forward overhead was5.74% at two threads and1.12% at four threads;
this is fixed training-prefix/answer forward, not complete generated reply latency.

The first scheduled32 text lengths range12–127 tokens. Sorting by length and
accumulating four microbatches of eight reduces text-only padded tokens4064→2496.
Each microbatch loss is weighted by its valid reply+EOS token count; canonical
penalty and global clipping occur once per optimizer update. No samples or labels
are dropped. Full32 vs accumulated losses and all12 gradients match at both zero
and seeded nonzero adapter weights: loss atol/rtol1e-6, gradients atol1e-6/rtol1e-4.
Largest measured gradient difference is about1.32e-7. All model states restore
exactly; there is no hidden-state shortcut for the student.

Prospective protocols: de655b3/588c624,4058988,a605b0e. The later matched training
pilot was frozen642bafc at1024 updates. Preparation correctly stopped because
balanced scheduling could not cover every row in the largest rehearsal category;
no optimizer ran. Original root, source, protocol and log remain preserved here
and under runs/live-attention-20261015. Amended b1ea37b uses1280 updates in a new
-v2 root. All7915 rehearsal and8560 contrast rows are covered; fresh81000 fixture
is byte-identical to the unscored failed preparation, SHA
aa60474e4c4c79dcb25f4ab8aaef16b1102b3165daa46a6c342fd353bfd61221.

Both arms now get40960 response presentations,20 times the earlier256×8 pilot,
with matched data/schedules/objective/head rates. This estimates about32 minutes
of attention training in isolation. Runtime remains CPU; no GPU, paid API, new
ancestor, dependency, service or default change. Full suite439 passed+4 existing
xfails in56.95s; a focused regression checks that changed hidden states incur
retention loss even when the residual stays zero. No quality or promotion claim
follows from a successful feasibility check.

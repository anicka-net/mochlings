# Continuous word/world binding — 2026-10-14

Completed; no acceptance or dialogue benefit over native control. Prospective8b52aa4; loader-order repair57561ab before any optimizer
or update. No accepted candidate, runtime or ancestor change.

64 speech-only scalar gates add gate*LN(world)*LN(words) to the existing additive
world+words conditioning, before the same64-unitTanh residual readout. world is
sensory_condition(features)+body_condition(original bodyfeatures); words is the
continuous learned current/previous embedding conditioner. No question types,
string matching, answer lookup or simulator affordance labels enter inference.
This is an MVP-0 speech-controller interaction test, not genome-conditioned
modulation or a future-MVP implementation. No joint-body head from the last trial.

Same fixed readout4k parent3739c64b, native archived continuation,7915+8560 rows,
caches/schedules, rates,2048freshAdamWsteps,canonicalMSE1+residualMSE1. Adds64
trainables atlr3e-4,141696 total/nine tensors. Initial zero gates preserve1024
cached token logits and15 original replies exactly;all initializer state values
roundtrip exactly. Declared+64bridgecount;all54 existing protectedpayload checks
remain. Ordinary loader rejects; custom loader explicitly registers the gate.
Fresh75000..75047/22 normalized-disjoint clear phrasings, all original fresh/
episode/per-kind/original/warm/cold/frozen/CPU gates unchanged. Reserved hash-only.

Initial training invocation80696 failed before brain construction/optimizer:
the training wrapper globally configured the native parent before the gate was
installed. Failed source/plan/log and empty output directory are preserved at
runs/binding-retention-20261014/loader-failure* and
binding/embedding-preupdate-loader-failure. Repair temporarily restores native
configuration during native construction. No numerical initialization, data,
schedule, threshold or budget changed. All initializer values rechecked exact;
nine live/cache gradients match. Focused2pass; full CPU434pass4existingxfail53.41s.
The first pre-repair suite433pass4xfail is also preserved. The extra test covers
the loader/configuration boundary that the first preflight missed.

All three fixed75000 endpoints score209/240fresh and25/48complete episodes.
Native/binding cold218/240 versus initial217; all warm48/48 and original120/120+
24/24. Binding and native per-kind scores match throughout; independent paired
recount records any accepted wording differences. All endpoints fail fresh
aggregate/episodes, and hunger/need cold-kind gates despite passing cold aggregate.
Initial→native trades one fresh outcome reply for one state reply; no net gain.

Independent endpoint audit confirms all123 frozen parameters,28raw losses,
24motor outputs,54payload tensors,15serialized replies and actual2048CPU steps
across9optimizer states. Nonempty tail-history live/cache losses and9gradients
match. Same rows/caches/schedules exact. Training fit7911/7915 rehearsal and
8411/8560 contrasts; native archive8410 contrasts. New binding is measured below;
nonzero use is not quality improvement. All2048losses saved;132.915s optimization.

The separately frozen offline conditioning oracle runs after all three endpoint
CPU measurements. It overlaps only the independent non-performance checkpoint
audit, not these training/benchmark calls. No extra steps, intermediate selection,
reserved scoring or runtime promotion. Cleaner continuous conditioning, rather
than multiplication alone, is tested next with an explicitly offline oracle.

Final binding use over128cached training tokens: {"tokens": 128, "gate_norm": 0.14071685075759888, "binding_condition_norm": 1.524373173713684, "scope": "First128 cached training tokens only; demonstrates use, not causal quality benefit."}.

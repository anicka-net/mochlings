# Constrained continuous conditioning projection — 2026-10-14

Preflight completed; fresh validation in progress separately. Prospective24caf63,
row-decoder repair0827bb1 before fitting. Ordinary current-word projection only;
no new parameters, runtime types, query classifier or text dictionary.

The offline oracle gives a useful but privileged current-conditioning direction
(201→217/240 conditional replies). Fit148 unique unprotected training queries
toward frozen readout4k conditioning of each type's first canonical train phrase.
Protect all158 distinct rehearsal/canonical queries in their rank158 span; fixed
ridgealpha.01 fits only its orthogonal complement in FP64, then folds into the
native FP32 current512→64 word matrix. Previous word half and all other model
state stay exact. No consumed development question or state enters regression.

TargetMSE6.817148→1.651040 (75.78% reduction), familiar condition maxerror5.86e-7.
Rehearsal exact complete response+EOS fit7905/7915 unchanged. Contrast fit falls
8267→7903/8560; targetMSE is not behavioral quality. Both predeclared semantic/
rehearsal gates pass; this does not hide the contrast regression. All28 raw
language losses,24 motor cases and54 protectedpayload tensors exact. Ordinary
serialized checkpoint roundtrips all state exactly. SHA9a8a99e8634655a5b8e88d4b3ca2536e6763781d586763dbc33388df3dbc6463.

Initial invocation98309 rejected undecoded JSON observations during the initial
motor check, before any regression or weight update. Raw source/plan/log and
empty root preserved under runs/conditioning-projection-20261014-row-loader-failure.
Repair uses existing typed history.load_rows; no solver/alpha/data/target/gate
change. Fixed81098 completed. Solver's protected/novel direction test passes;
full CPU435passed,4existingxfails61.40s. This suite overlapped feasibility work;
its elapsed is not an isolated performance measurement.

Fresh76000 whole-episode comparison eff892a is separate and must decide behavior.
The matched downstream CE recovery ab7b1c7 was frozen after observing the contrast
training regression and before reading the projected fresh score; new77000
queries/worlds prevent tuning against the same fixture. It tests whether the
old readout needs adaptation to the changed geometry, with unchanged data,
parameters,rates,2048steps and retention gates. Neither candidate is promoted.

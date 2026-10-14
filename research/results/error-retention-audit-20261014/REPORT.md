# Residual-retention gradients on remaining training errors

Completed frozen8a89800, no updates or development inputs. The predeclared gate
for a correct-only-retention trial failed: although residual gradients oppose CE
on remaining errors, their median magnitude is only3.31% of CE (<required10%).
No correct-only-retention training follows this result.

Fixed native6k checkpoint and actual readout4k teacher; same gold-prefix frozen
contrast cache. Sample32 remaining exact-complete-response+EOS training errors;
match32 distinct correct rows by kind and target. Wrong cohort mean gradient
cosine−.44855,median normratio.03309,teacherwrong32/32. Matched correct cohort
mean−.18063,median ratio3.9786,teacherwrong4/32. These per-row gradients do not
match the batch-wide aggregation and do not establish a total-objective cause;
canonical penalty is excluded from this component-specific test.

All model parameters/buffers remain exact; equal-current-teacher residual loss
has exactlyzero gradient on all64cases. Every sampled/matched index, target,
loss and gradient statistic is in results.json. Input hashes/seed/sample-size
and gate were frozen before execution. No hidden affordance labels, runtime
routing, new model parameters, GPU or provider call. The audit overlaps only the
last native validation's generation after all three fixed-input benchmarks;
those generated times are not isolated performance measurements.

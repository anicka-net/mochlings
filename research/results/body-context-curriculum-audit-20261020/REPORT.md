# Body/context curriculum specification and consumed-source audit

20 October 2026. **Completed static inventory, design preflight and metadata
repair; no physical training dataset, model call, cache or fit.** Concrete design:
[CURRICULUM.md](CURRICULUM.md). This report does not establish behavioral improvement.

## Source and method

Full source enumeration/audit frozen at **758f33d** before execution, following
initial protocol commit 46185b5. Five representative records were inspected during
design. Sources are the five consumed training-row files in the familiar-exchange
plan, not reserved or new evaluation fixtures. Label provenance is authored
supervision; the proposed conventions/reference cases are assistant-authored,
not independently human-reviewed.

The frozen v1 inventory reconstructs complete previous questions/replies from
actual token IDs and compares them with the existing canonical body-answer
convention. Independent verification reconstructs decoded dialogue separately,
recounts all rows/groups, checks duplicate keys and rejects five tampered records.
Seven policy controls and two input tamper controls pass before enumeration.
Raw/encoder input keys include exact query strings and full stored memories;
the encoder key excludes current privileged entity labels/IDs. These are
conservative recorded-input keys, not a hidden-activation or memory-projection
collision proof. Reserved content is verified by hash only.

## Observations

| Inventory | Count |
| --- | ---: |
| Source rows | 18,011 |
| Distinct recorded/encoder input keys | 14,168 |
| Duplicate occurrences with same target | 3,843 |
| Conflicting-target groups under either key | 0 |
| Why rows | 2,235 |
| Complete antecedent aligned with current authored body answer | 1,723 |
| Missing-context Why examples | 512 |
| Inconsistent or unrecognized body-reply Why examples | 0 |
| Proposed v1 target changes / metadata quarantines | 0 / 0 |
| Why history-length metadata mismatches | 655 |

The generator in `terrarium_self_history.targets` omits warm Why supervision
when the previous model reply is incorrect under its existing target convention.
The saved sources indeed contain no inconsistent/unrecognized-antecedent Why rows.
This identifies a coverage gap, **not the cause of every current error**: preceding
studies found Why failures even after correct prior replies.

Among 1,234 exact current/previous query, target, HF-stratum and alignment groups:
878 (71.15%) have one EC pair, 913 (73.99%) one HF pair, and 978 (79.25%) one
history depth. These groups are often small and correlated. Narrow support is a
curriculum-design observation, not causal evidence that filling every group will
improve a model. Counts and source distributions: [inventory.json](inventory.json).

## Root-cause metadata repair

All 655 mismatches are warm Why rows in `contrast-rows.json`. Their actual
contexts are intact: for example row 14 has 22 retained history tokens while its
annotation says 0. `at_prefix` calls `flatten` on a single current turn, then
replaces the token buffer with a rebuilt prefix without updating history_tokens.

The helper now counts retained history after the context cap. Two new regression
cases fail before the fix (40/128-token caps), then pass after it. Tests also
assert exact token contents and cold history0. The repair changes annotation
only; it does not replace saved histories, alter targets or add a runtime reply
rule. Metadata-based future dataset selection receives the correct value.
Historical rows and their selection receipts are preserved unchanged.

Executed checks: **22 passed in 3.53 s** across self-history/language/Why-history/
action-history/contrast helpers, then **3 passed in 4.56 s** across word coverage,
question counterbalance and Why coverage. Before-fix receipt: **2 failed,
3 deselected in 3.45 s**. Logs are retained alongside this report. No new local
full-suite result is claimed.

The source audit completed before this repair. Its frozen manifest and the two
preceding factorial manifests remain valid against tracked revision 758f33d plus
preserved local inputs. The sole current source difference is the intentional
`terrarium_self_history.py` annotation repair, recorded in
[historical-validation.json](historical-validation.json). Do not rewrite old
hashes or relabel old rows to make them match the new helper.

## Concrete proposal and design checks

The post-inventory policy prototype follows the **actual supported claim**, not
always the old canonical priority. Both hunger and sleepiness can be supported
when both drives are high. An explanation follows the observed claim; absent,
unrecognized, incomplete or unsupported context receives the proposed clarification
target. This is a finite offline authoring convention, not general semantics,
a natural-intention truth test, a runtime controller or an alias-score change.

`policy_v2.py`: **16 reference cases pass**, including truthful non-priority
claims and incomplete context; all **2,235 existing Why labels are retained**.
The pre-inventory v1 definition and output are untouched. See
[policy-v2-validation.json](policy-v2-validation.json).

The independent product design crosses two consumed training worlds, 16 HF pairs,
four EC pairs, four body-question kinds, two history lengths, three antecedent
classes, two previous-question wordings and two Why wordings. It yields **12,288
warm plus 256 cold =12,544 unique symbolic recipes**. Context classes contain 4,096
supported, 4,096 unsupported, 4,096 unrecognized and 256 missing examples. All
12,288 immediate antecedents are retained; maximum actual context 87/128 tokens.

Every recipe has a feasible repetition control matched on target and HF stratum,
selected by fixed source order without outcomes. The control uses 2,235 distinct
source/index records with replacement, not 2,235 independent inputs. Candidate
and control target/stratum marginals match exactly. Independent recount verifies
all factor cells, actual control records, token histories and three tamper
rejections. See [design-validation.json](design-validation.json) and
[independent-design-validation.json](independent-design-validation.json).

These recipes include body parameters and authored text, **not physical sensory
frames or newly observed model mistakes**. No 12,544-row training-ready dataset
is claimed. The concrete next operation is real fixture construction and a 112-row
cache-parity/CPU pilot (96 warm plus 16 cold), before proposing a capped matched
fit. The full specification retains parent-correct rows, source/primary gates,
and disjoint fresh complete-exchange development/confirmation. A new secondary
context-repair metric may not replace original failures. Fresh seeds/wording,
physical captures, caches, fit settings and confirmation data are not yet frozen.

## Evidence and boundaries

Static audit: `audit.py`, `verify.py`, [PROTOCOL.md](PROTOCOL.md),
`research/tasks/body-context-curriculum-audit-20261020.json`, inventory/validation/
independent-validation JSON and executed logs. Proposed design:
`research/tasks/body-context-curriculum-proposal-20261020.json`, policy_v2.py,
check_design.py, verify_design.py and receipts. Local raw findings/recipes:
`runs/body-context-curriculum-audit-20261020/`, SHA-bound in tracked receipts.

No existing behavioral result, claim-ledger status, primary alias or model
acceptance gate is changed. Source empirical diagnosis and this prospective
proposal remain separate. No fitting, GPU use, paid inference, service/dependency
change, export, public publication or checkpoint promotion. Default MVP-0.11 and
opt-in dialogue-20261011 unchanged; 94000 consumed, 86000/87000 unscored, 22000 hash-only.

# Canonical-type conditioning alignment — 2026-10-14

Training-only paraphrase alignment produces mixed changes and does not meet the dialogue gates.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 141 | 3 | 134 | 48 | 120 | 24 |
| Archived soft retention | 196 | 15 | 198 | 48 | 120 | 24 |
| Alignment | 201 | 20 | 188 | 48 | 120 | 24 |

Prospective3688c84. Fresh69000–69047/22 phrasings now consumed. Same original parent,7,915 rehearsal+8,098 counterbalanced contrast rows, exact frozen caches and2,048-step sampling schedules, word-only65,536 scalars, lr3e-4, AdamW/clipping/decay, canonical-conditioning MSE coefficient1.0. Add one training-only alignment objective at fixed coefficient0.1:234 noncanonical training questions target the frozen parent's within-type mean over72 canonical questions, independently for current and previous words. Inputs468x1024, targets64x468; no development rows or simulator truth enter targets. Type labels are training annotations; no runtime classifier/dictionary is introduced. No model capacity or inference change.

Initial alignment MSE4.35576, final1.14374; final canonical-conditioning MSE0.0161568. Neither loss certifies correct decoding. Parent canonical averages may discard useful wording distinctions, and this test does not establish that averaged representations are the ideal target. Full response+EOS teacher-forced fit7,885/7,915 rehearsal and7,639/8,098 contrasts (94.33%), lower than the soft control's95.81%. Training158.844s; it overlapped prior reference evaluation and timings are not isolated throughput comparisons.

Fresh gains five turns/five complete episodes over the matched soft control; cold loses ten turns. Fresh see improves93.75%→100%, state85.71%→95.24%; need100%→88.89%, sleepy75%→62.5%, why62.5%→56.25%. Cold gains some why answers but loses on several other types. Neither arm reaches216/240 fresh/cold or39/48 complete episodes. Warm48/48 and original120/120+24/24 pass throughout. [Summary](summary.json) retains all counts and per-kind rates; no aggregate improvement or encoder-capacity ceiling is established.

All138 nonword states,28 raw language losses,24 matched motor cases and54 payload tensors remain exact. Fifteen serialized replies reproduce exactly; nonempty live/cache loss and one trainable gradient match. Full CPU419 passed, four existing expected failures,69.31s. Analytic target-gradient, exact-solution and target-permutation checks pass.

The next prospective3dd9b57 tests existing speech-readout adaptation, with matched word-only control, from the same saved soft endpoint. Both get identical fresh AdamW stages and canonical/residual retention losses; the treatment unfreezes existing speech modules. It adds no backbone capacity or runtime operation. This tests the frozen-readout hypothesis suggested by partial text-path rescues and available word information, rather than increasing model size without evidence.

Parent/default/MCP/rollback unchanged. Reserved22000–22063 remains closed/hash-identical; no promotion even if exploratory gates pass. No GPU, paid API, delegation, private-data export or public publication.

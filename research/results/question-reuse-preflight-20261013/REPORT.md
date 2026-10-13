# Exact previous-question reuse CPU preflight — 2026-10-13

Reusing the previous question's frozen vector passes the ordinary **100 ms** question-encoding budget. Maximum-length new questions take approximately **56 ms**; the first ancestor forward takes **61 ms**. Outputs are bit-identical to recomputing both questions. Recovery after losing the previous vector costs approximately **112 ms** at maximum length, so an unconditional 100 ms guarantee is not established.

Anna authorized this preflight and requested consideration of more budget if issues persist. Codex froze plan, source and tests in `02a4ded` before measurements. No runtime integration, optimizer call or semantic evaluation occurred.

## Fixed inputs and method

The frozen parent is `runs/speech-adapter-20261012/readout/candidate.pt`, SHA `e3b0390a9fc6c22638f7a2bf970ec21262ed3c6190d9dc206a06000e2d38cbd4`. Ancestor `qyxu1994/instanton-childes-heavy`, revision `46b523640cdf264b18f0683d71ca9fd8dd40a064`, width512. The existing contextual encoder independently caps each question at128 tokens, uses causal question-local positions, averages final hidden states and layer-normalizes each vector. Both vectors concatenate to the same1024-wide input as the baseline.

The one-entry experiment retains the current question vector for the next turn. Reuse requires exact capped token IDs and matching model/tokenizer identity, revision, truncation limit, device and dtype. It rejects training/gradient-enabled execution and discards entries at episode boundaries. Model weights must remain frozen; before/after exact tensor checks enforce this experiment-wide assumption. In-place model-weight mutation is not detected by the cache key itself and would require explicit invalidation in any future integration.

A missed key recomputes the previous question; it never substitutes stale features or drops the antecedent. The encoder always computes the new current question, even if its words repeat. The previous-vector preparation for a hit is outside the timed call, representing work paid on the preceding turn. Cold episode starts have no previous question and thus need only one forward.

All25 frozen prior-training/control pairs from the earlier preflight are retained, including empty inputs, a current-only greeting and the128+128-token pair. Four modes each receive five measured calls per pair: **500 timed calls**, plus exactness checks and one first-forward cold-kernel measurement. No timing sample was removed or retried. Comparisons use sequential method blocks per pair, with exactness oracles outside timing; ordering/kernel warmth is a limitation for small timing differences. The factor-of-two long-input reduction is consistent with one versus two ancestor forwards and is independently checked by forward-call counts in the unit test.

Canonical `.venv/bin/python`, offline PyTorch2.14.1+cu130, CPU tensors only, two threads, AMD Ryzen7PRO4750G. No owned overlapping compute job ran during measurement. Cold-kernel timing excludes checkpoint loading and follows parameter cloning; it measures first ancestor execution in this process, not application launch from disk.

## Observed cost

| Mode | Short-pair median* | Capped-input median | Capped-input maximum |
| --- | ---: | ---: | ---: |
| Recompute both questions | 36.69 ms | 110.93 ms | 111.12 ms |
| Reuse previous vector | 18.46 ms | 56.30 ms | 56.43 ms |
| Episode start, previous empty | 18.51 ms | 56.02 ms | 56.34 ms |
| Recovery miss, recompute both | 36.92 ms | 111.40 ms | 111.63 ms |

*Short-pair median pools all five repeats for the22 native training question pairs, excluding the three explicit control rows. Raw samples and per-pair accounting are in [results.json](results.json).

First encoder call with a128-token current question and empty previous question: **61.13 ms**. Maximum across every ordinary reuse/start measurement: **56.43 ms**. The prospective gate checks every ordinary sample maximum and the cold-kernel call, rather than a pooled percentile that could hide the long-input tail. Both remain under100 ms. Recovery is reported separately, without silently changing the earlier100 ms ceiling.

## Tradeoffs and budget decision

Keep the ordinary100 ms allowance: this host's measured workload passes with reuse, so increasing it offers no demonstrated benefit. The previous vector costs **2 KiB of tensor storage per creature** at width512/float32, plus small token/key metadata. It adds no learned parameters. This is incremental cache storage, not total process memory. One vector suffices; an unbounded corpus cache is unnecessary.

A lost entry with a nonempty previous question must perform two forwards. If future integration needs that recovery path, a **150 ms exceptional recovery allowance** is a reasonable candidate protocol on this host: the measured maximum is111.63 ms, leaving roughly38 ms headroom. That would be an explicit latency tradeoff, not a claim that the unchanged100 ms all-path gate passes. Miss frequency is unmeasured, so “rare” is a desired operational property, not an observation. Cold episode starts with empty history do not need this exception.

The architecture targets1–3 cognitive decisions per second, implying a whole-decision envelope of roughly333–1000 ms. A56 ms ordinary encoding uses roughly6–17% of that envelope;112 ms recovery uses11–34%; a150 ms allowance uses15–45%. These are arithmetic comparisons, not measured full-loop throughput. Perception, motor inference and autoregressive speech still need their own time. We must measure the complete loop on representative CPU hardware before treating these shares as acceptable deployment performance. This is not a standard four-core laptop measurement.

A larger model or more training steps remains a separate hypothesis. Neither this cost measurement nor previous near-perfect training fit establishes that increasing those budgets will improve held-out dialogue. CPU latency, semantic benefit and retention must each pass their own gates. No paid compute or GPU budget was spent or authorized by this preflight.

## Integrity and next decision

Every cached/recovery output is bit-identical to its uncached oracle across all500 timed calls, including empty and maximum-length cases. Model tensors and checkpoint SHA remain exact. The focused unit test verifies one-forward hits, two-forward misses, cap invalidation, episode reset, zero empty previous features and rejection outside eval/inference mode. No development or reserved dialogue was scored.

Ordinary cost is now sufficient to justify preparing the matched behavioral comparison. Use the same information/output shape/readout parameter count and response-presentation budget for embedding-mean versus frozen-contextual features, with fresh development worlds and wording plus stronger original retention coverage. Freeze both arms and their gates before optimization. Keep the accepted/default care checkpoint unchanged. If contextual encoding fails behavior, distinguish representation quality, readout optimization and retention coverage before enlarging the model or training budget. A future runtime cache requires explicit reset/model-change handling and a full-loop latency check.

All measurement artifacts remain in this private repository; no external delegation or source/data export occurred. Final offline CPU regression suite: **407 passed, four existing expected failures,45.27 seconds**, no skipped tests or warnings. [validation.json](validation.json) records the test-log hash; [tests.log](tests.log) retains output. All owned jobs finished. Source and artifact hashes accompany the receipt.

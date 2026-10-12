# Frozen contextual question encoding CPU preflight — 2026-10-12

The frozen ancestor can produce deterministic contextual question features with the existing output shape and no extra parameters. Short question pairs cost about 37 ms. The capped 128-token current plus 128-token previous question costs 113–116 ms, exceeding the prospective 100 ms pair budget. **Hold the training comparison until this tail cost is addressed.** No runtime change or training occurred.

Plan/source were committed in `63104e5` before real-model measurements. The parent checkpoint remains `runs/speech-adapter-20261012/readout/candidate.pt`, SHA `e3b0390a9fc6c22638f7a2bf970ec21262ed3c6190d9dc206a06000e2d38cbd4`. Its frozen ancestor is `qyxu1994/instanton-childes-heavy`, revision `46b523640cdf264b18f0683d71ca9fd8dd40a064`, hidden width 512.

## Matched encoding and cost

Both methods consume only the genuine current and previous question tokens, independently capped at 128. They return two separately layer-normalized vectors, concatenated to shape `[1, 1024]`. Baseline averages input token embeddings. Experimental encoding independently forwards each question through the frozen causal ancestor at question-local positions, averages its final hidden states, then applies the same normalization. Empty questions produce zeros. No dialogue history, observation, fixture kind, target answer or privileged simulator field enters either encoder.

The frozen workload contains 22 prior training question pairs, an empty pair, a current-only greeting and a long pair capped to 128+128 tokens. There are five timed repeats per pair after warmup: 125 calls per method. Paired method order alternates. The experiment runs sequentially without an owned overlapping compute job on an AMD Ryzen 7 PRO 4750G, two CPU threads, repository virtual environment, PyTorch 2.14.1+cu130 using CPU tensors throughout.

| Method | Aggregate median | Aggregate p95 | Long-pair median | Long-pair maximum |
| --- | ---: | ---: | ---: | ---: |
| Input embedding mean | 0.207 ms | 0.330 ms | 1.252 ms | 1.268 ms |
| Frozen contextual mean | 37.041 ms | 38.767 ms | 113.525 ms | 115.833 ms |

The prospective gate used pooled p95 ≤100 ms and formally passes. This aggregation excludes the five long-pair calls because they comprise 4% of samples. Reporting that pass alone would conceal the known tail. The post-hoc [tail-audit.json](tail-audit.json) accounts for all calls separately by pair; every long-pair repeat exceeds 100 ms. The conservative decision is to hold training. This is an explicit interpretation of the observed tail, without replacing the frozen protocol or rerunning for a better score.

Peak process RSS is approximately 1,007 MiB, including Python/PyTorch, checkpoint loading and a full parameter clone used to verify immutability. This is not incremental encoder memory or distributed runtime memory. Timing excludes checkpoint loading. These measurements are additional question-encoding cost, not full cognitive-decision latency or a standard four-core laptop benchmark. No claim about semantic quality follows from speed or shape.

## Controls and limitations

Repeated features are bit-exact and finite; empty features are zero. All checkpoint/module tensors remain exact after measurement, and checkpoint SHA is unchanged. Reversing the same token sequence leaves the embedding mean unchanged within floating-point tolerance; contextual means differ, maximum component delta 2.676 before normalization. This demonstrates order sensitivity on a constructed input, not better intent discrimination or dialogue performance.

The focused unit test checks separate capping, empty previous questions, deterministic equality, current-vector independence from the previous question, and exclusion of extra target fields. It uses a small explicitly random offline test model. The real-model receipt contains all timing samples and control results in [results.json](results.json); source/input hashes are in [artifact-sha256.json](artifact-sha256.json).

The corpus was prior training wording only; consumed development and reserved evaluation were not scored. Current speech readouts were trained on embedding means, so silently swapping contextual features into those checkpoints would introduce a representation shift. A future behavioral comparison requires explicitly trained matched arms, fresh development wording/worlds and stronger original retention anchors.

Next decisive cost test: retain the previous question's frozen vector between turns and measure the single new question, including cold-start and capped-length cases. Reuse is valid only for identical token IDs, truncation, position convention, model identity, device/dtype and disabled stochasticity; reset it at episode/model changes. Measure before adding a runtime cache. If cost passes, freeze the matched training comparison; contextual semantic benefit remains untested.

No runtime/default/MCP mutation, optimizer call, GPU job, paid model call, external delegation, reserved evaluation or candidate promotion occurred. All experiment jobs are complete. The canonical offline CPU suite passes406 tests with four existing expected failures and no skipped tests; see [validation.json](validation.json) and [tests.log](tests.log).

The first attempt used system Python (PyTorch 2.7.1+cu126), where tests passed401/skipped5/xfail4 with third-party SWIG deprecation warnings. That interpreter mistake was identified and all first-attempt results/logs preserved under `system-python/`. The identical frozen preflight was then repeated using `.venv/bin/python`, without changing inputs, budget or method. Its complete measurements are the canonical table above. Both interpreters show the same capped-length cost limitation; they are repeated environment measurements, not independent behavioral evidence.

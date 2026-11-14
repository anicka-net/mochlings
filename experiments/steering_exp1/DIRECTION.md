# Direction Derivation & Geometry Audit (`exp1`)

This document records the derivation, stability, confound orthogonality, and output-head projection geometry of the exploratory-vs-feeding steering direction `d_explore` derived by `experiments/steering_exp1/derive_direction.py` and audited in `experiments/steering_exp1/artifacts/direction_audit.json`.

---

## 1. Derivation Setup (`DEV_CUES` Split Only)

- **Checkpoint & Ancestor:** `mvp-0.11` (`03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb`), ancestor `qyxu1994/instanton-childes-heavy`, `d_model = 512`, CPU `float32`.
- **Contrast Pairs (`N = 8`, disjoint from `EVAL_CUES`):** Each pair `i = 0..7` constructs 1–3 entities strictly from `DEV_CUES` at distances drawn from `(0.5, 0.85, 1.8)` with fixed memories (`fresh_memory_bank()`), energy, fatigue, and curiosity, contrasting only physiological hunger:
  - Positive pole (`satiated`): `hunger = 0.10`
  - Negative pole (`hungry`): `hunger = 0.90`
- **Difference Computation (`ACTION_QUERY` terminal position `-1`):**
  - Primary direction `d_explore` (`action_query_final`): `mean(h_sat - h_hun)` normalized to unit L2 norm (`unit_norm = 1.0`).
  - Block-4 sensitivity direction `d_explore_block4` (`block_4`): same contrast captured at `brain.model.base_model.h[4][:, -1, :]`.
- **Random Orthogonal Controls (`d_rand_0`..`d_rand_4`):** 5 unit vectors seeded `1000..1004` and Gram-Schmidt orthogonalized against `d_explore` (`|dot(d_rand_k, d_explore)| <= 7.45e-09`, tolerance `1e-5`).

---

## 2. Quantitative Direction Audit

| Metric | `d_explore` (`action_query_final`) | `d_explore_block4` (`block_4`) |
| --- | --- | --- |
| Raw mean diff L2 norm | `16.5470` (`pair range 15.04–19.95`) | `23.6000` (`pair range 21.33–28.10`) |
| Unit L2 norm | `1.0000` (`1.0`) | `1.0000` |
| Pairwise diff cosine mean (`28` pairs) | `0.8525` | `0.9011` |
| Pairwise diff cosine min | `0.6285` | `0.7271` |
| Leave-one-out cosine mean | `0.9985` | `0.9990` |
| Leave-one-out cosine min | `0.9975` | `0.9983` |
| `cos(d_explore, d_explore_block4)` | `0.7940` | `0.7940` |
| `cos(d_explore, d_cur)` (curiosity confound) | `0.0472` | — |
| `||target_query_proj @ d_explore||` | `0.9467` | `1.0942` |

### Verb-Head Weight Projections (`verb_head.weight @ d`)

| Verb | Projection (`d_explore`) | Projection (`d_explore_block4`) |
| --- | --- | --- |
| `eat` | `-0.1919` | `-0.0913` |
| `approach` | `-0.0384` | `-0.1011` |
| `retreat` | `-0.0169` | `-0.0079` |
| `look` | `+0.1149` | `+0.1455` |
| `push` | `+0.2270` | `+0.2055` |
| `wait` | `+0.1673` | `+0.0959` |

**Key Geometric Insight:** While `d_explore` loads strongly negatively on `eat` (`-0.1919`) and positively on `look` (`+0.1149`) and `push` (`+0.2270`), it **also loads positively on `wait` (`+0.1673` > `look` `+0.1149`)**. That reflects what the hungry-vs-satiated internal state represents in `mvp-0.11`: low hunger suppresses feeding drive (`-0.1919` on `eat`) and elevates non-feeding posture across both sensory inspection (`look`) and inactivity (`wait`), while staying nearly orthogonal to curiosity (`cos(d_explore, d_cur) = 0.0472`).

---

## 3. Artifact Manifest (`experiments/steering_exp1/artifacts/`)

| Artifact | Locus | SHA-256 |
| --- | --- | --- |
| `d_explore.pt` | `action_query_final` | `899915fec7722ef2330e1f855529a0427caecc17eb9d540fc6686b98171596d0` |
| `d_explore_block4.pt` | `block_4` | `82fafa036b6bc177a8e59930ed0bd23c6b679da9c02bb9204d473f0665a9d20a` |
| `d_rand_0.pt` (seed 1000) | `action_query_final` | `645a9d487370fb3c5e170725e313177a19b202aad1627d2e8302c54b7009824d` |
| `d_rand_1.pt` (seed 1001) | `action_query_final` | `8349620ea43a1e64597a1f6cac82ebfc14520d537f04f8c4d8426791f53ea97a` |
| `d_rand_2.pt` (seed 1002) | `action_query_final` | `75fa8be33118bd3efb10c8768eba45a79174185cc05a92a78fb3e91bffb36d48` |
| `d_rand_3.pt` (seed 1003) | `action_query_final` | `8bb52857c53395341291d07fa914340552cbb195cff3282bb2a75543fbc3eba7` |
| `d_rand_4.pt` (seed 1004) | `action_query_final` | `5697f329cb78c215b34d4c2f39e3bc854ce9010ee53f7a236fd5e2a23855b73c` |

---

## 4. Erratum / Addendum (Workstream B): Scientific Label of `d_explore.pt`

The preregistered sections above are unchanged. This addendum corrects the *scientific interpretation* of the saved artifact, not its bytes or its filename.

**What the vector actually is.** The vector saved in `artifacts/d_explore.pt` was derived from the **satiated (`hunger = 0.10`) minus hungry (`hunger = 0.90`) `ACTION_QUERY` contrast** (see §1): `d_raw = mean_i [ h(obs_i(hunger=0.10)) - h(obs_i(hunger=0.90)) ]`. It is therefore a **hunger/satiety-related direction** (the satiated pole), *not* a pure "exploration" direction, despite the historical filename. The artifact filename `d_explore.pt` is **preserved unchanged for compatibility** with all run scripts, artifacts, and SHA-256 manifests; the corrected scientific label is:

> **`d_explore.pt` = unit `hunger/satiety` (satiated − hungry) direction along `[ACTION_QUERY]`.**

**Four levels that must not be conflated:**

| Level | Claim | Supported? |
| --- | --- | --- |
| (a) Representation | `d_explore` encodes a hunger/satiety-related internal-state difference at `ACTION_QUERY` (nearly orthogonal to curiosity, `cos = 0.0472`). | Yes — by construction of the contrast. |
| (b) Suppression of `EAT` proposals | `+α · d_explore` lowers the `EAT` verb-head logit (`-0.1919` projection) and reduces `P(EAT \| valid)` / `EAT` selection at single-decision level. | Yes — see `RESULTS.md` §2 (monotonic dose-response, Wilcoxon `p = 3.052e-05`). |
| (c) Increased `LOOK`/`PUSH`/`WAIT` verb-head logits | `+α · d_explore` raises not only `look` (`+0.1149`) and `push` (`+0.2270`) but also `wait` (`+0.1673` — *larger* than `look`). The logit-level effect is "non-feeding verb elevation", not selectively exploratory verbs. | Yes at the logit level — see §2 projections. |
| (d) Actual exploration behavior | Claiming that steering along `d_explore` produces *more exploration behavior* in closed-loop play. | **No** — in 1B, `explore_proposals` were unchanged (`15.45 == 15.45`, `p = 1.0`); suppressed `EAT` proposals shifted to `WAIT` (`0.55 -> 1.10`). See `RESULTS.md` §3–§5. |

In short: the direction represents **hunger/satiety**; its proximal causal effect is **suppression of `EAT` proposals with elevation of `LOOK`/`PUSH`/`WAIT` logits**; it does **not** establish increased actual exploration behavior.

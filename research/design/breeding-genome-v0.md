# Project Mochi: Breeding & Genome Architecture Design Spike (v0)

**Document Status:** DESIGN ONLY — ARCHITECTURAL SPIKE FOR SOL 6.1 REVIEW  
**Constraint:** Zero reproduction or breeding code is to be merged in MVP-0.10. Implementation is strictly gated on external review.  
**Author:** Project Mochi Architecture Group  
**Target Milestone:** MVP-1 / MVP-4 (Sexual Reproduction & Heredity)

---

## 1. Prime Objectives & Core Invariants

The purpose of reproduction in Project Mochi is to instantiate genuine artificial organisms whose phenotypes and behavioural tendencies reflect genetic heredity, while preserving the inviolable principle that cognition and learning arise from grounded embodied experience in an environment.

### Core Architectural Invariants:
1. **The Ancestor Remains Common and Frozen:**
   All Mochlings inherit the same ancestral causal language model (`qyxu1994/instanton-childes-heavy`, ~27M parameters). Individual genetic variation does *not* mutate the underlying language model weights directly.
2. **Strict Darwinian Non-Inheritance:**
   Lifetime memories (episodic engrams), dialogue context, working interaction state, current body states (energy, hunger, fatigue), and acquired object-specific empirical associations are **never** inherited genetically. A newborn Mochling starts with an empty memory bank, cleared working context, and newborn baseline homeostatic state.
3. **Low-Dimensional Expressive Genome:**
   A genome is *not* a dump of neural weights ($10^6$ parameters) or an arbitrary personality lookup dictionary. It is a compact, bounded vector of 32 structured genes mapped deterministically to physical, physiological, and neural modulation hyperparameters via an explicit `GenomeExpressor`.
4. **Viability and Neural Magnitude Safety:**
   Recombination and mutation are constrained by spectral and norm bounds inspired by the model-merging and adapter-tuning literature to prevent non-viable catastrophic disruption.

---

## 2. Structured Genome Schema (`MochlingGenome`)

The proposed genome comprises 32 genes partitioned into three distinct functional loci:

```
+-----------------------------------------------------------------------------------+
|                            MOCHLING GENOME (32 GENES)                             |
+--------------------------+------------------------------+-------------------------+
| Locus 1: Morphology (12) | Locus 2: Physiology (10)     | Locus 3: Neural (10)    |
| - Body scale             | - Baseline metabolic rate    | - Epsilon exploration   |
| - Head & Eye proportions | - Fatigue accumulation rate  | - Temperature scale     |
| - Ear & Tail shape       | - Satiety decay rate         | - Social weight (point) |
| - Color palettes         | - Nest recovery multiplier   | - Social weight (talk)  |
| - RD Pattern (F, k, Du)  | - Curiosity decay rate       | - Retreat caution bias  |
|                          | - Novelty absorption rate    | - Salience threshold    |
+--------------------------+------------------------------+-------------------------+
```

### 2.1 Locus 1: Morphology & Coat Phenotype (12 Genes)

Governs physical embodiment and procedural coat rendering via reaction-diffusion (Turing morphogen dynamics):

| Index | Gene Identifier | Type | Range / Domain | Phenotypic Effect |
|---|---|---|---|---|
| `g_00` | `morph_body_scale` | Float | `[0.85, 1.25]` | Overall physical size, collider radius, motor inertia |
| `g_01` | `morph_head_scale` | Float | `[1.00, 1.40]` | Relative head scale and facial prominence |
| `g_02` | `morph_eye_scale` | Float | `[0.90, 1.35]` | Eye radius and gaze tracking prominence |
| `g_03` | `morph_ear_shape` | Categorical | `{tuft, rounded, pointed, folded}` | Procedural ear geometry |
| `g_04` | `morph_ear_size` | Float | `[0.70, 1.20]` | Ear length and springiness |
| `g_05` | `morph_tail_shape` | Categorical | `{puff, plume, nub, sleek}` | Procedural tail geometry |
| `g_06` | `coat_base_hue` | Float | `[0.0, 1.0]` | Primary HSV coat hue |
| `g_07` | `coat_base_sat` | Float | `[0.15, 0.65]` | Primary coat color saturation |
| `g_08` | `coat_accent_hue` | Float | `[0.0, 1.0]` | Secondary HSV pattern hue |
| `g_09` | `rd_feed_rate_F` | Float | `[0.025, 0.055]` | Gray-Scott reaction-diffusion feed rate |
| `g_10` | `rd_kill_rate_k` | Float | `[0.055, 0.065]` | Gray-Scott kill rate (spots vs stripes vs mottling) |
| `g_11` | `rd_diff_ratio` | Float | `[1.8, 2.4]` | Diffusion rate ratio $D_u / D_v$ |

### 2.2 Locus 2: Physiological Priors & Metabolic Dynamics (10 Genes)

Governs autonomous homeostatic evolution in `PhysiologyEngine`:

| Index | Gene Identifier | Type | Range | Physiological Effect |
|---|---|---|---|---|
| `g_12` | `phys_basal_metabolism` | Float | `[0.0005, 0.0020]` | Passive energy burn per cognitive tick |
| `g_13` | `phys_locomotion_cost` | Float | `[0.002, 0.008]` | Energy cost per meter travelled |
| `g_14` | `phys_push_cost` | Float | `[0.005, 0.020]` | Energy cost per physical PUSH exertion |
| `g_15` | `phys_fatigue_rate` | Float | `[0.001, 0.004]` | Fatigue accumulation rate during active locomotion |
| `g_16` | `phys_base_rest_recovery`| Float | `[0.03, 0.08]` | Fatigue recovery rate during regular WAIT |
| `g_17` | `phys_nest_affinity` | Float | `[2.0, 4.5]` | Multiplier boost to rest recovery while inside nest |
| `g_18` | `phys_appetite_decay` | Float | `[0.001, 0.003]` | Rate at which hunger baseline rises over time |
| `g_19` | `phys_hunger_distress` | Float | `[0.55, 0.85]` | Hunger threshold triggering urgent food-seeking |
| `g_20` | `phys_curiosity_decay` | Float | `[0.010, 0.035]` | Tick-wise decay of exploration drive |
| `g_21` | `phys_novelty_gain` | Float | `[0.10, 0.35]` | Curiosity recharge awarded per newly encountered object |

### 2.3 Locus 3: Neural Modulation & Sensorimotor Sensitivities (10 Genes)

Modulates the organism's bridge inference heads without modifying frozen backbone weights:

| Index | Gene Identifier | Type | Range | Neural / Decision Effect |
|---|---|---|---|---|
| `g_22` | `neuro_explor_base_eps` | Float | `[0.03, 0.15]` | Baseline $\epsilon$-greedy exploratory action sampling rate |
| `g_23` | `neuro_action_temp` | Float | `[0.60, 1.20]` | Softmax temperature for verb probability sampling |
| `g_24` | `neuro_target_temp` | Float | `[0.50, 1.10]` | Softmax temperature for entity pointer selection |
| `g_25` | `neuro_pointing_sens` | Float | `[0.50, 1.50]` | Gain on caretaker pointing prefix embedding norm |
| `g_26` | `neuro_speech_sens` | Float | `[0.50, 1.50]` | Gain on dialogue text prefix embedding norm |
| `g_27` | `neuro_touch_calming` | Float | `[0.50, 1.50]` | Effectiveness of caretaker touch at reducing fatigue |
| `g_28` | `neuro_caution_bias` | Float | `[0.0, 0.40]` | Additional logit bias towards RETREAT upon adverse outcome |
| `g_29` | `neuro_push_drive` | Float | `[0.0, 0.35]` | Inherent logit bias towards PUSH when encountering movable toys |
| `g_30` | `neuro_salience_thresh` | Float | `[0.25, 0.65]` | Surprise/reward delta threshold for writing episodic engrams |
| `g_31` | `neuro_memory_retrieval`| Float | `[0.50, 0.75]` | Cosine similarity threshold for episodic memory retrieval |

---

## 3. Inheritance Mechanics: Recombination & Mutation

Reproduction takes two parental genomes $G_A$ and $G_B$ and produces an offspring genome $G_{child}$ under a deterministic integer seed.

```
Parent A [g_0 ... g_31] ----\
                             Recombination (BLX-alpha / Uniform) + Bounded Mutation ---> Child [g_0 ... g_31]
Parent B [g_0 ... g_31] ----/
```

### 3.1 Continuous Gene Crossover (BLX-$\alpha$)
For each continuous gene $g_i \in \mathbb{R}$:
Let $c_{min} = \min(g_{i}^A, g_{i}^B)$ and $c_{max} = \max(g_{i}^A, g_{i}^B)$.  
The interval is widened by $\alpha = 0.15$:
$$I = [c_{min} - \alpha (c_{max} - c_{min}),\; c_{max} + \alpha (c_{max} - c_{min})]$$
The child gene is sampled uniformly from $I$, then strictly clamped to the legal gene interval $[L_i, U_i]$:
$$g_i^{child} = \text{clip}\left(\mathcal{U}(I),\; L_i,\; U_i\right)$$

### 3.2 Categorical Gene Crossover
For categorical alleles (ear shape, tail shape):
$$g_i^{child} = \begin{cases} 
g_i^A & \text{with } p = 0.5 \\
g_i^B & \text{with } p = 0.5 
\end{cases}$$

### 3.3 Bounded Mutation
Mutation operates with independent probability per gene $p_{mut} = 0.08$.
- For continuous genes: $g_i \leftarrow g_i + \mathcal{N}(0, \sigma_i^2)$, where $\sigma_i = 0.05 \times (U_i - L_i)$.
- For categorical genes: uniformly pick a random alternative category from the legal set.
- All values are re-clamped to valid bounds. Non-viable lethal mutations are impossible by construction.

---

## 4. Neural Magnitude Safety & Viability Bounds

A critical risk identified in neural breeding is catastrophic behavioral collapse when modulating neural heads. To prevent non-viable offspring, we adopt principles from the model-merging and parameter-efficient fine-tuning (PEFT) literature:

### 4.1 Weight Modulation Factorization
Neural genes $g_{22} \dots g_{31}$ do not directly synthesize raw weight matrices. Instead, they modulate:
1. Scalar gain multipliers $\gamma \in [0.5, 1.5]$ applied to prefix projector outputs:
   $$\mathbf{e}_{caretaker}^{mod} = \gamma_{pointing} \cdot \mathbf{e}_{caretaker}$$
   $$\mathbf{e}_{text}^{mod} = \gamma_{speech} \cdot \mathbf{e}_{text}$$
2. Static logit offsets $\mathbf{b}_{verb}^{mod} = \mathbf{b}_{verb} + \Delta\mathbf{b}(g)$
3. Softmax temperatures and exploration thresholds in `OrganismActionSelector`.

### 4.2 Viability Invariant & Drift Metrics
For any offspring candidate $G_{child}$, the runtime computes:
$$\Delta G = G_{child} - \frac{G_A + G_B}{2}$$
$$\|\Delta G\|_2 \le \theta_{max}$$
Offspring exceeding maximum genetic drift distance $\theta_{max}$ are clamped back along the parent midpoint vector. This guarantees that offspring cannot destabilize the sensorimotor bridge.

---

## 5. Behavioural Heritability Assay Design

To scientifically demonstrate whether genetic inheritance matters (rather than just acting as random noise), we design a formal heritability assay:

```
               Genotypic Distance D_G(A, B)
                         │
                         ▼
        Neural Modulation Distance D_M(A, B)
                         │
                         ▼
       Phenotypic / Behavioural Distance D_B(A, B)
```

### 5.1 Assay Battery (Identical Environment, Controlled Seeds)
Run $N = 50$ distinct lineages across 3 standard held-out evaluation scenarios:
1. **Curiosity & Novelty Assay:** Time to first approach unfamiliar object; total novel items investigated in first 100 ticks.
2. **Social Responsiveness Assay:** Target probability delta under congruent pointing and speech cues.
3. **Homeostatic Rest Efficiency:** Ratio of nest-resting ticks to open-floor resting ticks when fatigue $> 0.7$.
4. **Push Affinity Assay:** Propensity to push movable obstacles vs wait or retreat.

### 5.2 Heritability Coefficient $h^2$
Compute parent-offspring regression across identical test environments:
$$h^2 = \frac{2 \cdot \text{Cov}(P_{child}, P_{midparent})}{\text{Var}(P_{midparent})}$$
A gene is considered validly expressed if $h^2 \ge 0.40$ with $p < 0.01$ across 50 simulated lineages.

---

## 6. Codebase Integration Points (Future Implementation Map)

| Codebase Module | Future Integration Role |
|---|---|
| `mochi/genetics/genome.py` | `MochlingGenome` dataclass, serialization, hashing |
| `mochi/genetics/crossover.py` | BLX-$\alpha$ crossover, mutation, magnitude safety check |
| `mochi/genetics/expressor.py` | `GenomeExpressor` mapping genome to morphology, physiology, and neural modulations |
| `mochi/terrarium/appearance.py`| Accept morph and reaction-diffusion parameters from expressed genome |
| `mochi/core/physiology.py` | Parameterize `PhysiologyEngine` constants from physiological genome slice |
| `mochi/brain/selection.py` | Parameterize `OrganismActionSelector` ($\epsilon$, temperature, caution) from neural slice |
| `mochi/terrarium/persistence.py`| Persist `lineage`, `parent_ids`, `genome_hash` in world state save file |

---

## 7. Sol 6.1 Architecture Review Summary

- **Status:** Complete design spike.
- **Lines of reproduction code introduced in MVP-0.10:** **Zero (0).**
- **Recommendation for Sol:** Review schema dimension stability, BLX-$\alpha$ interpolation bounds, and neural gain formulation before approving MVP-1 / MVP-4 implementation.

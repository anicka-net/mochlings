# Project Mochi — Scientific Research Index

Welcome to the scientific research portal for **Project Mochi**.

Project Mochi is an artificial-life simulation inspired by *Creatures* (1996), investigating whether tiny (~27M parameter) naturally pretrained causal language models can serve as embodied, grounded cognitive substrates for artificial organisms.

---

## 1. Research Purpose

Game development and scientific research overlap in Project Mochi, but they have distinct objectives:
- **Game Engine & Virtual Organism:** Developing grounded autonomous organisms with physiological homeostatic drives (energy, hunger, fatigue, curiosity), constrained affordance-based action spaces, and deterministic world simulation.
- **Embodied Language Model Experiment:** Investigating whether autoregressive causal language models trained on developmentally plausible human language (e.g. CHILDES / BabyLM) provide useful inductive biases for physical navigation, affordance learning, and communicative agency.
- **Episodic Memory & Consolidation:** Building content-addressable episodic memory banks (engrams) operating at multiple timescales, from instant retrieval to sleep consolidation.
- **Mechanistic Interpretability & Global Workspace:** Providing a transparent, CPU-runnable testbed for representation probing, activation intervention, and modular global-workspace routing.

---

## 2. Current Scientific State

Current repository consolidation (2026-10-21) combines the recorded research
with the reviewed learning-plane backend and Godot inspector; see the
[integration record](../docs/INTEGRATION-20261021.md). Research experiments are
paused while the next-week playable demo is discussed and prepared.

Recent caretaker-language research:

- [Body/context curriculum specification and source audit](results/body-context-curriculum-audit-20261020/REPORT.md):
  18,011 consumed rows audited; no inconsistent/unrecognized-reply Why training
  examples. Fixed stale prefix-length metadata and checked a 12,544-recipe symbolic
  design, with all 2,235 old Why labels retained and no model calls or fitting.
- [Why physiological drive groups and transcript](results/why-drive-factorial-20261020/REPORT.md):
  energy/curiosity replacement rescues two errors without harms, while hunger/fatigue
  replacement alone introduces harms. Source hunger/fatigue plus source transcript
  gives 23/23 both heads with new energy/curiosity retained; 736 audited calls, no promotion.
- [Why body / other-observation / transcript factorial](results/why-body-factorial-20261020/REPORT.md):
  body-only replacement reproduces prior whole-observation reply effects, including
  harms; source body plus source transcript gives 23/23 for both heads. Conditional
  input diagnosis on consumed cases, with 736 audited calls and no promotion.
- [Description specificity](results/description-specificity-20261019/REPORT.md):
  one fixed source question recovers all 16 consumed descriptions for both heads.
- [Familiar-question full exchanges](results/familiar-exchanges-20261019/REPORT.md):
  on 24 new physical seeds, 21/24 complete exchanges for both heads under the
  second familiar phrase set, versus original 1/24 and 4/24. Initial memory-capture
  audit failure and exact-replay repair are preserved; no promotion.
- [Description wording channels](results/description-channels-20261019/REPORT.md):
  familiar numerical question features alone recover all consumed descriptions;
  joint transcript changes can introduce harms.
- [Local Why history](results/why-local-history-20261019/REPORT.md):
  removing older dialogue helps familiar cases 14→15/16; original wording adds a
  harm. Conditional diagnosis, with no runtime history filter installed.
- [Supporting Why training rows](results/why-supporting-rows-20261019/REPORT.md):
  both heads generate all 40 matching source rows correctly; remaining new-case
  failures require transfer diagnosis rather than a missing-row or poor-fit claim.
- [Why observation/transcript factorial](results/why-input-factorial-20261019/REPORT.md):
  matched source context rescues three of four supported errors with observation
  fixed; observation replacement has mixed effects and harms. Conditional input
  effects and a negative-explanation alias limitation, without a runtime change.
- [Matched cold action/history coverage](results/action-history-coverage-20261019/REPORT.md):
  added cold training fit improves, fresh/cold acceptance still fails; no promotion.
- [Full-cohort cold wording replay](results/cold-wording-replay-20261019/REPORT.md):
  controlled conditional diagnosis on consumed snapshots; see the report for status.

The milestone findings below describe their original scope; they do not establish
current unfamiliar-dialogue acceptance. Default runtime remains MVP-0.11.


As of milestone **MVP-0.7b**, the project has established the following empirical baseline:
1. **CPU Deployment Target:** The ~27M causal Transformer runs at interactive inference rates (~25–45 ms/tick) on standard commodity CPUs without GPU acceleration ([`docs/causal_ancestral_models.md`](../docs/causal_ancestral_models.md)).
2. **Provisional Ancestor Selection:** `qyxu1994/instanton-childes-heavy` serves as the primary ancestral checkpoint, achieving 98.00% offline action accuracy with structured multimodal prefixes.
3. **Sensorimotor Routing via Pure Linear Bridge:** The frozen ancestral backbone routes continuous multimodal prefix tokens into discrete motor actions with 98.00% held-out test action accuracy without any fine-tuning or adapter weights ([`milestones/mvp-0.6a-evaluation-repair.md`](milestones/mvp-0.6a-evaluation-repair.md)).
4. **Information Parity & Working State:** Integrating explicit 21-D `WorkingInteractionState` eliminates the teacher/student information mismatch and preserves absolute sequence position stability.
5. **Grounded Autonomous Learning Loop Passed:** With action validity masking and curiosity/hunger-bounded exploration, cold-start `MochiCausalBrain` strictly passes all 6 Learned-Mochling acceptance criteria: autonomously sampling unknown objects, experiencing physical consequences, creating self-generated engrams, retrieving them to avoid hazards, consuming food to gain nutrition, and generalizing zero-shot to novel entity instances ([`milestones/mvp-0.7b-working-state-exploration.md`](milestones/mvp-0.7b-working-state-exploration.md)).

---

## 3. Research Directory Index

- **[Attempts and Lessons](../docs/PROJECT_HISTORY.md):** Chronological synthesis of all 91 experiment reports and preparation audits, early milestones, integrity repairs, and visual integration.

- **Methodology & Invariants:** [`methodology.md`](methodology.md) — Trust boundaries, baseline discipline, split rules, and claim categories.
- **Living Claim Ledger:** [`claims.md`](claims.md) — Current empirical claims, evidence status, and falsification criteria.
- **Experiment Reports:**
  - [MVP-0.4: Ancestral Model Selection](../docs/causal_ancestral_models.md)
  - [MVP-0.5: Episodic Memory Architecture](../docs/architecture.md#11-episodic-memory-subsystem-mvp-05-implementation)
  - [MVP-0.6: Frozen-Ancestor Sensorimotor Grounding](milestones/mvp-0.6-grounding.md)
  - [MVP-0.6a: Sensorimotor Grounding Evaluation Repair](milestones/mvp-0.6a-evaluation-repair.md)
  - [MVP-0.7: Online Experience Loop & Closed-Loop Dynamics](milestones/mvp-0.7-online-experience.md)
  - [MVP-0.7a: Learned-Mochling Acceptance Gate & Empirical Diagnosis](milestones/mvp-0.7a-learned-mochling.md)
  - [MVP-0.7b: Working Interaction State & Bounded Exploration](milestones/mvp-0.7b-working-state-exploration.md)
  - [MVP-0.8: Playable Terrarium Vertical Slice](milestones/mvp-0.8-playable-terrarium.md)
- **Machine-Readable Run Results:** [`results/`](results/) — Provenance manifests, model metrics, closed-loop telemetry, and canonical learned traces.

---

## 4. Current Major Research Questions

1. **Inductive Bias of Language Pretraining:** Does natural language pretraining provide any measurable inductive advantage for grounded sensorimotor control at the 27M scale over a randomly initialized or non-linguistic architecture?
2. **The Pointing vs. Action-Routing Asymmetry:** Why does the frozen causal model learn spatial entity pointing via dot-product query-key matching with high accuracy (>90%), while failing to route continuous prefix information into the terminus token for scalar verb classification?
3. **Parameter-Efficient Adaptation:** Can low-rank parameter-efficient modulation (such as IA³ or FiLM keys/values in upper layers) enable the frozen Transformer to route continuous sensory prefixes without catastrophic forgetting of language?
4. **Functional vs. Structural Memory:** How can episodic memory be made functionally necessary and behaviourally active in the causal Transformer, matching the +70% memory sensitivity demonstrated by the MLP baseline?
5. **Language-Mediated Sensorimotor Grounding (Training B):** Does conditioning on grounded dialogue tokens (which the model was pretrained to process) succeed where continuous prefix injection alone struggled?
6. **Exploration vs. Exploitation in Autonomous Organisms:** How should an information-limited creature overcome the "exploration trap" (inspecting food without consuming it) to seed its own episodic memory bank during online life?

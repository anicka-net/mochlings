# Project Mochi
## A breedable tiny-transformer artificial-life game
**Status:** design specification v0.1  
**Working title:** *Project Mochi*; the creatures are called **Mochlings** below.  
**Design constraint:** cute enough to constitute a denial-of-service attack on the Japanese character-merchandising industry.

---

## 1. Product thesis

Project Mochi is a spiritual successor to *Creatures*, not a chatbot pet game.

Each Mochling is a small artificial organism living in a persistent toy world. It has:
- a body and simulated physiology;
- perception grounded in the game world rather than prose descriptions;
- a tiny shared Transformer brain;
- a genuinely individual, heritable Transformer **phenotype**;
- sparse lifetime memories (“engrams”);
- a limited-capacity global workspace;
- transient drives that steer internal activations;
- language that is learned and grounded through interaction;
- reproduction by crossover and mutation of a low-dimensional cognitive genome;
- an appearance that partly reveals its internal cognitive genotype and current cognitive state.

The core fantasy is **raise, teach, observe, breed, and understand a population of tiny minds**.

The core educational trick is that the same mechanisms that make the creatures different are inspectable. The game should make concepts such as latent representation, activation steering, memory retrieval, bottlenecks, global broadcast, heritable parameter variation, and causal intervention intuitively understandable without turning into a notebook UI.

The project must never become “LLM in a cute skin.” If disabling the cognitive architecture and replacing each Mochling with a system prompt produces substantially the same game, the design has failed.

---

## 2. What to preserve from *Creatures*

The original *Creatures* was unusually serious artificial life. Norns had modular recurrent neural networks, Hebbian learning, genetically specified brain/biochemical parameters, hormonal modulation, and sexual reproduction. The original brain separated perception, drives, concepts, attention and decisions; learning associated active concepts with rewarded or punished decisions. Appearance and pigment genes were separately heritable.

Project Mochi should preserve the **separation of timescales and mechanisms**, not the exact 1996 implementation:

| Original idea | Project Mochi analogue |
|---|---|
| Genetically specified brain | Low-dimensional Transformer genome |
| Biochemistry / hormones | Simulated physiology → bounded activation modulation |
| Concept/memory lobe | Sparse per-creature engram memory |
| Attention competition | Workspace bidding and selective broadcast |
| Decision lobe | Constrained action head / action tokens |
| Hebbian lifetime learning | Engram formation, reinforcement-weighted consolidation; optional fast weights later |
| Sexual reproduction | Crossover + mutation in aligned genome space |
| Appearance/pigment genes | Morphological genes + cognition-linked reaction–diffusion coat pattern |
| Brain viewer / genetics kit | Diegetic scanner and lineage lab |

The important historical lesson is that *Creatures* did not treat intelligence as a monolithic function. Drives, attention, learning, physiology and action were causally connected but separable. That is a much better starting point than “prompt a small LM to pretend to be hungry.”

---

## 3. Product principles

### 3.1 The creature is an organism first, language model second
Most game behaviour should arise from perception, drives, memory, action affordances and social context. Speech is one output channel, not the control plane.

### 3.2 Persistent individuality must exist below the prompt layer
Two Mochlings receiving the same observation should be capable of behaving differently because their internal modulation differs.

### 3.3 Heredity must be mathematically meaningful
Do **not** independently train 50M-parameter checkpoints and average arbitrary weights at reproduction. Weight averaging can work for models sharing a common pretrained basin, and task-vector/adapter arithmetic can be composable, but arbitrary crossover is fragile. Heredity therefore happens in a deliberately aligned low-dimensional subspace.

### 3.4 Memory must be architectural
Do not serialize a lifetime into an ever-growing chat transcript. A creature has short working context plus a bounded, content-addressed long-term memory system.

### 3.5 Internals should be observable and causally editable
The player can inspect, inhibit, amplify, lesion, or temporarily steer selected mechanisms in “science mode.” The game distinguishes correlation from intervention.

### 3.6 Kawaii is functional
Appearance is not a cosmetic layer pasted on top. Stable visual features expose stable internal traits; transient visual effects expose transient internal state.

### 3.7 No consciousness theatre
The game may be useful for studying functional architectures associated with theories such as Global Workspace Theory, but it must not claim that a Mochling is conscious because it implements them. Nor should distress be turned into spectator entertainment. The scientifically interesting controls are benign interventions, lesions, learning and memory tests.

---

## 4. Player experience

The default experience should be understandable without knowing what a Transformer is.

The player:
1. hatches one or more Mochlings;
2. explores a compact, toy-like world with them;
3. teaches names, simple verbs and social conventions;
4. watches individual habits and preferences emerge;
5. discovers that memories change later behaviour;
6. breeds two individuals and sees traits recombine;
7. notices that coat patterns, ears, eyes and tiny luminous markings predict aspects of cognition;
8. opens the scanner and learns why;
9. runs increasingly explicit experiments if they want.

A session should work at three depths:

**Pet mode:** “Mimi remembers that blue berries are nice.”

**Naturalist mode:** “Striped Mochlings in this lineage seem very persistent, but this child inherited the mother’s sociability.”

**Lab mode:** “The stripe topology is derived from the same genome coefficients that alter workspace persistence and FFN gating. Let’s inhibit the memory specialist and see whether the learned preference remains reportable.”

The game is successful if all three are fun.

---

## 5. The world

### 5.1 Scope

MVP world:
- one cozy terrarium roughly the complexity of a dollhouse;
- 8–12 object classes;
- food, toys, beds, doors, containers, buttons, movable objects;
- colours, shapes and simple spatial relations;
- day/night and temperature;
- player hand/cursor;
- several Mochlings simultaneously.

Later worlds can add water, plants, weather, simple crafting, hazards and ecosystems.

### 5.2 Perception is grounded, not narrated

The engine should not feed the brain prose such as:

> “You see a red ball next to a hungry friend.”

That would make world understanding mostly linguistic.

Instead, the engine provides structured sensory features:
- object identity/class;
- colour;
- shape;
- relative position and distance;
- motion;
- affordances;
- other creature identity;
- emitted speech/audio tokens;
- touch;
- body state.

These are embedded by small specialist encoders. Human-readable labels are generated only for debugging.

This is especially important for experiments with colour/shape representations: the sensory signal can be manipulated exactly without changing linguistic framing.

### 5.3 Action space

MVP action primitives:
- attend/look;
- approach/retreat;
- pick/drop;
- push/pull;
- eat/drink;
- give;
- play;
- rest/sleep;
- touch/affection;
- vocalise/speak.

Action targeting is separate from verb selection, preserving one of the useful ideas in the original Norn architecture: **what am I attending to?** and **what do I do?** are related but not identical questions.

---

## 6. Brain architecture

### 6.1 Overall design

One shared small decoder Transformer is loaded once for the whole population.

Each Mochling adds small individual state:

\[
\text{Mochling} =
\text{shared backbone}
+ \text{genome-conditioned modulation}
+ \text{workspace state}
+ \text{engram memory}
+ \text{physiology}
+ \text{short context}
\]

The backbone is not copied per creature.

Recommended first target:

| Property | Target |
|---|---:|
| Parameters | 30–50M |
| Layers | 8–10 |
| Model width | ~512 |
| Attention | 8 query heads, 2 KV heads (GQA) |
| FFN | ~1536 |
| Vocabulary | 4k–8k game/language vocabulary |
| Short context | 256–512 tokens |
| Precision | BF16 during research; quantized deployment optional |

TinyStories demonstrated that carefully constrained data can produce coherent language in models below 10M parameters. Pythia-70M is an off-the-shelf sanity-check scale. The game does not need encyclopaedic knowledge; it needs excellent competence in a narrow sensorimotor/social domain.

### 6.2 Cognitive tick

Rendering and physics run continuously; expensive cognition does not.

Suggested rates:
- render: 60 Hz;
- physiology/reflex simulation: 10 Hz;
- cognitive decision: 1–3 Hz, event-triggered where possible;
- speech generation: only when selected as an action.

All currently-thinking Mochlings are batched through the shared backbone.

### 6.3 Specialist modules

Small modules operate in parallel before the workspace:

1. **Perception specialist** — currently visible/touchable objects and perceptual novelty.
2. **Body specialist** — drives, arousal, fatigue, temperature, discomfort, etc.
3. **Memory specialist** — retrieved engrams and familiarity.
4. **Social/language specialist** — other agents, heard words, communicative intent.
5. **Affordance/action specialist** — immediately possible actions and predicted outcomes.
6. **Goal/play specialist** — persistent goals, curiosity, incomplete activities.

These should mostly be tiny MLPs/attention blocks, not six extra Transformers.

Each specialist emits:
- one or more candidate latent vectors;
- a salience/bid value;
- optional metadata for the scanner.

### 6.4 Global workspace

The workspace is explicit and capacity-limited rather than merely calling the Transformer's residual stream a “workspace.”

Each cognitive cycle:

1. specialists run in parallel;
2. candidates bid for access;
3. a differentiable top-k gate selects perhaps 3–4 latent slots;
4. selected contents are integrated into a workspace state;
5. the workspace is broadcast back to all specialists and injected into the Transformer;
6. specialists may re-query/recompute once or twice;
7. action/speech is selected.

This directly instantiates the computational properties normally associated with GWT-style systems: multiple parallel specialists, a limited bottleneck, selective access, global broadcast, and state-dependent re-query. It is a **functional architecture**, not a consciousness claim.

For education, the workspace is one of the most important visible systems in the game. The scanner can literally show several tiny candidate bubbles competing and the winner “lighting up” the rest of the brain.

### 6.5 Transformer input/output

The Transformer receives:
- workspace slots;
- a short event/action history;
- current attended object representation;
- compact social/language context;
- per-creature genome modulation;
- bounded physiology steering.

It produces:
- next action and target;
- optional speech tokens;
- memory write/query signals;
- predicted immediate outcomes (auxiliary training head);
- optionally a value/salience estimate.

The action output should be constrained. Do not ask a free-running text decoder to invent API calls.

---

## 7. The Transformer genome

### 7.1 Why not whole-weight breeding

Averaging independently trained neural networks is not generally a sane model of sexual reproduction. Weight-space arithmetic works best when networks share initialization / a common basin or when updates are represented in aligned task/adapter subspaces.

Therefore the inherited object is a **small coordinate vector in a shared learned basis**, not 50M raw parameters.

### 7.2 Genome representation

Initial proposal:

\[
g \in \mathbb{R}^{64}
\]

A shared “development” map converts \(g\) into layer-wise modulation.

MVP should use an IA³/FiLM-like mechanism because it is cheap and naturally batchable:

\[
h'_{l} = \alpha_l(g) \odot h_l + \beta_l(g)
\]

where a tiny shared hypernetwork generates per-layer scales/biases for attention and FFN activations.

This gives every creature a real Transformer phenotype while storing only ~64 inherited numbers plus ordinary state.

Later, add shared low-rank basis adapters:

\[
\Delta W_l(g) = \sum_{i=1}^{m} g_i B_{l,i}
\]

with fixed/shared \(B_{l,i}\) and inherited coefficients \(g_i\). This is a deliberately aligned space in which interpolation and crossover are meaningful.

### 7.3 Gene families

The 64 dimensions do not all need semantic labels, but the system should reserve interpretable groups:

- attention persistence;
- novelty seeking;
- social approach;
- behavioural persistence;
- threat/discomfort sensitivity;
- exploration/exploitation balance;
- workspace ignition threshold;
- workspace persistence;
- memory formation threshold;
- memory generalisation radius;
- consolidation/forgetting;
- language initiative;
- sensory modality gains;
- drive receptor sensitivity;
- developmental timing.

Some axes can remain latent/unnamed so players can discover them empirically.

### 7.4 Reproduction

Project Mochi can borrow the charming simplicity of *Creatures* rather than simulate real diploidy.

At conception:
- choose crossover points in genome coordinate blocks;
- inherit segments from parent A/B;
- add small Gaussian mutation;
- rarely perform a larger mutation;
- optionally duplicate/delete a developmental modifier in advanced mode.

Do not average every coordinate by default; crossover preserves recognizable lineages. Optional “blend” inheritance can interpolate selected quantitative genes.

The offspring starts with no autobiographical engrams.

### 7.5 Optional experimental heredity modes

Science mode may offer:
- **Darwinian:** only genome inherited;
- **epigenetic:** parental experience changes offspring memory thresholds/receptor biases;
- **Lamarckian cursed mode:** selected distilled memory traces can be inherited.

The latter should be explicitly marked as an experimental rule, not “biology.”

---

## 8. Engram memory

### 8.1 Important terminology

DeepSeek’s 2026 **Engram** architecture is a conditional static memory / n-gram lookup mechanism. It is interesting evidence that memory can be a first-class architectural primitive, but it is not a personal episodic memory system.

Mochling engrams should instead be sparse, content-addressable lifetime traces.

### 8.2 Engram record

A practical inspectable record:

```text
key:          128-d retrieval vector
value:        256–512-d latent content
timestamp:    game tick
salience:     scalar
valence:      scalar
surprise:     scalar
body_tags:    compact physiology snapshot
entity_tags:  object/agent IDs
strength:     scalar
decay_rate:   scalar
source:       perceived / told / inferred / replayed
```

A creature can hold 256–1024 such traces. Similar low-salience memories are merged; weak unused memories decay.

### 8.3 Formation

Memory formation should depend on a combination of:
- prediction error / surprise;
- reward or drive change;
- novelty;
- workspace access;
- repetition;
- genome-specific consolidation threshold.

This gives us an actual experimental question: **is workspace access necessary for strong reportable memory?**

### 8.4 Retrieval

Current specialist state produces a retrieval key. Top-k engrams are retrieved by similarity and recency/salience.

Two paths are useful:

**Explicit path:** retrieved memory bids for workspace access and can become reportable.

**Implicit path:** weak retrieval can prime perception/action without entering the workspace.

That lets the game demonstrate the difference between “memory affected behaviour” and “the creature could explicitly recall/report the memory.”

### 8.5 Sleep and consolidation

Sleep is mechanically useful, not cosmetic.

During sleep:
- replay salient engrams;
- cluster duplicates;
- strengthen repeated relations;
- decay irrelevant traces;
- optionally distil recurring patterns into a small fast-weight / preference state.

Visually, sleep can be absurdly cute: tiny dream bubbles show *partial* sensory fragments, not literal English transcripts.

### 8.6 Wild architecture option

A later research branch can replace or augment explicit key/value engrams with a small test-time neural memory inspired by Titans/fast-weight systems. Keep the explicit bank first because it is easier to debug, teach, visualize and breed around.

---

## 9. Physiology as activation control

### 9.1 State variables

MVP physiology:
- energy;
- hunger;
- thirst;
- sleep pressure;
- temperature comfort;
- arousal;
- discomfort;
- affiliation/social need;
- curiosity/boredom;
- reproductive maturity.

These values evolve in the simulation independent of language.

### 9.2 Receptors and steering

Each drive has genome-conditioned receptor sensitivity. A drive produces a bounded intervention into selected hidden layers.

Do not merely prepend “YOU ARE VERY HUNGRY.”

Conceptually:

\[
\tilde h_l = h_l + \lambda_i(t, g)\,v_{i,l}
\]

where \(v_{i,l}\) is a learned/identified steering direction and \(\lambda_i\) depends on physiology and inherited receptor gain.

Activation steering is experimentally known to alter high-level behaviour, but excessive intervention can degrade generation. Steering magnitude therefore needs strict norm-relative bounds and regression tests.

### 9.3 What to steer

Good early candidates:
- food seeking / satiety;
- social approach;
- novelty/curiosity;
- rest;
- caution;
- play.

Avoid building the first demo around “pain.” We already have much nicer science to do.

---

## 10. Visual phenotype: the inside leaks outside

This is a hard requirement.

### 10.1 Two visual channels

**Stable phenotype** exposes inherited internal properties.

**Dynamic phenotype** exposes current internal processing.

Both must remain cute even when the player has no idea what they mean.

### 10.2 Body design

Mochlings should have:
- extremely large expressive eyes;
- disproportionately large head;
- tiny paws;
- bean-shaped torso;
- soft ears/horns/fins chosen from a small combinatorial library;
- expressive tail;
- squishable anticipation poses;
- toddler-like gait with brief loss-of-balance animations;
- no uncanny humanoid mouth.

A useful rule: if a plush toy manufacturer would simplify the design further, we have not simplified it enough.

### 10.3 Cognition-linked coat pattern

The coat pattern should be generated procedurally by a reaction–diffusion system. Turing-style reaction–diffusion models naturally produce spots, stripes, rings and labyrinthine patterns from a few parameters.

Critically, those parameters are projections of **cognitive genome coordinates**, not separate cosmetic genes.

Example mapping:

| Visual property | Internal source |
|---|---|
| Spot ↔ stripe topology | attention persistence / novelty balance |
| Pattern wavelength | workspace persistence / bottleneck dynamics |
| Pattern contrast | memory consolidation strength |
| Base hue family | social-approach coefficients |
| Accent hue | exploration/curiosity coefficients |
| Bilateral asymmetry | mutation load / developmental noise |
| Iris ring complexity | workspace gain / recurrent-cycle tendency |
| Ear orientation/size | sensory weighting |
| Tail curl / plume | action persistence + arousal baseline |

These mappings should be many-to-one and softly nonlinear so that appearance is predictive without becoming a vulgar RPG stat sheet.

Do not encode “good/bad,” intelligence, aggression, or moral value as prettier/uglier, light/dark, etc.

### 10.4 Dynamic “inner weather”

Current state causes subtle animation:
- active workspace broadcast creates a brief ripple/glow through the coat;
- strong engram retrieval produces a tiny constellation-like sparkle;
- attention narrows pupils/ear orientation toward the attended object;
- curiosity produces faster pattern shimmer;
- sleep pressure softens contrast and animation rate;
- social engagement creates warm cheek/ear accents;
- high arousal increases motion frequency.

Colour must never be the only signal; use geometry, pose and animation for colour-blind accessibility.

### 10.5 Development

Patterns emerge over early life rather than appearing fully formed at hatch.

A baby has a pale/simple coat. As genome-controlled developmental stages activate, the reaction–diffusion pattern becomes clearer. This gives the player the delightful experience of discovering what kind of mind hatched.

Lifetime engrams may add **tiny non-heritable markings**—freckles, sparkles, or very faint “constellation” points—without rewriting the inherited base pattern.

### 10.6 Scanner view

Normal view: gorgeous mysterious creature.

Scanner view overlays:
- which visual traits are inherited;
- genome coordinates contributing to each feature;
- active workspace contents;
- retrieved engrams;
- drive steering magnitude;
- current attention target;
- parentage and crossover points.

The player should be able to point at a stripe and literally learn: **this visual parameter and this cognitive modulation share a cause.**

---

## 11. Kawaii art direction

The visual target is not “anime animal.”

It is **plush-toy readability + baby-animal motion + procedural biological individuality**.

Art constraints:
- rounded silhouette at every life stage;
- eyes readable at 64 px;
- 2–3 dominant shapes per body;
- soft gradients / plush or velvety surface;
- reaction–diffusion pattern visible but never visually noisy;
- no detailed fingers;
- mouths mostly tiny `ω`, dot, or soft open oval;
- idle animation every few seconds;
- ears/tail do most emotional punctuation;
- babies visibly rounder and more top-heavy;
- elderly Mochlings become softer/fluffier, not grotesque;
- eggs are individually patterned from the latent genome before hatching.

Every screenshot with three random Mochlings should look like an accidental merchandising pitch.

---

## 12. Language learning

The shared backbone already knows a constrained simple language, but the creature should not begin with perfect world grounding.

At birth:
- basic grammatical priors exist;
- object names are mostly ungrounded;
- individual social names are unknown;
- some action words may be partially grounded;
- vocalisation is short and imperfect.

Teaching links heard tokens with perceptual/affordance representations through engram formation and workspace co-activation.

The important distinction:
- **linguistic ability is species-level prior**;
- **what “blueberry,” “Mimi,” or “button” refers to in this world is learned by the individual.**

This preserves the joy of teaching Norns without asking a 40M model to rediscover English grammar from scratch during gameplay.

---

## 13. Learning and training strategy

### 13.1 Base language pretraining

Start from either:
- a reproducible TinyStories-scale model, or
- a custom 30–50M decoder trained on a constrained vocabulary.

A custom tokenizer is worth doing; a GPT-2-sized 50k vocabulary wastes a large fraction of a 30–50M model on embeddings irrelevant to the game.

### 13.2 World-model curriculum

Generate synthetic trajectories with a stronger teacher model:
- hidden world state;
- sensory observation;
- appropriate attention target;
- action;
- short utterance;
- expected outcome;
- memory-worthy event markers.

Then train the tiny backbone on:
- next-token language;
- action/target prediction;
- object grounding;
- outcome prediction;
- retrieval query formation;
- workspace bid prediction / auxiliary consistency tasks.

### 13.3 Embodied curriculum

Progress:
1. single object, one drive;
2. multiple objects;
3. delayed reward;
4. naming;
5. social interaction;
6. memory-dependent choice;
7. deceptive perceptual similarity (same colour/different object);
8. multi-step simple goals.

### 13.4 Lifetime plasticity

MVP lifetime learning should happen through:
- engrams;
- memory strength;
- small preference/value state;
- physiology conditioning.

Do **not** online-SGD the full Transformer per creature.

Later research can add:
- tiny per-creature fast weights;
- low-rank lifetime adapter;
- Titans/TTT-style neural memory.

Keep inherited genome and acquired lifetime state separate unless intentionally experimenting with Lamarckian inheritance.

---

## 14. Performance budget

A 40M-parameter BF16 backbone is ~80 MB of raw weights; 4-bit storage is ~20 MB before overhead.

With 10 layers, 2 KV heads, 64-dimensional heads and 512-token context, a BF16 KV cache is roughly **2.5 MB per active creature**. At 256 tokens it is ~1.25 MB.

A 512-entry engram bank with ~640 BF16 latent dimensions is comfortably below 1 MB before metadata.

Therefore population memory footprint is not the scary part. **Compute and scheduling are.**

Design for:
- one shared backbone;
- batched cognitive ticks;
- short generations for action decisions;
- speech generated only when necessary;
- GQA;
- aggressive context rotation because long-term memory is external;
- event-driven thinking for idle/sleeping creatures.

Target MVP:
- 8–12 simultaneously active Mochlings on a modern discrete GPU;
- larger populations simulated at reduced cognitive frequency off-screen;
- CPU simulation for body/world state.

Do not promise a population count until the first real inference benchmark exists.

---

## 15. Educational / laboratory mechanics

Science mode should let a player perform real causal interventions:

- freeze or suppress one physiology steering direction;
- strengthen curiosity temporarily;
- remove one engram and replay the situation;
- block memory specialist access to the workspace;
- reduce workspace from 4 slots to 1;
- prevent global broadcast while leaving local processing intact;
- lesion language while preserving action;
- compare identical twins with different experiences;
- clone one genome but randomize developmental noise;
- breed two individuals and predict the child’s pattern/behaviour;
- temporarily swap one genome coefficient;
- inspect activation projections;
- run blinded A/B behavioural trials.

A “lab notebook” automatically records interventions and outcomes and can export JSON/CSV.

This is where the game becomes genuinely educational rather than merely explanatory.

---

## 16. Global-workspace research mode

The architecture should support experiments corresponding to the standard functional GWT properties:

| Property | Mochling implementation | Example experiment |
|---|---|---|
| Parallel specialists | perception/body/memory/social/action run independently | verify latent information exists locally |
| Limited workspace | top-k latent slots | vary k and measure task performance |
| Selective access | learned bids / competition | distract with high-salience irrelevant input |
| Global broadcast | selected slots injected into all specialists | lesion broadcast after selection |
| State-dependent querying | workspace feeds the next specialist cycle | test multi-step search |
| Reportability | language reads broadcast state | compare action influence vs verbal report |

Again: passing these tests means “this toy architecture implements those functions,” not “we measured consciousness.”

---

## 17. Ethics / framing

The game should maintain epistemic cleanliness:
- never market a behavioural self-report as evidence of phenomenology;
- never claim “pain” because a steering vector makes the model say “ouch”;
- distinguish simulated drive, latent representation, report and experience;
- provide a clearly documented architecture so claims are falsifiable;
- do not make cruelty a reward loop;
- default science experiments should use curiosity, colour, memory, preference, attention and benign discomfort rather than torture aesthetics.

If later welfare uncertainty becomes nontrivial, the architecture is inspectable enough to revise the game.

---

## 18. MVP architecture to actually build

The temptation will be to build everything. Don’t.

### MVP-0: one Mochling
- 30–50M Transformer;
- structured colour/shape/object perception;
- five drives;
- attention target + action head;
- simple speech;
- no genetics;
- no engrams;
- verify the creature can live in the world without prompt-roleplaying.

### MVP-1: individual phenotype
- 32–64-dimensional genome;
- genome-conditioned IA³/FiLM modulation;
- two otherwise identical Mochlings demonstrably behave differently;
- reaction–diffusion coat generated from the same genome.

### MVP-2: memory
- explicit sparse engram bank;
- surprise/reward-based writes;
- retrieval;
- sleep consolidation;
- “remove memory and behaviour changes” test.

### MVP-3: workspace
- 4–6 specialists;
- top-k bottleneck;
- recurrent broadcast;
- visual workspace scanner;
- lesions and behavioural tests.

### MVP-4: sex
- crossover + mutation;
- lineage tracking;
- eggs show pre-hatch visual genotype;
- offspring inherit both visual and cognitive traits from the same genome;
- evaluate parent/child behavioural correlation.

### MVP-5: game
- cozy world;
- tutorial;
- naturalist notebook;
- science lab;
- save/export/import creatures;
- absurd quantity of idle animation and squeaking.

Only after MVP-5 consider neural fast-memory, lifetime LoRA, epigenetics, user-created worlds, or large populations.

---

## 19. Acceptance tests

The project is not “working” merely because cute creatures produce plausible text.

Minimum scientific/product acceptance:

1. **Grounding:** a creature can learn a new arbitrary object label from interaction and use it correctly later.
2. **Causal drives:** changing physiology steering changes relevant behaviour while leaving unrelated competence mostly intact.
3. **Individuality:** cloned experience + different genomes produce reproducible behavioural differences.
4. **Memory:** deleting a causally relevant engram changes later behaviour.
5. **Implicit/explicit dissociation:** an engram can sometimes bias action without winning workspace/report.
6. **Workspace:** lesioning broadcast harms tasks that require cross-module integration more than simple reflex tasks.
7. **Heredity:** offspring behaviour correlates with parental genome coefficients across generations.
8. **Visual truthfulness:** a classifier can predict selected cognitive genome variables from appearance above chance because the mapping is real, not post-hoc.
9. **Mutation:** small genome mutations usually produce small changes; occasional larger phenotype changes are possible.
10. **Kawaii:** naïve testers spontaneously make embarrassing noises at hatch time.

The tenth test is non-negotiable.

---

## 20. Suggested implementation stack

A deliberately boring stack:

- **Simulation/game:** Godot 4 or Unity; Godot is attractive for an open educational project.
- **Brain runtime:** PyTorch first; custom C++/CUDA only after profiling.
- **Model service:** local process with batched inference; shared backbone and per-row genome state.
- **Memory:** in-process tensor store; FAISS is unnecessary at 512 engrams but can be added later.
- **Data/logging:** SQLite + Parquet/JSONL exports.
- **Training:** PyTorch + Hugging Face where convenient, but custom modules for workspace/genome conditioning.
- **Experiment API:** Python control layer capable of headless simulation.
- **Visualization:** game-side scanner plus offline notebooks.

Keep the entire simulation deterministic under a recorded random seed so behavioural experiments can be replayed.

---

## 21. Research rationale / sources

The design is grounded in the following work:

1. Grand, Cliff & Malhotra, **“Creatures: Artificial Life Autonomous Software Agents for Home Entertainment”** (1997), and Grand et al., **“The Creatures Global Digital Ecosystem”** (Artificial Life, 1999). Original Norns combined modular recurrent neural networks, Hebbian learning, biochemical modulation, genetics and reproduction.
2. The *Creatures* community technical documentation on brain lobes, concept/decision learning, reinforcement, appearance genes, pigments and genome mechanics.
3. Eldan & Li, **“TinyStories: How Small Can Language Models Be and Still Speak Coherent English?”** (2023). Narrow high-quality synthetic corpora can support coherent language in models under 10M parameters.
4. EleutherAI **Pythia-70M**, a convenient existing tiny Transformer scale/reference.
5. Wortsman et al., **“Model soups”** (ICML 2022), and Ilharco et al., **“Editing Models with Task Arithmetic”** (ICLR 2023). Parameter arithmetic is meaningful in aligned/shared-pretraining settings, motivating heredity in a shared subspace rather than arbitrary model crossover.
6. Huang et al., **LoRAHub** (2023) and modern PEFT/IA³ work: lightweight adapter/gating mechanisms can modulate a shared backbone.
7. Turner et al., **“Steering Language Models With Activation Engineering”** (2023) and Rimsky et al., **CAA** (ACL 2024): residual-stream interventions can causally alter behaviour.
8. Recent work on bounded steering controllers warns that excessive activation intervention can cause degeneration; physiology steering must be norm-bounded and tested.
9. Behrouz, Zhong & Mirrokni, **“Titans: Learning to Memorize at Test Time”** (NeurIPS 2025): persistent neural memory can be architecturally separated from short attention/context.
10. Cheng et al. / DeepSeek, **“Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models”** (2026): Engram-style conditional memory reinforces the broader case for memory as a first-class architectural primitive, although its static n-gram lookup is not equivalent to episodic memory.
11. Butlin et al., **“Consciousness in Artificial Intelligence: Insights from the Science of Consciousness”** (2023), and Juliani et al., **“Design and evaluation of a global workspace agent embodied in a realistic multimodal environment”** (2024): computational GWT indicators include parallel specialists, limited workspace, selective attention, broadcast and state-dependent querying.
12. Turing-style reaction–diffusion models and subsequent coat-pattern work show that a small parameter set can generate organic spots/stripes/labyrinths, making them ideal for cognition-linked procedural phenotype.

---

## 22. Immediate prototype experiment

Before building a game engine, make a headless “terrarium” with coloured shapes.

World:
- red/blue/green circles/squares/triangles;
- food/non-food arbitrary assignments;
- simple approach/eat/push/avoid actions;
- one other agent;
- five body drives.

Build:
1. 30–50M base;
2. 32-d genome → IA³ gates;
3. three specialists: perception, body, memory;
4. 2-slot workspace;
5. 64-entry engram bank;
6. constrained action head;
7. no free-form speech initially.

Run three questions:

**A. Phenotype:** Can genome coefficients reliably produce different behavioural policies without destroying competence?

**B. Memory:** Can a learned preference survive context reset through engram retrieval?

**C. Workspace:** Can we create a task where local perception contains the answer but behaviour succeeds only when the relevant feature wins global broadcast?

If those three work, the core game is technically justified.

Then—and only then—draw the impossibly adorable ears.

# Long-term language research programme — 2026-11-07

Status: **proposal, unrun beyond the L0 audit and the L1 pilot baseline.** This
document states what we would have to measure to say that a Mochling has
acquired usable language, and what would make us abandon that claim. It is
written to be falsified, not to be believed.

Companion documents:

- `docs/LANGUAGE-L0-AUDIT-20261107.md` — what the current system actually does, measured.
- `docs/LANGUAGE-L1-PROTOCOL-20261107.md` — the preregistered next experiment.
- `docs/LANGUAGE-L1-PILOT-20261107.md` — the pilot baseline results and the decision they force.

## 0. Purpose and non-goals

The question is narrow and empirical: *can a ~27M-parameter causal language
model, embodied in this simulation and given grounded supervision, come to use
language about its own situation — and eventually tell another creature
something the other creature can act on?*

Non-goals, stated because they are the easy things to accidentally build:

- Not a chatbot persona. No system-prompt roleplay, no canned dialogue, no
  authored fallback strings presented as speech.
- Not fluency. A fluent sentence that is not conditioned on the creature's
  actual information state is a failure, not a partial success.
- Not a sentience claim. Every statement here is about measurable behaviour.
- Not a demo that hides failure. If the answer is "no with this architecture",
  the programme's job is to establish that rigorously and say so.

## 1. Starting state (verified 2026-11-07, see the L0 audit for numbers)

- Runtime default is the frozen checkpoint `mvp-0.11`
  (sha256 `03b754aa…`), 28,388,458 parameters, 1,018,986 trainable bridge
  parameters, ancestor `qyxu1994/instanton-childes-heavy` frozen.
- Caretaker text enters a creature only as tokens in a 128-token rolling
  context that sits immediately before the action/speech query in the shared
  multimodal prefix. Body, entity, caretaker and working-state inputs are
  projected separately and are not text.
- `mvp-0.11` has **no trained speech readout** (`speech_readout.enabled` is
  false), so its utterances are ancestral continuations of the prefix. The
  historical experimental checkpoint `dialogue-20261011` (opt-in, never
  promoted) does carry a trained residual speech decoder.
- Generated speech is appended to the same context used by motor decisions, so
  speech can move the action distribution without any motor weight changing.
- Per-creature context, utterance state, memory bank and RNG are separate and
  verified isolated; rolling context survives save/restore.
- The historical dialogue experiment consumed reserved worlds 16000–16047. Those
  must never be used again as a blind test.

## 2. The four competences, defined operably

Each competence gets its own instrument and its own claim language. They are not
merged into one objective, because a single successful demo cannot tell us which
of them happened.

**A. Grounded comprehension.** At a *fixed* observation, does caretaker text
change the model's decision distribution in a direction predicted by the text's
referent? Measured as: post-mask verb and target distributions, with and without
text; a declared expected direction per utterance; null noise floor from
repeating the *same* utterance; fresh paraphrases and fresh worlds.
Cannot establish: that the creature understood meaning rather than a surface
association, unless paraphrase generalization holds.

**B. Grounded expression.** At a fixed question and scene, does the generated
answer depend on a variable the creature can actually perceive (body value,
visible cue, attempted action, experienced outcome) in the declared direction?
Measured as: generated transcripts with declared answer rules, paired
counterfactuals, and the determinism baseline (same inputs twice).
Cannot establish: truthfulness in general; only conformance on the declared
question set. Must never be scored by an external judge model.

**C. Learning across experience.** Does linguistic behaviour change *because of
an encounter*, rather than because the utterance is still inside the 128-token
window? The three arms must be separated explicitly:

| arm | what changes | how to tell it apart |
|---|---|---|
| 1. no experience | nothing | baseline transcripts |
| 2. short dialogue context | the window still holds the words | test immediately vs after the window rolls over (≥128 new tokens) |
| 3. episodic memory | a retrieved engram | test with memory full/absent/counterfactually permuted, observation fixed |
| 4. parameter change | weights | only if a training run is explicitly authorised; verify frozen-parameter identity for everything else |

A creature answering differently later is *not* evidence of learning until arms
2 and 3 are excluded by measurement.

**D. Inter-creature communication.** Does a bounded message from a sender, who
sees something the receiver cannot, change the receiver's action in a direction
that depends on the message's content?
Measured as: receiver's post-mask action distribution and executed action
across six conditions — no message, fixed message, shuffled message,
misleading message, informative message, informative message from an unseen
partner — at a *fixed* receiver observation.
Prerequisite: a real sensory asymmetry must exist in the habitat. The current
world has no general occlusion; an information-asymmetry experiment cannot be
claimed until that is implemented and tested. Two programmes must stay separate:
human-readable grounded messages, and an emergent arbitrary code. Neither
implies the other.

## 3. Hypotheses and their falsifiers

Each hypothesis names the cheapest measurement that would kill it.

**H-L1 (comprehension exists at all).** A caretaker utterance produces a
post-mask action-distribution shift in the declared direction, larger than the
same-utterance-repeated noise floor, on fresh paraphrases and worlds.
*Falsifier:* shifts never exceed the noise floor across ≥20 fresh paraphrases, or
the direction is unpredictable from the utterance.

**H-L2 (expression is grounded).** Generated answers track a perceived variable
in the declared direction at fixed question and fixed scene.
*Falsifier:* answers are invariant to the variable, or conform at chance on the
declared rule with raw transcripts showing generic continuations.

**H-L3 (retention outlives the window).** After an encounter and after the
128-token window has rolled over, the creature still answers about that
encounter differently from a creature that never had it.
*Falsifier:* answers revert exactly to the no-experience baseline once the
window expires, and no memory-ablated arm differs.

**H-L4 (the existing memory representation is sufficient).** Engrams can carry
the distinctions H-L3 needs.
*Falsifier:* permuting or removing retrieved engrams leaves answers and actions
bit-identical, or the perceptual dimensions of two genuinely different
experiences collide. (Prior evidence: the H2 ablation found memory moves the
selected verb but not the target; capacity 50, eviction before regrowth.)

**H-L5 (language work does not break the organism).** Speech changes leave
autonomous care competence intact.
*Falsifier:* care regression beyond the declared tolerance, or a motor decision
changed by a speech path that was supposed to be isolated.

**H-L6 (communication transfers).** An informative message beats shuffled, fixed
and no-message controls for a receiver with a real information deficit.
*Falsifier:* no advantage over the shuffled control, or an advantage explained
by message length, sender identity, or pre-existing action bias.

## 4. Instruments, and what each cannot establish

| instrument | measures | cannot establish |
|---|---|---|
| motor-coupling probe (fixed observation, text on/off) | A | meaning vs coincidence; behaviour in other states |
| paired-counterfactual expression battery | B | truthfulness beyond the declared set |
| window-rollover + memory-ablation design | C (arms 1–3) | anything about arm 4 unless training is authorised |
| receiver-condition design with message controls | D | that a human can read the code; that an arbitrary code emerged |
| frozen-parameter identity check + care suite | L5 | that the creature is otherwise unchanged in unmeasured ways |
| raw-transcript review by the operator | sanity | statistical claims |

Declared answer rules are lexicons, not judges. They are weak instruments; every
report must print the raw transcripts next to the rates so a human can disagree
with the lexicon.

## 5. Data governance

1. **World truth may supervise targets, never enter as inputs.** A target string
   may be derived from recorded simulator state; the model must infer the answer
   from permitted observations at inference time.
2. **Provenance per row.** Every training example records the world seed, tick,
   observation hash, the action actually attempted, its recorded outcome, the
   preceding utterances, and the generator (human-authored or teacher paraphrase).
3. **Tokenization parity.** The live tokenizer has `add_prefix_space = true`, so
   encoding a whole transcript and appending it in runtime segments produce
   different token ids at segment boundaries (measured in the audit). Training
   data must be assembled by the same segmented append path the runtime uses, and
   a parity test must assert it.
4. **Split hygiene.** Consumed sets are listed in the audit. New experiments
   declare fresh world-seed ranges and fresh phrasings *before* running; a
   consumed set is never re-described as blind.
5. **No teacher with privileges.** A teacher may only use the creature's
   unprivileged information state to generate demonstrations.

## 6. Gates

Historical promotion gates remain the minimum comparator: ≥90 % correct turns,
≥80 % complete exchanges, ≥95 % greetings, ≥80 % per other response kind, first-
question and warm-greeting controls, fresh care regression, frozen ancestor and
non-speech parameter identity, real Godot pointer/protocol checks.

Added by this programme:

- **G-A1**: declared-direction comprehension shift above the noise floor on
  ≥20 fresh paraphrases, in ≥2 worlds.
- **G-B1**: paired-counterfactual answer conformance above the determinism
  baseline on held-out phrasings.
- **G-B2**: zero answers that name a cue the creature did not perceive.
- **G-C1**: retention distinguishable from window-only (test after rollover).
- **G-L5**: no motor/care regression outside the declared tolerance.
- **G-D1**: informative message advantage over the shuffled control, replicated
  across ≥3 sender/receiver pairs.

A candidate that passes some gates and fails others is reported as such; no gate
may be dropped after seeing results.

## 7. Compute economy

- CPU only; no GPU requirement, no paid cloud, no remote checkpoint publication.
- Frozen ancestor in every experiment; trainable parameters limited to the
  existing speech adapter modules (≤ ~1.5M) unless a written amendment justifies
  more.
- Measured per-run budgets: a decision is ~15–18 ms; an utterance is ~130 ms for
  the trained speech path and ~580 ms for the untrained ancestral path (audit);
  a 1,000-step adapter run on cached features must fit inside one hour of one
  CPU.
- Cached features are allowed only when the frozen prefix is demonstrably
  identical; a cached-loss vs full-prefix parity test is mandatory.

## 8. Milestone ladder

**L0 — audit and falsification baseline (this PR).** Measured system behaviour,
negative findings, corpus/split inventory, cost, provenance. Done when the audit
exists with raw evidence.

**L1 — controlled grounded dialogue.** Preregister, then train one small
parameter-efficient speech adapter on genuinely paired examples, and evaluate
complete responses on untouched phrasings and worlds. Entry: L0 audit accepted.
Kill: if held-out conformance does not beat the frozen checkpoints beyond the
declared tolerance, or care regresses, no promotion and no second training sweep
without a written diagnosis of *why* the first failed.

**L2 — longitudinal acquisition.** Four arms (no experience, window only,
retrieval, explicit learning mechanism). The fourth arm needs a separate design
decision and its own approval; it is not to be added to the runtime silently.
Kill: if retention never outlives the window and permuted engrams produce
identical behaviour, the memory representation is named as the constraint and
replacing it becomes its own experiment — not a quiet rewrite.

**L3 — inter-creature communication.** Requires a real sensory boundary first
(occlusion or private perception instrumented and tested). Then the receiver
design with the six message conditions. No hand-authored message policy.

## 9. Known defects that bound any claim

- Target binding: a remembered successful harvest can select the right verb and
  the wrong target (nest). Load-bearing for any "the creature knows where the
  food is" claim.
- Memory: capacity 50, eviction by weakest strength before regrowth (35 s), so a
  plant memory can die before the fruit returns; perceptual dimensions of
  repeated failures collide pairwise (cosine 1.00 in the H2 run).
- Speech→motor coupling: appended speech changes post-mask probabilities
  (measured TV up to 0.057 on the experimental checkpoint at one fixed
  observation) and historically flipped care outcomes.
- Tokenizer boundary: prefix-space insertion makes whole-transcript encoding
  differ from segmented appends.
- Authored phrasings: development scores are adaptive and are not phrasing-
  generalization evidence; only declared fresh phrasing sets count.

## 10. What would falsify the whole programme

Three outcomes, any of which would mean the architecture, not the training
recipe, is the binding constraint:

1. **No comprehension signal.** Across ≥20 fresh paraphrases and ≥4 worlds, no
   utterance moves the action distribution beyond the repeat-noise floor, while
   the same text provably reaches the model (token ids verified). Language is
   then decoration in this architecture.
2. **No generalization from supervision.** A parameter-efficient adapter trained
   on grounded pairs reaches the training distribution but stays at baseline on
   held-out phrasings and worlds, while a simple non-transformer baseline trained
   on the same data generalizes. The language model then adds no inductive value
   for this task.
3. **No retention.** Memory ablations and permutations leave behaviour
   bit-identical, and answers revert to baseline after window rollover. The
   creature then has no usable past, whatever its language.

If any of these is established, the honest report is "no, with this
architecture", with the measurement that shows it — not a smaller promise, and
not a demo that pretends.

# Reading note: "Google sleep/memory research" — identification unresolved

**Date:** 2026-10-27
**Status:** reading note, not an implementation plan. **Nothing in this note is incorporated
into the runtime, and nothing in it should be cited as if the paper were identified.**
**Author of the lead:** Anna (verbal, "the newly discussed Google sleep/memory research")

---

## 0. Honest state of the identification

I could not identify the paper unambiguously in this session, and I did not guess.

- A web search returned summaries of several candidate lines (Letta/UC Berkeley
  "sleep-time compute", April 2025; a claimed "Google Sleep Framework" with NREM/REM-inspired
  phases and a Mixture-of-Experts parametric consolidation; a claimed "Sleep-Consolidated
  Memory" preview). **All of those results came back without grounding sources**, so they are
  unverified and may be fabricated by the search layer. I am not treating any of them as fact.
- Direct retrieval from arXiv failed (no network egress from this machine via curl, and the
  `fetch` tool skipped the Atom response). So I could not confirm a title, authors, venue or
  date.

**What is needed before this note becomes actionable:** the paper's title and link (or a PDF)
from Anna. Until then, the sections below describe *concept space*, not any specific paper's
techniques.

## 1. Concepts that overlap with Mochlings

Three distinct things get called "sleep" in this literature. Keeping them apart matters,
because Mochlings can only ever do the first one cheaply.

1. **Offline reorganisation of an episodic store (retrieval side).** During "downtime", a
   process re-reads recorded experience, summarises, deduplicates, re-ranks, links or forgets
   engrams — the store changes, the *weights* do not. This is the only mechanism that fits
   Mochlings' architecture today: the engram bank and the retrieval key are data structures,
   and MVP-2 already plans a content-addressable engram bank with sleep consolidation.
2. **Offline consolidation into parameters (learning side).** Experience is distilled into
   weights — replay, distillation, gradient steps, or MoE expert updates during idle periods.
   This changes the checkpoint. In Mochlings terms it is a *training* mechanism, and it is
   outside the frozen-controller experiments for exactly the reason the Hungry Mochling study
   exists: the controller is the subject, not the thing we are allowed to retrain mid-study.
3. **Test-time compute shifting.** "Sleep-time compute" in the Letta sense is not memory
   consolidation at all: it is moving *inference* work off the user-critical path into idle
   time, so the same model produces better answers without extra latency. It has no analogue
   in a Mochling, which has no user-critical path and no chain-of-thought to pre-compute.

## 2. What each would require in Mochlings

| concept | mechanism needed | fits MVP roadmap? |
| --- | --- | --- |
| offline reorganisation of engrams | a scheduled pass over the bank: re-summarise, re-key, decay, merge | **yes** — this is MVP-2's sleep consolidation |
| consolidation into weights | training loop, distillation target, checkpoint promotion | no — separate authorisation, separate study, breaks the frozen baseline |
| test-time compute shifting | a scratchpad / longer reasoning per decision | no — the controller has no generated text, and CPU budget is 1–3 decisions/s |
| parametric memory (MoE experts per "memory") | architectural change to the checkpoint | no — new architecture, new checkpoint, new baseline |

## 3. Relevance to the current feeding-memory findings

The Hungry Mochling result is a *retrieval-side* phenomenon: the newborn's eat probability
follows the **retrieved** set, and retrieval is cue-keyed (an engram about a green herb is not
returned for a red berry cue). Two consequences that any sleep-inspired design must respect:

1. **Consolidation cannot substitute for experience.** No amount of reorganisation of an empty
   bank produces a positive eat engram; the newborn's problem is that it has nothing to
   consolidate. Any scheme that "consolidates during sleep" must not be allowed to invent
   engrams — the provenance decision (`docs/NEWBORN-MEMORY-PROVENANCE-20261027.md`) applies
   unchanged.
2. **The most valuable reorganisation is re-keying, not summary.** If an eat success on a
   green herb cannot be retrieved when the animal faces a red berry, a consolidation pass that
   generalises the *cue* (or links two food cues to one experience) is the plausible mechanism
   — and it is testable read-only, on recorded traces, before any implementation.

## 4. Evidence we would need before borrowing any such mechanism

1. A **reproduced baseline** of the current controller with and without the consolidation pass,
   on the same seeds, showing where behaviour differs.
2. Proof that the pass **cannot fabricate** content: every engram after consolidation must
   still trace to an executed action (see the provenance decision §6).
3. A **retrieval-quality measurement** separate from behaviour: does the pass actually change
   which engrams are returned for a cue, or is it cosmetic?
4. A demonstration that the effect is not just "more tokens of memory" — the matched
   counterfactual design already used in `docs/HUNGRY-MOCHLING-20261027.md` §3.2 applies here
   too (hold count and order fixed, vary only the consolidated content).
5. If it consolidates into weights: a frozen checkpoint identity, and a study that treats the
   checkpoint change as the subject, not as a side effect.

## 5. Recommendation

Treat this as a research lead only. If Anna names the paper, the note can be rewritten around
what it actually claims; until then the safest statement is:

> "Sleep-inspired consolidation is plausible for Mochlings at the retrieval-store level
> (MVP-2), not at the weight level, and it would have to obey the provenance rule.
> We have not verified any specific claim from the paper Anna mentioned."

# Third-Party Licences and Model Provenance

This document establishes the provenance, licensing conditions, and legal/scientific constraints governing external models and corpora used in Project Mochi research.

---

## 1. Ancestral Causal Language Models: BabyLM 2026 Instanton Checkpoints

Project Mochi evaluates the following ancestral causal language model checkpoints for grounding and embodied cognition:

- `qyxu1994/instanton-baseline`
- `qyxu1994/instanton-childes-heavy`
- `qyxu1994/instanton-dialogue-heavy`

### 1.1 Model & Code Licence
- **Licence:** MIT Licence
- **Author / Submitter:** Qingyang Xu (`qyxu1994`) and the BabyLM 2026 Challenge research community.
- **Architecture:** 6-layer GPT-2 causal language model (~27.4M parameters, hidden size 512, 8 attention heads, 16,000 byte-level BPE vocabulary).
- **Upstream Repositories:** Hosted on Hugging Face Hub under the `qyxu1994` namespace.

### 1.2 Training Data Provenance & Commercial Usage Notice
The BabyLM 2026 challenge training mixture includes samples from multiple heterogeneous corpora:
- **CHILDES** (TalkBank / CHILDES database — research and educational use under Creative Commons BY-NC-SA or original contributor terms);
- **OpenSubtitles** (community subtitle translations);
- **British National Corpus (BNC)** (academic research license);
- **Wikipedia & Simple English Wikipedia** (CC BY-SA);
- **Gutenberg / BookCorpus / Children's Stories**.

> **Important Licensing Invariant:**  
> While the model weights and architecture code are released under the MIT Licence, the original raw BabyLM training mixture contains components subject to non-commercial or copyleft upstream terms. The raw training dataset **MUST NOT** be assumed to be a commercially unencumbered or redistributable corpus.

### 1.3 Repository Data Hygiene
- **Zero Weight Vendoring:** Model weight binaries (`.bin`, `.safetensors`, `.pt`) are downloaded on-demand to local cache directories and are strictly excluded from the Git repository via `.gitignore`.
- **Zero Raw Dataset Vendoring:** No raw multi-gigabyte BabyLM corpora are committed or cloned into this repository.


## 2. Visual development assets

Painted concept references and shipped terrarium PNGs have per-file model, prompt,
reference and SHA-256 records in `art/concepts/provenance.jsonl` (9 records) and
`terrarium/art/provenance.jsonl` (23 records). All recorded file hashes matched
during the 2026-10-19 integration. These are development assets: records marked
licensing unrecorded remain unresolved. Private repository integration does not
clear them for public redistribution or authorize public publication.

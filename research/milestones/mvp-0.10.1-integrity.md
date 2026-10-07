# MVP-0.10.1 — Runtime & Checkpoint Integrity Pass

**Status:** Proposed fix branch  
**Scope:** No new organism capability; integrity corrections only.

## Why this pass exists

Manual review of MVP-0.10 found three integrity problems:

1. The launcher still passed a 2.5 Hz default into a server whose physics loop was designed for 20 Hz. At 0.8 m/s this produced ~0.32 m authoritative movement jumps instead of ~0.04 m physics microsteps.
2. The launcher silently selected MVP-0.7b when the MVP-0.10 bridge was absent, making a visually functional run scientifically ambiguous.
3. MVP-0.10 documentation described speech too strongly. Referential language was trained causally into physical target choice, but the speech path had no next-token training objective.

## Corrections

- Default authoritative physics rate is 20 Hz; cognition remains 2.5 Hz.
- Godot locomotion validation rejects the old ~0.32 m cadence regression.
- Named checkpoint catalogue introduced with MVP-0.7b and MVP-0.10 entries.
- Missing named checkpoints may be fetched from Hugging Face; explicit paths remain strict.
- There is no automatic fallback from MVP-0.10 to MVP-0.7b.
- Downloaded checkpoints receive a SHA-256 provenance sidecar.
- Hub-downloaded PyTorch checkpoints are loaded with `weights_only=True`.
- `scripts/fetch_checkpoint.py` and `scripts/publish_checkpoint.py` provide explicit distribution workflows.
- The experimental speech query is excluded from the supervised trainer parameter set until a next-token speech objective exists.
- Research reports now distinguish trained language-conditioned motor control from experimental prefix-conditioned speech generation.

## Hugging Face convention

Default repository:

`anicka/mochlings`

Environment overrides:

- `MOCHI_HF_CHECKPOINT_REPO`
- `MOCHI_HF_CHECKPOINT_REVISION`

Published filenames remain stable catalogue artifacts, e.g.:

- `childes_mvp07b_bridge.pt`
- `childes_mvp010_bridge.pt`

Recommended publication policy: publish checkpoints that correspond to scientifically meaningful milestone boundaries, not every transient training run.

## Independent Verification Results

All verification commands were executed independently on CPU:

1. **Checkpoint Resolution Tests (`tests/terrarium/test_checkpoint_resolution.py`):**
   - **Result:** 6 passed in 4.34s.
   - Covers: 20 Hz CLI default, strict non-fallback for explicit missing paths, automatic download + SHA-256 provenance sidecar generation, offline fail-loud behaviour, unknown checkpoint ID rejection, and safe `weights_only=True` bridge loading.

2. **Full Test Suite (`pytest -v`):**
   - **Result:** 138 passed, 4 xfailed, 0 failed in 35.39s (100% CPU).

3. **In-Engine Godot Playtest Validator (`scripts/run_playtest_validation.sh`):**
   - **Result:** Tests 1 through 9 all passed cleanly.
   - **Locomotion Cadence (TEST 8):** Max observed single-step displacement was **0.0403 m** (expected ~0.04 m for 0.8 m/s at 20 Hz physics, strictly below the 0.18 m rejection threshold).
   - **Dialogue (TEST 9):** Nonempty prefix-conditioned ancestral generation succeeded and received backend response acknowledgment. This protocol test does not establish speech grounding.

4. **Hugging Face Hub Checkpoint Publication & Fresh Download Verification:**
   - Model repo: [`anicka/mochlings`](https://huggingface.co/anicka/mochlings) (public)
   - Published:
     - `childes_mvp010_bridge.pt` (SHA-256: `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922`)
     - `childes_mvp07b_bridge.pt` (SHA-256: `e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235`)
   - Fresh download from remote HF Hub into temporary directory verified: SHA-256 match, `.provenance.json` sidecar created, and safe `torch.load(..., weights_only=True)` succeeded.

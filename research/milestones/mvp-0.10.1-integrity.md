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

`barbonara/mochlings`

Environment overrides:

- `MOCHI_HF_CHECKPOINT_REPO`
- `MOCHI_HF_CHECKPOINT_REVISION`

Published filenames remain stable catalogue artifacts, e.g.:

- `childes_mvp07b_bridge.pt`
- `childes_mvp010_bridge.pt`

Recommended publication policy: publish checkpoints that correspond to scientifically meaningful milestone boundaries, not every transient training run.

## Verification required before merge

Run locally:

```bash
pip install -e ".[dev]"
pytest -v tests/terrarium/test_checkpoint_resolution.py
pytest -v
bash scripts/run_playtest_validation.sh
```

The final playtest should report authoritative locomotion steps consistent with 20 Hz physics (well below the old ~0.32 m step size).

This report does not claim those commands were independently executed by the reviewer who prepared the fix branch.

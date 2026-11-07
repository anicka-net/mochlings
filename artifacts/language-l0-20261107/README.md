# L0 language audit evidence — 2026-11-07

Measurement-only evidence for `docs/LANGUAGE-L0-AUDIT-20261107.md` and
`docs/LANGUAGE-L1-PILOT-20261107.md`. Nothing here changes the runtime.

- `audit-mvp011.json` — every block of the audit run against the default
  checkpoint `mvp-0.11` (sha256 `03b754aa1179…`).
- `audit-dialogue20261011.json` — the same blocks against the opt-in
  experimental checkpoint `dialogue-20261011` (sha256 `45574dd87467…`), fetched
  from the published Hub revision `8487ac245c3893b7a2d7a27410b5559134e629a2`.
- `harness/audit.py` — the harness. It reads the runtime through its public API
  and writes JSON; it never trains, never promotes and never edits `mochi/`.

Fresh worlds: seeds `17000..17007`, declared before the run and unused anywhere
else in the repository. Historical consumed sets (`14000..14031` development,
`16000..16047` reserved) are not touched.

Reproduce both files:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python artifacts/language-l0-20261107/harness/audit.py \
  --checkpoint mvp-0.11 --out artifacts/language-l0-20261107/audit-mvp011.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python artifacts/language-l0-20261107/harness/audit.py \
  --checkpoint dialogue-20261011 --out artifacts/language-l0-20261107/audit-dialogue20261011.json
```

The second command needs the opt-in checkpoint at
`checkpoints/experimental/childes_dialogue_20261011_bridge.pt`.

Deviations made while building the harness (matcher bugs caught by reading raw
transcripts, one lexicon gap left un-fixed on purpose) are listed in
`docs/LANGUAGE-L1-PROTOCOL-20261107.md` §9. The JSON files carry the numbers as
finally measured.

# Phase 1 concept briefs

Status: **round v1 generated 2026-10-16** via the agy CLI `generate_image` tool (see `REVIEW_v1.md`).
The direct Gemini API key returned HTTP 429 (free-tier image quota = 0); with quota, `scripts/concept_gen.py` can be used instead:

```bash
.venv/bin/python scripts/concept_gen.py --model gemini-3-pro-image \
  --prompt-file art/concepts/briefs/01_habitat_keyframe.txt \
  --ref art/guides/guide_idle_follow.png --out art/concepts/habitat_keyframe_v1.png
.venv/bin/python scripts/concept_gen.py --model gemini-3-pro-image \
  --prompt-file art/concepts/briefs/02_creature_sheet.txt --out art/concepts/creature_sheet_v1.png
.venv/bin/python scripts/concept_gen.py --model gemini-3-pro-image \
  --prompt-file art/concepts/briefs/03_object_sheet.txt --out art/concepts/object_sheet_v1.png
```

Generate 10–20 variants per brief, then apply the Phase 1 gate (design bible §5 Phase 1):
a human picks; the reviewer checks against §4.C/§4.D/§4.E. Specifically reject any frame where
the creature reads as a mascot/plush (big eyes, smile, blush, front-facing), floors float or lack
mass beneath, the guide's walk lines moved, or objects encode edibility/toy-ness by look.

Every generated image is recorded in `provenance.jsonl` by `concept_gen.py` and is
**concept/reference only** — not a shipping asset — until a production method is chosen
(bible §5 Phase 1 item 4) and its licence recorded in `docs/licensing_third_party.md`.
The briefs deliberately never name the reference game (the tool refuses such prompts).

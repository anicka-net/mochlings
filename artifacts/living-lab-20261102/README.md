# Living Lab fixtures and events

`fixtures.json` — six real cases collected from the running terrarium (harness:
`harness/collect_fixtures.py`).
`explanation_events.json` — the assembled `ExplanationEvent v1` document: `schema_version`,
`checkpoint_id`, the single `keys` registry (title and caption templates), and six events.
`harness/assemble_fixture_events.py` — the reference assembler that produces that document.
`harness/verify_events.py` — mechanical verification: unique ids, every `source_refs` entry
resolves, the registry matches the assembler, captions are parameter-only and contain no literal
digits, no forbidden motive phrases, and a caption with non-empty `absence` never says "because".

## Packaging (unresolved, prototype only)

The Godot card prototype on `visual/living-lab-card-prototype` loads this document through
`res://../artifacts/living-lab-20261102/explanation_events.json`. That path is a development
convenience: `artifacts/` is outside the Godot project, so an exported build will not contain it.
A runtime needs a packaging step that ships this file (or at least its `keys` registry) inside the
exported resource tree and resolves it with `res://`. The registry must stay the single
authoritative copy of claim text; a GDScript mirror is a defect, not a workaround.

## Reproduce

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python \
  artifacts/living-lab-20261102/harness/collect_fixtures.py
python3 artifacts/living-lab-20261102/harness/assemble_fixture_events.py
python3 artifacts/living-lab-20261102/harness/verify_events.py     # OK: 6 events verified
```

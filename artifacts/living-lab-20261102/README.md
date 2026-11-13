# Living Lab fixtures, events and the packaged registry

`fixtures.json` — six real cases collected from the running terrarium (harness:
`harness/collect_fixtures.py`). It also carries an `identity` block (fixture set id,
per-case `session_id`, caretaker command sequence). That block is **metadata only**:
the measured cases are unchanged, verified by hashing the `cases` array before and
after the edit. It exists because a local id is not an identity: `eng_00000000`
appears in both `A_self_eat` and `F_rejected_eat` for two different experiences.

`explanation_events.json` — the assembled `ExplanationEvent` document
(`living-lab-explain/1.1`, `ref_contract = source-ref/2`): `schema_version`,
`checkpoint_id`, `fixture_set_id`, the single `keys` registry (title and caption
templates), and six events.

`harness/assemble_fixture_events.py` — the reference assembler that produces that
document. Every parameter is bound to the exact field that backs it, every reference
names its case and recording session, and no clause is printed whose field is absent.

`harness/verify_events.py` — mechanical verification: unique ids; every `source_refs`
entry resolves **inside its own recording**; an event may not mix records; coverage is
by case identity; every parameter equals the field it declares (including `$derived`
claims and the name of an active body gate); absent evidence is either a failure or an
explicit downgrade (an `optional` ref must name an absence entry, and no parameter may
be invented from it); captions contain no literal digits and no forbidden motive
phrases; and a caption with non-empty `absence` never says "because". It also requires
the packaged in-tree copy to be byte-identical.

`harness/package_registry.py` — writes/checks
`terrarium/art/guides/living-lab/explanation_events.json`.

## Packaging (resolved 2026-11-09)

The Godot card prototype loads the registry through
`res://art/guides/living-lab/explanation_events.json`, which lives **inside** the
project and is therefore present in an exported build. `package_registry.py` copies the
authoritative document byte for byte (never editing it), so there is still exactly one
source of claim text: a second, hand-edited mirror would be a defect. The repository
artefact path (`res://../artifacts/...`) remains as a development fallback only.
`harness/verify_events.py` fails if the packaged copy drifts.

## Superseded evidence

`superseded/explanation_events-v1.json` is the document the original `SourceRef v1`
contract produced, kept unchanged (see `superseded/README.md`). It is not the current
contract and should not be used to render cards.

## Reproduce

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python \
  artifacts/living-lab-20261102/harness/collect_fixtures.py
python3 artifacts/living-lab-20261102/harness/assemble_fixture_events.py
python3 artifacts/living-lab-20261102/harness/package_registry.py
python3 artifacts/living-lab-20261102/harness/verify_events.py     # OK: 6 events verified
godot --headless --path terrarium -s scripts/explanation_card_tests.gd
```

# Superseded Living Lab evidence

`explanation_events-v1.json` — the document assembled under the original
`living-lab-explain/1` / `SourceRef v1` contract (as merged by PR #39/#41, commit
`46a4b53` in the integration branch). It is kept unchanged as the record of what the
contract produced **before** the 2026-11-09 identity correction
(`docs/LIVING-LAB-L0-20261102.md` §3.5).

It is superseded because its references were not identity-safe: `eng_00000000`
exists in both `A_self_eat` and `F_rejected_eat` for two different experiences, and a
v1 reference naming only that local id could resolve to the other recording. The
current document is `../explanation_events.json` (`living-lab-explain/1.1`,
`source-ref/2`), and the packaged copy an exported game reads is
`terrarium/art/guides/living-lab/explanation_events.json` (byte-identical).

Nothing else in this directory is a measurement; the fixtures
(`../fixtures.json`) keep their measured cases unchanged and gained only an
`identity` metadata block (per-case `session_id`, care command sequence), verified by
hashing the `cases` array before and after the edit.

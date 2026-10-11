# Experimental release — 2026-10-11

Anna explicitly requested pushing source and updating the model after a laptop
trial with the explicit dialogue checkpoint produced a useful interaction.
The assistant pushed `sol/terrarium-learning-loop` and release tag
`dialogue-20261011` at source commit `066a889`, then published the bridge and
manifest as a GitHub prerelease:
https://github.com/anicka-net/mochlings/releases/tag/dialogue-20261011

Checkpoint:`childes_dialogue_20261011_bridge.pt`,4095345bytes,SHA-256
`45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84`.
The published asset was downloaded independently and its hash and manifest
verified. The exact staged asset reproduced Hi!,Hello!,hello→Hi! through live
layered_habitat session speech handling, resetseed42 for each question.
Matching installation instructions: `docs/experimental_dialogue.md` at the tag.
No copied run symlinks or private `/var/tmp` path is required on a laptop.

Release is opt-in. The default catalogue, installed MCP checkpoint and frozen
published MVP-0.11 remain unchanged. This is experimental publication, not
promotion past the failed conversation/care gates. Development/reserved/care
measurements and limits remain in REPORT.md and the released model card.

Hugging Face upload is prepared but not completed: CLI is not authenticated on
Edna. Staged package has only the bridge, manifest and experimental model card;
it does not overwrite existing bridge files or the Hub's root model card.
Authentication was requested without asking Anna to expose a token in chat.
After login, publish the staged package atomically, verify the downloaded hash,
then add an immutable optional catalogue entry and retain the old default.
No new training, paid inference, GPU job or live-service interruption occurred
for this release. Historical no-publication statements in REPORT.md describe
the earlier experiment phase before this explicit publishing authorization.

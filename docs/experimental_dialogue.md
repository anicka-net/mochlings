# Experimental dialogue release (2026-10-11)

Anna's laptop playtest confirmed that the new checkpoint gives a useful first
conversation interaction. This is an experimental release: unfamiliar questions
and care still fail acceptance. Default launches continue to select MVP-0.11.

## Install from Hugging Face

The experimental checkpoint is published in `anicka/mochlings` at immutable
revision `8487ac245c3893b7a2d7a27410b5559134e629a2`. The opt-in catalogue entry
checks its SHA-256 and fails rather than substituting a different checkpoint.
Update to the matching source branch on Mavis:

```bash
git fetch origin
git switch sol/terrarium-learning-loop
git pull --ff-only
uv pip install -e ".[dev,mcp]"
mochi-terrarium --checkpoint-id dialogue-20261011
```

The first launch downloads the bridge if missing. Later launches can add
`--offline`. The default remains MVP-0.11. The older GitHub release tag predates
this new named catalogue entry; use the explicit-path instructions below if
running that exact tag.

## Install the GitHub release with an explicit checkpoint

From your Mochlings checkout, fetch the release and select its exact source:

```bash
git fetch origin --tags
git switch --detach dialogue-20261011
uv pip install -e ".[dev,mcp]"
mkdir -p checkpoints/experimental
gh release download dialogue-20261011 --repo anicka-net/mochlings \
  --pattern 'childes_dialogue_20261011_bridge.pt*' --dir checkpoints/experimental
sha256sum checkpoints/experimental/childes_dialogue_20261011_bridge.pt
```

Expected SHA-256:
`45574dd8746715d7fe7777e902076a70be74cde4c0d0491c90844c1469e13e84`.
The download includes the bridge and its manifest. Files are real files; no
`runs/` symlink or source machine `/var/tmp` path is required.

Launch explicitly:

```bash
mochi-terrarium --offline \
  --checkpoint checkpoints/experimental/childes_dialogue_20261011_bridge.pt
```

`--offline` requires the ancestor to be cached already. If it is missing on a
fresh machine, omit that flag for the first launch. Check the startup
`Checkpoint` line. Plain `mochi-terrarium` loads the published MVP-0.11 default;
copying experimental files does not select them. Godot connects to the Python
backend and does not independently choose a model. Close a previous backend
before starting the new one on the same port.

## Validation and limits

Development:118/120turns,22/24complete exchanges; fresh questions240/240,
Hi after five earlier turns24/24. First reserved check:194/240turns and18/48
complete exchanges, with Why13/32. Greetings48/48. The fixed matcher was retained.

Toy pushing regressed to12/18 from the matching care-v3 baseline17/18. One of
four600-tick care worlds left food pending and reached energy0/hunger1. Speech
enters motor context despite unchanged motor weights. No reliable autonomous
care or general conversational ability is claimed for this candidate.

CPU344tests passed,4expected failures; real Godot pointer/protocol validation
passed. Frozen ancestor and non-speech parameters remain exact. Full evidence:
[dialogue report](../research/results/terrarium-dialogue-20261010/REPORT.md),
[model card](../huggingface/dialogue-20261011/README.md).

## Next work

First broaden authored question phrasings and contrast state, request, reason,
attempted action and experienced outcome at identical real information states.
Then freeze the finalized voice and rehearse existing motor heads under actual
new dialogue histories. Declare new untouched phrasing/world splits before
training and retain conversation/care gates.

A small visual/feedback pass can follow, or be explored independently without
changing experiment behavior. A second Mochling needs per-creature state,
controller, memory and CPU-budget checks first. Breeding remains a later
milestone; reliable individual interaction and a validated crossover objective
should precede it.

---
license: mit
tags:
- artificial-life
- embodied-ai
- mechanistic-interpretability
- babyllm
- pytorch
---

# Mochlings (Project Mochi) — bridge checkpoints & adapters

This repository contains the **bridge checkpoints and CPU runtime adapters** for **Mochlings**, a playable terrarium and artificial-life experiment inspired by *Creatures* (1996).

A Mochling combines a frozen BabyLM ancestor (`qyxu1994/instanton-childes-heavy`) with learned sensorimotor projection layers, action heads, a target-pointer head, episodic-memory projection, caretaker perception, and working interaction state. These files are not standalone language models; they are loaded by the Mochlings game and runtime.

## Play the game

- **Game page:** https://www.anicka.net/mochlings/
- **Linux x86_64 `.AppImage` (`v0.1.0`, self-contained & offline):** https://github.com/anicka-net/mochlings/releases/tag/v0.1.0
- **Source code & research notes:** https://github.com/anicka-net/mochlings

```bash
chmod +x Mochlings-0.1.0-x86_64.AppImage
./Mochlings-0.1.0-x86_64.AppImage
```

## Published artifacts

### Bridge checkpoints

| Checkpoint | File | SHA-256 | Notes |
|---|---|---|---|
| **MVP-0.11** *(current default)* | `childes_mvp011_bridge.pt` | `03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb` | Environment-dynamics bridge (event novelty, need-modulated reward, seeded layouts) |
| MVP-0.10 | `childes_mvp010_bridge.pt` | `768e476750af3b449ab6739a9801883f29f66532535b6f8ccc9c1c7fc59cb922` | Caretaker embodiment + PUSH + language-conditioned motor control |
| MVP-0.7b | `childes_mvp07b_bridge.pt` | `e23ea741d66170298dd16b78b823ceb9006311622d83a22d7364156d1d621235` | Working interaction state + episodic-memory sensorimotor bridge |

### Current runtime adapters (`v0.1.0` snapshot)

| Adapter | File | SHA-256 | Notes |
|---|---|---|---|
| Grounded speech v3 | `adapters/speech_grounded_v3.pt` | `c8814f1de41c32af7a066a52e43476530b5a2906443eeda8f2269f0f86561e68` | CPU speech overlay bundled in `v0.1.0` |
| Motor foraging v1 | `adapters/motor_foraging_v1.pt` | `3e79fc3a61aa25bfac6cae5d2657c9a81284d829aabd7319b66f2b3c89c3e9f0` | CPU motor foraging overlay bundled in `v0.1.0` |

## Upstream ancestor

Current published bridges target:

`qyxu1994/instanton-childes-heavy`

The ancestral Transformer (~27M parameters) remains frozen during bridge training and is not vendored inside the `.pt` bridge files.

## Running from source

```bash
git clone https://github.com/anicka-net/mochlings.git
cd mochlings
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
mochi-terrarium --family-demo
```

The launcher fetches `mvp-0.11` from this repository on first run and writes a local SHA-256 provenance sidecar. Everything runs on CPU; no GPU is required.

## Scientific scope & honesty

- A Mochling is governed by grounded perception, physiological state machines, and embodied action controllers, never a prompted chatbot.
- The grounded speech adapter is still early and imperfect (a sleeping Mochling may still insist it is not tired). See `research/claims.md` and `docs/PROJECT_HISTORY.md` in the [GitHub repository](https://github.com/anicka-net/mochlings) for full evaluations, negative results, and falsification criteria.

## Licensing and upstream-data note

The Mochlings code, bridge checkpoints, and adapters are released under the **MIT License**.

The upstream Instanton model code and weights are documented as MIT-licensed (`docs/licensing_third_party.md`), while the BabyLM training mixture includes upstream corpora with heterogeneous terms (including research/non-commercial restrictions). Do not assume the ancestral training corpus is commercially unencumbered or redistributable.

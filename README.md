# Mochlings (Project Mochi)

A playable terrarium and artificial-life experiment inspired by *Creatures* (1996).

Tiny creatures run tiny neural controllers grounded in perception, body drives, and physical actions rather than text chat. You watch two founders wander a multi-biome habitat (greenhouse, meadow, forest, beach), drop food and toys from a shelf, wire simple causal contraptions, pair them, and meet their offspring.

![Mochlings terrarium](docs/images/20261223-conservatory-v040.png)

## Quickstart

### Linux AppImage (no Python or Godot install required)

Download the latest `Mochlings-*.AppImage` from [GitHub Releases](https://github.com/anicka-net/mochlings/releases), mark it executable, and run it:

```bash
chmod +x Mochlings-*.AppImage
./Mochlings-*.AppImage
```

Saves are written to `~/.local/share/mochlings/`. Everything runs locally on CPU with the full demo stack bundled and enabled by default: two founders in the 4-biome Symbiotic Conservatory habitat (`cozy-v3`), `mvp-0.11` bridge, `speech_grounded_v4_rc1` grounded speech adapter, `traj_disambiguated` (V6) motor adapter, the Naturalist's Field Journal (`J`) & Field Lab, and causal contraption building (`B`).

### From source

Requirements: Python >= 3.10, Godot 4.x (`godot` in `PATH`), and `uv` (or `pip`). Everything runs on CPU; no GPU is required.

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Launch the two-founder family terrarium (fetches mvp-0.11 from Hugging Face on first run)
mochi-terrarium --family-demo

# Or offline if checkpoints/grounding/childes_mvp011_bridge.pt is already present
mochi-terrarium --family-demo --offline
```

To run headless without the Godot frontend:

```bash
mochi-terrarium --family-demo --headless --offline
```

## Controls

- **Camera:** mouse wheel / trackpad scroll, left-drag background, or `WASD` / arrow keys.
- **Objects:** drag berries, herbs, and toys from the shelf into the terrarium; hand-feed directly when a creature is hungry.
- **Bramble Gate & Build mode (`B`):** place, move, remove, and wire interactive objects (pressure plates, bramble gates, and berry dispensers) on any floor or terrace. Flick the blue ball both ways through a Bramble Gate to make it bloom — or wire it to a Berry Dispenser!
- **Journal & Field Lab (`J` / `F1`):** open the Naturalist's Field Journal to inspect traits, episodic memories vs. historical scrapbook, family lineage, and passive/experimental Field Lab telemetry.
- **Observe mode (`O` / eye icon):** hide the HUD for unobstructed aquarium viewing (`O` or `Esc` to restore). Press `L` to cycle Day / Dusk / Night lantern lighting.
- **Family:** pair two founders near the nest and wait for an egg to hatch. Offspring inherit coat and metabolism traits and start with zero memories.

## Architecture invariants

A Mochling is an autonomous artificial organism governed by grounded perception, physiological state machines, and embodied action controllers. It is never a prompted chatbot role-playing as a pet.

- **CPU-only runtime:** gameplay and tests run on ordinary laptop CPUs without CUDA.
- **No privileged-label leakage:** learned controllers observe physical cues and interaction outcomes, not hidden simulator answer keys like `is_edible`.
- **Honest baselines and claims:** empirical claims, negative results, and falsification criteria are tracked in [research/claims.md](research/claims.md) and [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).

See [AGENTS.md](AGENTS.md) for the full subsystem boundaries and [research/README.md](research/README.md) for the research portal.

## Building the Linux AppImage

```bash
./scripts/build_appimage.sh
```

This bundles a portable standalone Python runtime with CPU-only PyTorch, the `mochi` package, the `terrarium/` Godot project, the upstream Linux x86_64 Godot 4 binary, and the default `mvp-0.11` + ancestor weights into a single self-contained `.AppImage` + `.sha256`.

## Tests

```bash
pytest -q
```

## License

[MIT](LICENSE) (for whatever parts of an AI-assisted codebase copyright law considers copyrightable).

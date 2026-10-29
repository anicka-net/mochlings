# Play Mochlings today — 2026-10-29

The shortest path from a clean checkout to meeting the creatures. Everything here was verified on
the merged `main` (`d5905e2`) with the real Godot client against the real backend: two founders,
frozen `mvp-0.11`, `cozy-v2`, pairing, birth, inspection, hand-feed, save, load, reset, no research
flags. The long version — what to look at, what is off by default, and the observation sheet — is
[PLAYTEST-KIT-20261028.md](PLAYTEST-KIT-20261028.md).

## 1. Get the code

```bash
cd ~/playground/mochlings
git switch main
git pull --ff-only
```

If `git switch main` refuses because of local changes, `git status` first — do not throw work away
to get here. The verified commit is the merge of #28; anything at or after it works.

## 2. Start it

```bash
source .venv/bin/activate
python -m mochi.terrarium.cli --family-demo --offline
```

That is the whole command. `--family-demo` means two founders, a nest and pairing on by default;
`--creatures` is not needed (passing `--creatures 1` or `3` with `--family-demo` is refused).

What you need on the machine:

| requirement | check |
| --- | --- |
| Python env with `torch`, `numpy`, `pydantic`, `transformers`, `safetensors` | `.venv` in the repo already has them |
| Frozen checkpoint `mvp-0.11` (`03b754aa…`) | `checkpoints/grounding/childes_mvp011_bridge.pt`; the run verifies the SHA-256 and refuses a substituted file |
| Godot 4.6 binary | `godot --version` (here `/usr/bin/godot`, 4.6.2); or pass `--godot-bin /path/to/godot` |

The console prints `Checkpoint ID: mvp-0.11`, `Founders : 2`, `GUI Mode : Godot 4 Client` and
`Server : 127.0.0.1:8765` before the window opens. Two harmless lines may appear: a `runpy`
`RuntimeWarning`, and one extra `Loading weights` bar when a newborn constructs its own brain at
birth.

## 3. Pair them and watch a birth

1. Click **Pause** (or press **Space**) so nothing moves while you read the panels.
2. Click **Pair Mochlings**. The line under the button changes to `Birth pending...` (during the
   ceremony: `Weaving a new life: in 12.3s`), the button greys out, and **Recent** gains
   `[2.8s] Paired: mochi-1 & mochi-2`.
3. Press **Step** a few times, or resume and let it run. About twenty decisions later a third
   creature is born at the nest (in the verified run: *Zaemuzu*, `mochi-3`, at tick 27), and
   **Recent** shows `Birth: mochi-3`.

## 4. Meet the newborn

- Click its tab (or the creature itself). The care card shows its **own** numbers — the same ones
  the backend holds, not a smoothed display.
- Its **Memories** count starts at **0**, and the **Memories (F2)** panel is empty. It inherits a
  genome, a coat and its parents' generation number; it does not inherit their memories and nothing
  is written into its head for it.
- **Lineage & Traits** shows the inherited coat and metabolism/recovery alleles, and the panel reads
  `Population at cap (3/3)` once three creatures exist.

## 5. Food, objects, hand-feeding

- The right-hand shelf holds four items: **Sweet Berry**, **Crisp Herb**, **Wood Block**,
  **Sparkle Star** (names appear on hover). Drag one into the world to place food, an obstacle or a
  toy the creatures can push.
- To **hand-feed**: put a food item within reach of the selected creature; the *Caretaker Feeding*
  panel then enables **Hand-feed (F6)**. Afterwards it shows `Hand-fed at 12.8s`, the creature's
  Energy jumps and its Hunger drops — and its **memory count does not change**, because that was
  your action, not its decision.
- When the **creature** eats, the food disappears, its Energy rises by the food's nutrition, and its
  **Memories** count goes up by one. That count is the only on-screen sign the creature chose the
  meal.
- **F1** science overlay, **F3** learning plane, **F4** camera follow toggle, **Esc** closes a panel;
  scroll pans, and the pointer stays usable after clicking panels.

## 6. Save, load, leave

- **Save** (or **Ctrl+S**) writes `saves/population_seed<seed>.json` in the working directory;
  **Load** (**Ctrl+L**) restores it; **Reset** (**Ctrl+R**) starts the same seed over.
- Leaving: close the window (the backend exits with it) or press **Ctrl+C** in the terminal.
- Nothing else is written unless you ask: add `--log-session` for `logs/sessions/*.jsonl`, and
  `--record-history` for the passive spatial sidecar in `logs/history/`. Both are off by default,
  and so are the research scenarios (`--starter-food`, birth scenarios).

## 7. Things that may confuse a first-time player

- **Hunger is a percentage where a high number means a hungry creature.** `Hunger 8 %` is good.
- The tick/model status line is **hidden in normal play** by design — do not look for it.
- The shelf icons only name themselves on hover.
- "Next regrowth (red circle): in 21s" is internal wording for the food-respawn timer.
- **The newborn will probably not feed itself** in a first session. That is the honest state of the
  build, not a bug: its `eat` head needs a memory of a successful meal it made itself. Watch what it
  does instead.
- Pause before pairing if you want to read the family panel calmly; pairing while running is fine
  but the world keeps moving.

## 8. What this is not

Not a human playtest. The verification above is a scripted client driven through the real UI plus a
real window opened by hand. Whether the creatures feel alive is still something only a person at the
keyboard can answer — the observation sheet in
[PLAYTEST-KIT-20261028.md](PLAYTEST-KIT-20261028.md#10-observation-sheet-please-fill-this-in) is
waiting for that.

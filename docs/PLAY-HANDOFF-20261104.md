# Play it now — garden, family, and back to legacy (handoff, 2026-11-04)

Status: **ready to run, not yet played.** Every command below was executed on the branch
`garden/clean-20261103` and its output is quoted. This document is the handoff for a human
playtest; it cannot be replaced by any automated run, and nothing here infers what a human
experienced. The observation sheet is `docs/PLAYTEST-GARDEN-20261031.md`; this file is the
current, verified "how to run it and what to check" for the world as it now stands.

---

## 1. Launch — two creatures, playable garden

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --family-demo --creatures 2 --garden g1 --port 8765
```

Verified output (banner + listener):

```
[*] Checkpoint ID: mvp-0.11
[*] Founders   : 2
[*] Server     : 127.0.0.1:8765 (physics: 20.0 Hz)
[*] Cognition  : 2.5 Hz (0.4 s interval)
[*] Garden     : g1_visible (depleted bushes look different; the creature can perceive ripeness)
LISTEN 0.0.0.0:8765   (python)
```

The Godot client connects to `127.0.0.1:8765`; the CLI launches it unless `--headless` is
passed. `mvp-0.11` loads in about a second on CPU; there is no network access and no download.

## 2. Variants, all verified to start

| variant | command change | what changes |
|---|---|---|
| hidden ripeness | `--garden g2` | the bushes render identically whether ripe or empty; the creature cannot perceive ripeness, and the panel says so |
| legacy world | `--garden off` (default) | no garden at all; the two ordinary berries stand as before, and the world is byte-identical to `main`'s world |
| one creature | `--creatures 1` | a single founder; the bushes stay on the upper terrace rather than beside the nest (the authored founder scenario only relocates the berries when there are two founders) |
| cozy pacing | `--care-profile cozy-v3` | opt-in: `movement_expense_scale` 0.6 and `exhaustion_recovery_energy` 0.0045, frozen and pinned by `tests/terrarium/test_care_profile_freeze.py`. Default remains `cozy-v2`; leaving the flag off runs the default |

## 3. What you are looking at

* Two **rooted bushes** stand beside the nest, at ≈(3.0, 12.2) and ≈(5.0, 12.2) in the family
  layout, where the two ordinary berries used to stand. They are the only entities that look
  like plants: a green mound with **red berries**, not a red circle on the ground.
* **Ripe** (g1): green mound with red berries. **Empty** (g1): the same mound with no berries,
  visibly bare. **Regrowing** (g1): the mound with small pale sprouts. In **g2** all three look
  identical by design.
* Eating a ripe bush takes **one portion** and **leaves the bush standing**. A bush refills one
  portion after **35 simulated seconds** (≈ 35 s at 1× speed, ≈ 87 decisions).
* Trying to eat an empty bush is rejected by the world (`rejected not edible`). That is the
  world's honest verdict, not a bug.
* One portion is ≈ 29.4 s of body time at the measured drain of ≈ 0.0136 energy per simulated
  second. Two bushes together just exceed one body's drain; a single bush does not.

## 4. Panels

* **Garden panel** (top right, always on when the garden is enabled): in `g1` it shows each
  bush's state and portions (`bush_terrace (berry_bush) · 1/1 · ripe`) and reads the regrowth
  interval from the running world frame (`regrowth 35s`). In `g2` it shows
  `state unknown to the creature` for each bush and **no portion count** — deliberately.
* **Science (F1)** and **Memories (F2)** open the existing inspection panels; they are the same
  panels as before, not part of the garden, and the garden adds nothing to them. The Science panel
  scrolls inside its own frame: with language telemetry active its content is taller than the
  panel, so the mouse wheel over the panel moves the telemetry (and does not move the world
  camera), and a thin scrollbar appears on the panel's right edge.
* There are **no explanation cards** in play. The Living Lab card implementation exists as a
  separate, unmerged prototype; assembling live events and emitting a pinned event per actor is
  L1a and has not been authorised. If you see a card in play, that is a defect worth reporting.

## 5. Session mechanics to exercise

1. **Harvest a ripe bush** — walk the Mochling to a bush with berries and let it eat. It should
   lose hunger, gain energy, and the bush should lose one berry and stay standing.
2. **Depletion** — the bush shows no berries; the panel shows `0/1`. It must not vanish.
3. **Regrowth** — after ≈ 35 s the berry returns on the *same* bush, same position.
4. **Save / Load** — `Save` then `Load`: the bushes, their portions, and the remaining regrowth
   timer must come back the same; a depleted bush must not come back ripe.
5. **Reset** — `Reset` returns the seed-42 world: both bushes ripe, both creatures at the nest.
6. **Reconnect** — close the client and reopen it against the same server: the world continues
   and the bushes keep their state.
7. **Back to legacy** — stop the server and start it with `--garden off`: no bushes, the two
   ordinary berries are back, and nothing from the garden remains in the world or the panels.

Save/load/reset reproduction is covered by `tests/terrarium/test_garden.py` (38 tests), and the
reconnect frame was captured by the delegated visual run (`terrarium/art/guides/garden/screens/`).

## 6. Observation sheet — seven questions

Answer in plain sentences; give the number you actually saw, or write "did not observe".

1. Did the garden read as **alive**? When a bush emptied, could you tell it was the *same* bush
   that would refill, or did it read as a disappearing object?
2. Did you notice a **depletion** and a **refill**? Roughly how long was the bush empty, in your
   own sense of time? Did the same bush refill, or only a new one appear?
3. What did the Mochling do **at an empty bush**? Did it try to eat it, walk past, ignore it?
   How many rejected EAT attempts did you see?
4. Did it ever **return to a bush it had emptied**? If yes, roughly how long after (your count),
   and did it try immediately or wait?
5. Did it **use both bushes** — alternate, stay at one, or wander elsewhere?
6. Was there a moment where you **wanted it to do something it did not do**? Describe the moment
   and what you expected. This is the most useful question: it locates where the world gives a
   reason the creature does not act on.
7. In **g2** only: could you tell which bush was empty? If yes, what told you — and could the
   Mochling perceive that too? If your only clue was your own memory, say so: that is the
   intended condition.

Optional eighth question, unchanged from the original kit: did anything look **broken** —
a bush that vanished instead of emptying, a bush that refilled instantly, a bush eaten while
empty, a bush that could be pushed, anything appearing or disappearing without explanation?

## 7. Rules

* Do not attribute feelings to the Mochling in the write-up. Describe what it did and what the
  world recorded.
* Do not help it by moving it, editing a save, or hand-feeding during the timed part. If you do
  hand-feed, note when and to which bush: a hand-fed plant keeps its identity and loses a
  portion, so the resource state changes.
* Do not judge success by whether the creature ate well. The honest question is whether the
  world gave it a *reason to act differently*, and whether you could see that reason.
* Rejections are not bugs. An empty bush that stays empty is the feature.

## 8. What this can and cannot establish

**Can:** whether the garden is legible, whether the timing feels reasonable at human scale,
whether the creature's behaviour at an empty bush looks like wasted decisions, and where the
design fails to give a reason.

**Cannot:** whether the Mochling remembered anything (that is the H2 ablation, which measured
what retrieved memory does to a choice distribution), whether the garden improves its viability
(H6), or whether any human "felt" something scientific. Human impressions are data about the
experience of playing, never evidence about the creature.

## 9. Current measured state, for the record

* Garden supply ceiling: 2 × 0.40 nutrition / 35 s = **0.02286 nutrition per simulated second**.
  Two-creature intake measured **0.01354/s**, three-creature **0.02083/s** (91 % of the ceiling),
  one creature **0** garden portions in 600 s (it never reaches the terrace bushes). Legacy world
  measures **0.17854/s** because every eaten item queues a respawn.
* Regrowth interval 35.0 s is measured, not inherited; 4.0 s and 6.0 s were rejected because
  they are shorter than the round trip (27.29 s), which would make the garden non-depleting.
* The family eats *less* with the garden than without it. That is the intended ecology change:
  the garden replaces an endless respawn chain with a fixed plant on a measured schedule.

## 10. Reproduce the verification

```
python -m pytest tests/terrarium/test_garden.py -q                     # 38 passed
godot --headless --path terrarium -s scripts/garden_presentation_tests.gd  # 53 passed, 0 failed
PYTHONPATH=. python artifacts/garden-20261031/harness/food_budget.py --seconds 240 --reach-seconds 600
```

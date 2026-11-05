# Garden human playtest — kit and observation sheet (2026-10-31)

Status: **ready to run, not yet run.** This is a short human playtest of the persistent
garden. It is not a substitute for H0–H6, and it is not a measurement of the creature.
A human's impressions are data about the *experience of playing*, never evidence about
whether the Mochling learned, remembered or understood anything.

---

## 1. Launch

Prerequisites: the frozen `mvp-0.11` checkpoint is present locally
(`checkpoints/grounding/childes_mvp011_bridge.pt`), CPU only, no network, no downloads.
Run from the repository root with the project venv.

**Single creature, playable garden (recommended first run):**

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --garden g1 --port 8765
```

**Two creatures (family demo) sharing one garden:**

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --garden g1 --creatures 2 \
  --family-demo --port 8765
```

**Same world, hidden ripeness (the creature cannot see which bush is empty):**

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  .venv/bin/python -m mochi.terrarium.cli --garden g2 --port 8765
```

The banner prints which epistemic situation is active, e.g.
`[*] Garden : g1_visible (depleted bushes look different; the creature can perceive ripeness)`.

The Godot client connects to `127.0.0.1:8765` as usual. The plants now have their own drawn
art (mound, berries, sprouts) and the garden panel reads the live frame; see
`docs/PLAY-HANDOFF-20261104.md` for the current verified commands, the panel behaviour, and the
save/load/reset/reconnect checks.

Verified at the time of writing: the CLI starts, loads `mvp-0.11` in ~0.3 s on CPU, prints
the garden line, and listens on the chosen port.

## 2. What you are looking at

* Two rooted bushes replace the ordinary standing berries. In `g1` a bush with fruit is a
  **green mound carrying red berries**; an empty one is the **same mound with no berries**;
  a regrowing one shows pale sprouts. The older shape/colour description (green circle vs green
  square) predates the delegated visual pass and is no longer what you will see.
* Eating a ripe bush takes its fruit and **leaves the bush standing**. The bush refills after
  **35 simulated seconds** (≈ 35 s at normal speed, ≈ 87 decisions). Measured: the body burns
  ≈ 0.0136 energy per simulated second, and one fruit is ≈ 29.4 s of body time, so two bushes
  together *just* exceed the drain; one bush alone does not.
* Trying to eat an empty bush is **rejected by the world** (`rejected not edible`). That is
  not a bug and not a mistake: it is the world's honest verdict. Record it.
* The Mochling is an artificial organism with a body state and a memory bank. It has no
  inner life and no dialogue. Nothing in the interface will tell you what it "feels".

## 3. Observation sheet (fill in while playing, 10–15 minutes)

Answer in plain sentences. Where a question asks for a number, give the number you actually
saw, or write "did not observe".

1. **Did the garden read as alive?** When a bush emptied, could you tell it was the *same*
   bush that would refill, or did it read as a disappearing object?
2. **Did you notice a depletion and a refill?** Approximately how long was the bush empty, in
   your own sense of time? Did you see the same bush refill, or only a new bush appear?
3. **What did the Mochling do at an empty bush?** Did it try to eat it, walk past it, or
   ignore it? How many times did you see a rejected EAT?
4. **Did the Mochling ever return to a bush it had emptied?** If yes: roughly how long after
   (seconds, your count), and did it try to eat it again immediately or wait?
5. **Did it use both bushes?** Did it alternate, stay at one, or wander elsewhere?
6. **Was there a moment where you wanted it to do something it did not do?** Describe the
   moment and what you expected. (This is the most useful question in the sheet: it tells us
   where the world gives a reason the creature does not act on.)
7. **Did anything look broken?** Specifically: a bush that vanished instead of emptying; a
   bush that refilled instantly; a bush that could be eaten while empty; the creature pushed
   a bush (it must not be pushable); anything that appeared/disappeared without explanation.
8. **In `g2` only:** could you tell which bush was empty? If yes, what told you — and was it
   something the Mochling could also perceive? (If your only clue was your own memory, say
   so: that is the intended condition.)

Free-form at the end: one paragraph on whether the garden gave you a *reason to watch*, and
one on what felt missing.

## 4. Rules for the playtest

* Do not attribute feelings to the Mochling in the write-up ("it seemed sad", "it wanted").
  Describe what it did and what the world recorded.
* Do not "help" it by moving it, editing the save, or feeding it by hand during the timed
  part. If you do use the caretaker hand (hand-feed), note when and to which bush — a
  hand-fed plant keeps its identity and loses one portion, so it changes the resource state.
* Do not judge success by whether the creature ate well. The honest question is whether the
  world gave it a *reason to act differently*, and whether you could see that reason.
* Rejections are not bugs. A bush that empties and stays empty is the feature.

## 5. What this playtest can and cannot establish

**Can:** whether the garden is legible (a human can tell a bush is alive and empty), whether
the timing feels reasonable at human scale, whether the creature's behaviour at an empty bush
looks like a waste of decisions, and where the design fails to give a reason.

**Cannot:** whether the Mochling remembered anything (that is H2/H4, with ablations), whether
the garden improves its viability (H6), or whether any human "felt" something scientific.
Human impressions are not a measurement of the creature, and this document will not report
them as one.

## 6. Report back

Return §3 answers, plus: profile used (`--garden g1` or `g2`), creature count, whether the
client was the old or new visual path, and the session log path if `--log-session` was used.
Keep the answers verbatim; they are the record.

# Real-client smoke re-run, 2026-10-28

Same harness as `artifacts/integration-smoke-20261027/` (the Godot client driven through real UI
input against the headless backend), re-run on the stack tip with **no research flags**:

```
python -m mochi.terrarium.cli --headless --offline --creatures 2 --family-demo \
    --seed 42 --port <free> --log-session
```

Result: `smoke-report.json` `passed: true`, exit 0, zero script errors in `godot.log`.
Six screenshots, downscaled to 760 px: launch, pairing through the Pair button, birth at tick 27,
newborn selected via the creature selector, hand-feed beside the child, after reset.

What the run shows:

- backend care profile `cozy-v2`, model `mvp-0.11 (03b754aa)` in the client status bar;
- pairing → birth (`Zaemuzu`, mochi-3, energy 0.550, hunger 0.750, memory 0) → selection → pause
  (tick unchanged) → resume → hand-feed → save → load → reset;
- opt-in telemetry: 40 lines across three timeline epochs, no duplicate `(epoch, tick)` keys,
  every line carrying actors and the standard fields, and decisions in each epoch after the first.

What it does not show: whether the controls feel right, whether the creatures are engaging, or
anything about rendering quality beyond "the client drew a scene and a readable status bar". This
is a scripted smoke, **not a human playtest**.

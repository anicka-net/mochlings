# X′ artefacts — 2026-10-28

Protocol: `docs/ARM-X-PRIME-PROTOCOL-20261028.md` (committed before the preflight).
Result: `docs/ARM-X-PRIME-20261028.md`.

| file | what it is |
| --- | --- |
| `preflight.json.gz` | geometry/instrumentation audit, 8 seeds, child's first decision only, before any outcome |
| `harness/collect.py` | self-contained collection harness (its own pure analysis helpers) |
| `harness/analyze_xprime.py` | per-seed chain + arm aggregates |
| `harness/counterfactual.py` | level-2 read-only reward-field replay |
| `traces/arm-{N,X}/seed-{141..148}.json.gz` | 16 runs, 600 decisions each |
| `xprime.json` | analysis rows + summary |
| `counterfactual.json` | 232 replay rows + summary |

Reproduction:

```
python harness/collect.py --preflight 141 142 143 144 145 146 147 148
python harness/collect.py --arm X --decisions 600 141 142 143 144 145 146 147 148
python harness/collect.py --arm N --decisions 600 141 142 143 144 145 146 147 148
python harness/analyze_xprime.py traces/
python harness/counterfactual.py traces/
```

Notes a reader must keep in mind:

- The traces include the family preparation phase (`preparation_streams`) because the child's
  first decisions happen there; the analysis merges those rows before the running stream.
- The eight seeds are **not** eight independent behavioural draws: the child's early decisions are
  byte-identical across all eight (two distinct sequences), and four pairs of seeds share identical
  founder streams. The document states this.
- `birth_geometry` in each trace is captured after the 22 preparation steps, so the X′ child's
  recorded position (x = 7.32) already reflects its first approach. The birth point is x = 7.00 and
  the distance at tick 23 was 1.60 m, which is what the preflight measured.
- The counterfactual replays recorded inputs; it never opens a live session.

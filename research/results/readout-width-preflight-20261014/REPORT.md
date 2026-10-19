# Speech width feasibility — 2026-10-14

The frozen CPU preflight passed. Expanding64→128 speech units preserves all1,024 checked training-token logits exactly (maximum absolute difference0), including argmax. It adds141,120 parameters /564,480 FP32 bytes (0.538MiB). Interleaved decoder-only median latency ratio1.01149, below the prespecified1.25 bound; this is not a full-turn or laptop benchmark.

Prospective47e923d. Old incoming rows and outgoing columns are copied, new incoming rows initialized with a local RNG and new outgoing columns zeroed. Existing speech flags, frozen body trunk, language backbone, perception, memory and motor states remain unchanged; caller RNG is preserved. A unit checks initial function preservation, RNG isolation, rejection of invalid widths and nonzero gradients for new output columns.

This shows feasible initial function preservation, not trained quality or future retention. Added parameters remain within the existing MVP0 speech readout; the backbone is unchanged. Any later training comparison needs its own frozen plan, explicit wider-checkpoint loader, full CPU/serialization checks and unchanged original/fresh/cold/warm gates. No training, reserved calls, production mutation or deployment occurred in this preflight.

[Results](results.json), [plan](../../tasks/readout-width-preflight-20261014.json).

# PR 10: executed integration review, 19 October 2026

Reviewed [PR 10](https://github.com/anicka-net/mochlings/pull/10), source
`22b0a94`, already merged into main as `5f245b7`, together with PR 9 at
integration commit `61a1623`. The original PR explicitly reported that its tests
had not been executed. This review supplies local CPU execution evidence.

No blocking production defect found in the changed paths. PR 10 supplies the
production fixes; this follow-up records review and validation without modifying
them. Reviewed command parsing, sequence admission, speech ACK caching, server
serialization, owner replacement, reset/load transitions and client ACK handling.

The bounded cache retains the latest successful sequenced speech ACK. A retry
with the same sequence and text returns that original response without another
generation; changed text or reused non-speech sequences are stale. Subsequent
speech replaces the cache. Legacy sequence-zero speech deliberately continues
to generate for every request. A failed pointer move now produces an error ACK.
This is not an unlimited request-history cache or a persistent exactly-once
service across process restarts.

## Regression evidence

Ran the six new tests against archived pre-fix source `ad28528`, in an isolated
temporary directory with the same Python environment. Prediction: four failures,
two passes. Observed:

```text
4 failed, 2 passed in 4.54s
```

The failures detect duplicate generation, failure to replay an ACK after a newer
pointer command, sequence reuse with different speech, and a false success ACK
for a failed pointer move. [Actual failure output](pr10-20261019/before-fix.txt).
The ownership and legacy tests also passed before the fix; they protect preserved
behavior rather than independently demonstrating the original bug.

On the integrated source:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python -m pytest -q \
  tests/terrarium/test_say_command_idempotency.py \
  tests/terrarium/test_transport_integrity.py \
  tests/test_terrarium_feedback_protocol.py
```

```text
16 passed in 4.99s
```

An additional [executable lifecycle check](pr10-20261019/check_lifecycle.py) uses
a real CPU session and persistence path, substituting only deterministic speech.
Run from the repository root with the same offline/thread settings and
`PYTHONPATH=. .venv/bin/python research/reviews/pr10-20261019/check_lifecycle.py`.
[Observed output](pr10-20261019/lifecycle.txt):

```text
PASS: failed load preserves original replay ACK and generation count
PASS: successful load clears replay cache and permits fresh speech
PASS: reset clears replay cache and permits fresh speech
```

## Combined verification

Full suite, including the real Godot screenshot harness, with the same CPU,
offline and thread settings:

```sh
.venv/bin/python -m pytest -q
```

```text
501 passed, 4 xfailed in 101.00s (0:01:40)
```

[Full suite output](pr10-20261019/combined-pytest.txt);
[focused test output](pr10-20261019/focused-pytest.txt).
The four expected failures were already present. The visual harness ran; none
of its tests were deselected. No training, model promotion, default-checkpoint
change or new research acceptance claim is part of this integration.

Separate sequential Godot validation:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/run_playtest_validation.py
```

Exit 0: split UTF-8/reconnect framing, frame bound and drag cleanup pass;
all in-engine pointer tests, 13 presentation-integrity invariants and follow
camera pass. [Actual Godot output](pr10-20261019/godot-playtest.txt). The isolated
software renderer reports an unsupported V-Sync setting on shutdown. The speech
check validates protocol/generation, not reply quality: its default-checkpoint
reply is repetitive. This run supplies no dialogue-acceptance evidence.

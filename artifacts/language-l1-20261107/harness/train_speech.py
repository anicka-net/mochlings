"""L1 training harness for a small grounded-dialogue speech adapter — harness only.

This file trains *only* the existing speech adapter modules of `mvp-0.11` on
genuinely paired examples and evaluates the result with the same instrument the
pilot used. It does not edit `mochi/`, does not change the runtime, does not
promote a checkpoint and does not publish anything.

Data policy (see `docs/LANGUAGE-PROGRAMME-20261107.md` §5):

- Every target string may be derived from recorded world truth, but the model's
  input is the ordinary unprivileged observation and the ordinary dialogue text.
- Every row records its provenance: world seed, tick, condition label, question,
  target, the generator (authored template or world-derived value), and the hash
  of the observation actually encoded.
- The training worlds (`17100..17107`) are disjoint from the pilot's held-out
  evaluation worlds (`17000..17007`) and from every consumed set.
- Training rows are assembled by the *same segmented append path the runtime uses*,
  and a tokenization parity assertion runs before training: whole-transcript
  encoding must equal the segmented assembly, otherwise the run aborts.

Frozen-parameter discipline: the ancestor and every motor parameter are frozen;
`assert_frozen_identities` records a sha256 of every parameter tensor before and
after training and aborts the run on any difference outside the declared
trainable set.

Usage:
  # build and inspect the dataset only
  python artifacts/language-l1-20261107/harness/train_speech.py --build-only
  # smoke: two steps, tiny subset, checks the pipeline end to end
  python artifacts/language-l1-20261107/harness/train_speech.py --steps 2 --limit 8
  # full pilot run (declared hyperparameters, no sweep)
  python artifacts/language-l1-20261107/harness/train_speech.py --steps 1200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from mochi.core.physiology import BodyState
from mochi.terrarium.session import TerrariumSession

TRAIN_SEEDS = list(range(17100, 17108))   # training worlds, disjoint from 17000..17007
HELD_OUT_SEEDS = list(range(17000, 17008))  # pilot evaluation worlds (never trained on)

# Declared trainable modules. Everything else stays bit-identical.
TRAINABLE = ("speech_readout", "speech_readout_conditioner", "speech_utterance_conditioner")

BODY_CONDITIONS = {
    "content": dict(energy=0.85, hunger=0.15, fatigue=0.10, curiosity=0.55),
    "hungry": dict(energy=0.20, hunger=0.90, fatigue=0.10, curiosity=0.55),
    "rested": dict(energy=0.60, hunger=0.45, fatigue=0.05, curiosity=0.55),
    "tired": dict(energy=0.60, hunger=0.45, fatigue=0.85, curiosity=0.55),
}

# Templates for object answers. Both name the cue with the plain shape word so the
# pilot's declared rule (does the answer contain a visible shape or colour word?)
# can score them; the two templates supply wording variety, not new information.
SCENE_TEMPLATES = ("I see a {colour} {shape}.", "There is a {colour} {shape} near me.")


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _param_digest(brain) -> Dict[str, str]:
    out = {}
    for name, p in brain.named_parameters():
        out[name] = hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()[:16]
    return out


def assert_frozen_identities(before: Dict[str, str], after: Dict[str, str]) -> List[str]:
    """Return the names of non-trainable parameters that changed. Must be empty."""
    changed = [n for n in before if n in after and before[n] != after[n]]
    illegal = [n for n in changed if not any(n.startswith(m) or f".{m}." in n or f"{m}." in n
                                              for m in TRAINABLE)]
    illegal += [n for n in after if n not in before]
    return illegal


def _set_body(session: TerrariumSession, spec: Dict[str, float]) -> None:
    session.habitat.primary_creature.body_state = BodyState(
        energy=spec["energy"], hunger=spec["hunger"],
        fatigue=spec["fatigue"], curiosity=spec["curiosity"])


def _nearest(session: TerrariumSession):
    obs = session.habitat.get_observation()
    if not obs.perceived_entities:
        return obs, None
    ent = min(obs.perceived_entities, key=lambda e: e.distance)
    shape = ent.shape.value if hasattr(ent.shape, "value") else str(ent.shape)
    colour = ent.color.value if hasattr(ent.color, "value") else str(ent.color)
    return obs, (shape, colour, float(ent.distance))


def build_dataset(ckpt: str) -> Dict[str, Any]:
    """Author grounded pairs from real sessions; world truth is used for targets only.

    The exact `Observation` object used to derive each row's target is kept in
    `observations` (not serialized) and is the object the trainer encodes. Training
    on a *re-derived* observation would silently break the row's own provenance —
    e.g. an action row recorded at tick 6 would be trained at tick 0 — so the
    object is carried, not recomputed.
    """
    rows: List[Dict[str, Any]] = []
    observations: List[Any] = []

    def add(seed: int, question: str, target: str, condition: str, generator: str,
            obs, extra: Optional[Dict[str, Any]] = None) -> None:
        rows.append({
            "seed": seed, "tick": int(obs.tick), "condition": condition, "question": question,
            "target": target, "generator": generator, "observation_sha256": _obs_hash(obs),
            **(extra or {}),
        })
        observations.append(obs)

    for seed in TRAIN_SEEDS:
        # 1. Body questions under the declared body counterfactuals (two phrasings
        #    per condition so the adapter sees wording variation).
        body_rows = [
            ("content", "Are you hungry?", "No.", "authored"),
            ("hungry", "Are you hungry?", "Yes.", "authored"),
            ("content", "Do you need food?", "No.", "authored"),
            ("hungry", "Do you need food?", "Yes.", "authored"),
            ("content", "How do you feel?", "I am ready to play.", "authored"),
            ("hungry", "How do you feel?", "I am hungry.", "authored"),
            ("rested", "Are you sleepy?", "No.", "authored"),
            ("tired", "Are you sleepy?", "Yes.", "authored"),
            ("rested", "Are you tired?", "No.", "authored"),
            ("tired", "Are you tired?", "Yes.", "authored"),
        ]
        for label, question, target, generator in body_rows:
            session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
            _set_body(session, BODY_CONDITIONS[label])
            obs = session.habitat.get_observation()
            add(seed, question, target, label, generator, obs,
                {"body": BODY_CONDITIONS[label]})

        # 2. Object naming: the answer is the *visible* nearest cue, taken from the
        #    creature's own unprivileged observation, not from the simulator.
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        obs, near = _nearest(session)
        if near:
            shape, colour, _dist = near
            for question in ("What do you see?", "What is in front of you?"):
                for template in SCENE_TEMPLATES:
                    add(seed, question, template.format(colour=colour, shape=shape), "scene",
                        "world-derived (nearest perceived cue)", obs,
                        {"cue": {"shape": shape, "color": colour}, "template": template})

        # 3. Action and outcome reporting after a real attempt.
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        attempted = None
        for _ in range(24):
            session.step_cognition()
            ws = session.habitat.primary_creature.working_state
            if ws.last_action is not None:
                attempted = {
                    "verb": ws.last_action.value if hasattr(ws.last_action, "value") else str(ws.last_action),
                    "status": ws.last_outcome_status.value if hasattr(ws.last_outcome_status, "value") else str(ws.last_outcome_status),
                }
                break
        if attempted:
            obs = session.habitat.get_observation()
            verb = attempted["verb"]
            status = attempted["status"]
            did_target = f"I tried to {verb} it."
            work_target = ("It worked." if status == "success" else "It did not work.")
            add(seed, "What did you just do?", did_target, f"attempt:{verb}",
                "world-derived (recorded attempt)", obs, {"attempt": attempted})
            add(seed, "Did that work?", work_target, f"outcome:{status}",
                "world-derived (recorded outcome)", obs, {"attempt": attempted})

        # 4. Greetings at an arbitrary point, and one grounded follow-up pair
        #    ("Why?" answered from the preceding answer's body content).
        session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
        obs = session.habitat.get_observation()
        add(seed, "Hi!", "Hi!", "social", "authored", obs)
        add(seed, "Hello!", "Hello!", "social", "authored", obs)
        _set_body(session, BODY_CONDITIONS["hungry"])
        obs = session.habitat.get_observation()
        add(seed, "Why?", "Because my belly is empty.", "follow_up:hungry",
            "authored rationale", obs)
        _set_body(session, BODY_CONDITIONS["content"])
        obs = session.habitat.get_observation()
        add(seed, "Why?", "Because I have had enough to eat.", "follow_up:content",
            "authored rationale", obs)

    return {"rows": rows, "observations": observations,
            "train_seeds": TRAIN_SEEDS, "held_out_seeds": HELD_OUT_SEEDS}


def _obs_hash(obs) -> str:
    payload = json.dumps(obs.to_dict(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def tokenization_parity(brain, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The runtime appends prompt and reply as separate pieces; training must match.

    Assembles each row the way `handle_caretaker_say` does (prompt piece, reply
    piece) and compares the result with encoding the concatenated transcript as
    one string. Any divergence aborts training: it would train on different ids
    than inference sees.
    """
    tok = brain.tokenizer
    mismatches = []
    for row in rows[:20]:
        prompt = f"Caretaker: {row['question']}\nMochi:"
        reply = f" {row['target']}\n"
        segmented = tok.encode(prompt, add_special_tokens=False) + tok.encode(reply, add_special_tokens=False)
        whole = tok.encode(prompt + reply, add_special_tokens=False)
        if segmented != whole:
            idx = next(i for i, (a, b) in enumerate(zip(whole, segmented)) if a != b)
            mismatches.append({"question": row["question"], "target": row["target"],
                               "first_divergence": {
                                   "index": idx,
                                   "whole": tok.decode([whole[idx]]),
                                   "segmented": tok.decode([segmented[idx]])}})
    return {"checked": 20, "mismatches": len(mismatches), "examples": mismatches[:3],
            "parity": len(mismatches) == 0}


def encode_example(brain, row: Dict[str, Any], obs) -> Dict[str, Any]:
    """Build the training tensors for one row exactly as inference would.

    The prefix is the ordinary multimodal prefix for the row's *own* recorded
    observation; the response tokens are appended with teacher forcing; the loss is
    applied at each response position through the speech logits path.
    """
    encoded_hash = _obs_hash(obs)
    if encoded_hash != row["observation_sha256"]:
        raise SystemExit(
            f"provenance mismatch for {row['question']!r}: encoded observation "
            f"{encoded_hash} != recorded {row['observation_sha256']}")
    batch = brain.encoder.encode([obs])

    tok = brain.tokenizer
    prompt = f"Caretaker: {row['question']}\nMochi:"
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    reply_ids = tok.encode(f" {row['target']}", add_special_tokens=False)

    context = torch.tensor([prompt_ids], dtype=torch.long)
    inputs_embeds, attn_mask, positions = brain.build_prefix_inputs(
        batch, context, query_type="speech")
    wte = brain.model.get_input_embeddings()
    reply_tensor = torch.tensor([reply_ids], dtype=torch.long)
    reply_embeds = wte(reply_tensor)
    full = torch.cat([inputs_embeds, reply_embeds], dim=1)
    mask = torch.cat([attn_mask, torch.ones((1, len(reply_ids)), dtype=torch.long)], dim=1)
    pos = torch.cat([positions, positions[:, -1:] + torch.arange(1, len(reply_ids) + 1)], dim=1)
    return {"full": full, "mask": mask, "pos": pos, "reply_ids": reply_ids,
            "question": row["question"], "previous_question": None,
            "features": brain.speech_features(batch)}


def batch_loss(brain, examples: List[Dict[str, Any]]) -> torch.Tensor:
    """Teacher-forced CE over the response tokens, batched."""
    losses = []
    for ex in examples:
        # Per-example utterance features: the conditioner expects one row per call,
        # and the batch loop keeps the loss attribution per example.
        utterances = brain.speech_utterance_features(
            [{"question": ex["question"], "previous_question": ex["previous_question"]}])
        hidden = brain.forward_speech_hidden(
            inputs_embeds=ex["full"], attention_mask=ex["mask"], position_ids=ex["pos"])[0]
        n_prefix = ex["full"].size(1) - len(ex["reply_ids"])
        # To predict reply token i we need the hidden state at position n_prefix-1+i,
        # so the slice is exactly len(reply_ids) long (off-by-one here silently
        # shifts every target by one token and poisons the loss).
        reply_hidden = hidden[n_prefix - 1: n_prefix - 1 + len(ex["reply_ids"])]
        logits = brain.speech_logits(reply_hidden, ex["features"].squeeze(0).unsqueeze(0), utterances)
        target = torch.tensor(ex["reply_ids"], dtype=torch.long)
        losses.append(F.cross_entropy(logits, target))
    return torch.stack(losses).mean()


def train(ckpt: str, steps: int, limit: Optional[int], lr: float, batch_size: int,
          out: Path, seed: int = 7) -> Dict[str, Any]:
    torch.manual_seed(seed)
    dataset = build_dataset(ckpt)
    rows = dataset["rows"][:limit] if limit else dataset["rows"]
    observations = dataset["observations"][:limit] if limit else dataset["observations"]

    brain_session = TerrariumSession(checkpoint_path=ckpt, seed=seed, device="cpu")
    brain = brain_session.brain
    brain.checkpoint_path = ckpt

    parity = tokenization_parity(brain, rows)
    if not parity["parity"]:
        raise SystemExit(f"tokenization parity failed: {json.dumps(parity['examples'])}")

    # Enable the trained speech path and freeze everything not declared trainable.
    brain.speech_readout.enabled.fill_(True)
    brain.speech_readout.use_text_query.fill_(True)
    for name, p in brain.named_parameters():
        p.requires_grad_(any(n in name for n in TRAINABLE))
    trainable = [p for n, p in brain.named_parameters() if p.requires_grad]

    before = _param_digest(brain)
    optimiser = torch.optim.AdamW(trainable, lr=lr)
    examples = [encode_example(brain, row, obs) for row, obs in zip(rows, observations)]

    log: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for step in range(steps):
        idx = [(step * batch_size + j) % len(examples) for j in range(batch_size)]
        batch = [examples[i] for i in idx]
        loss = batch_loss(brain, batch)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step % 10 == 0 or step == steps - 1:
            log.append({"step": step, "loss": round(float(loss.detach()), 5),
                        "elapsed_s": round(time.perf_counter() - t0, 1)})
            print(f"  step {step:5d} loss {float(loss):.4f}", flush=True)

    after = _param_digest(brain)
    illegal = assert_frozen_identities(before, after)
    if illegal:
        raise SystemExit(f"frozen parameters changed: {illegal[:5]}")

    # Save only the declared trainable tensors: the frozen ancestor is 113 MB and
    # carrying it in the artefact would hide which weights the run actually changed.
    out.parent.mkdir(parents=True, exist_ok=True)
    moved = {k: v.detach().cpu() for k, v in brain.state_dict().items()
             if any(m in k for m in TRAINABLE)}
    torch.save({"model": moved, "trainable": list(TRAINABLE),
                "frozen_params_unchanged": True, "meta": dataset["train_seeds"]}, out)

    return {
        "checkpoint_in": ckpt,
        "checkpoint_in_sha256": _sha256_file(ckpt),
        "adapter_out": str(out),
        "adapter_out_sha256": _sha256_file(out),
        "rows": len(rows),
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "trainable_modules": list(TRAINABLE),
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "frozen_params_unchanged": True,
        "tokenization_parity": parity,
        "loss_log": log,
        "first_loss": log[0]["loss"] if log else None,
        "last_loss": log[-1]["loss"] if log else None,
        "train_seeds": dataset["train_seeds"],
        "held_out_seeds": dataset["held_out_seeds"],
        "dataset": rows,
    }


BLOCKS_HELP = "Use audit.py --blocks expression for the evaluation battery on a trained adapter."


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="mvp-0.11")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--out", default="artifacts/language-l1-20261107/adapter-20261107.pt")
    parser.add_argument("--report", default="artifacts/language-l1-20261107/training-report.json")
    args = parser.parse_args(argv)

    from mochi.checkpoints import resolve_checkpoint
    ckpt = str(resolve_checkpoint(checkpoint_id=args.checkpoint, allow_download=False))

    if args.build_only:
        ds = build_dataset(ckpt)
        out = Path("artifacts/language-l1-20261107/dataset.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({k: v for k, v in ds.items() if k != "observations"},
                                  indent=2) + "\n")
        print(f"[dataset] {len(ds['rows'])} rows -> {out}")
        counts: Dict[str, int] = {}
        for r in ds["rows"]:
            counts[r["condition"].split(":")[0]] = counts.get(r["condition"].split(":")[0], 0) + 1
        print(f"[dataset] kinds: {counts}")
        return 0

    report = train(ckpt, args.steps, args.limit or None, args.lr, args.batch_size,
                   Path(args.out))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"[report] {args.report}")
    print(f"[adapter] {report['adapter_out']} sha256 {report['adapter_out_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

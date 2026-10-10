"""Train a speech query and optional small body readout on three state words.

This is supervised vocabulary for three physiological states, not a claim of
conversation or emergent language understanding. No runtime text chooses a
response; inference uses the usual numerical prefix and frozen ancestral LM.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from mochi.checkpoints import sha256_file
from mochi.core.physiology import BodyState
from mochi.grounding.dataset import ProceduralDatasetGenerator
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def make_samples(session, seeds):
    samples = []
    for seed in seeds:
        rng = random.Random(seed)
        for state in ("Hungry.", "Sleepy.", "Play."):
            for words in ("hello", "how are you?"):
                session.reset_world(seed)
                session.habitat.body_state = BodyState(
                    energy=rng.uniform(0.05, 1.0),
                    hunger=rng.uniform(0.35, 1.0) if state == "Hungry." else (rng.random() if state == "Sleepy." else rng.uniform(0.0, 0.34)),
                    fatigue=rng.uniform(0.85, 1.0) if state == "Sleepy." else rng.uniform(0.0, 0.84),
                    curiosity=rng.random(),
                )
                session.habitat.move_entity("blue_star", rng.uniform(5, 9), 12.2)
                for turns in (0, 1, 3):
                    history = "".join(f"Caretaker: hello\nMochi: {rng.choice(('Hungry.', 'Sleepy.', 'Play.'))}\n"
                                      for _ in range(turns))
                    # Gold prior utterances are synthetic speech supervision,
                    # separate from self-generated physical outcome memories.
                    samples.append({"seed": seed, "observation": deepcopy(session.habitat.get_observation()),
                                    "text": history + f"Caretaker: {words}\nMochi:", "target": state})
    return samples


def hidden_targets(brain, samples):
    batch = brain.encoder.encode([s["observation"] for s in samples])
    texts = [s["text_ids"] if "text_ids" in s else brain.tokenizer.encode(s["text"], add_special_tokens=False)
             for s in samples]
    targets = [brain.tokenizer.encode(s["target"], add_special_tokens=False)
               + [brain.tokenizer.eos_token_id] for s in samples]
    text_width, target_width = max(map(len, texts)), max(map(len, targets))
    pad = brain.tokenizer.eos_token_id
    text_ids = torch.tensor([[pad] * (text_width - len(t)) + t for t in texts])
    text_mask = torch.tensor([[0] * (text_width - len(t)) + [1] * len(t) for t in texts])
    gold = torch.tensor([t + [pad] * (target_width - len(t)) for t in targets])
    gold_mask = torch.tensor([[1] * len(t) + [0] * (target_width - len(t)) for t in targets])
    memory_embeds, memory_mask = brain.memory_projector.project_engrams(
        [s.get("memories", []) for s in samples], max_memories=brain.max_retrieved_memories,
        device=brain.device,
    )
    prefix, mask, positions = brain.build_prefix_inputs(
        batch, text_ids, text_mask, memory_embeds=memory_embeds,
        memory_mask=memory_mask, query_type="speech",
    )
    full = torch.cat([prefix, brain.model.get_input_embeddings()(gold[:, :-1])], dim=1)
    attention = torch.cat([mask, gold_mask[:, :-1]], dim=1)
    full_positions = torch.cat([positions, positions[:, -1:] + torch.arange(1, target_width)], dim=1)
    hidden = brain.forward_speech_hidden(inputs_embeds=full, attention_mask=attention,
                                         position_ids=full_positions)
    labels = gold.masked_fill(gold_mask == 0, -100)
    return hidden[:, prefix.size(1) - 1:], labels


def loss(brain, samples):
    hidden, labels = hidden_targets(brain, samples)
    if bool(brain.speech_readout.enabled):
        features = brain.speech_features(brain.encoder.encode([s['observation'] for s in samples]))
        utterances = brain.speech_utterance_features(samples)
        logits = brain.speech_logits(hidden, features, utterances)
    else:
        # Score only the query and answer positions; prefix logits have no labels.
        logits = brain.model.get_output_embeddings()(hidden)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def boundary_samples(session):
    """Cross both drive thresholds without correlating energy or curiosity."""
    samples = []
    for index, (energy, hunger, fatigue, curiosity) in enumerate(product(
        (.2, .5, .8), (.1, .34, .36, .8, .98), (.1, .83, .849, .851, .9, .99), (.05, .5, .95),
    )):
        seed = 3100 + index
        session.reset_world(seed)
        session.habitat.body_state = BodyState(energy=energy, hunger=hunger, fatigue=fatigue, curiosity=curiosity)
        target = "Sleepy." if fatigue >= .85 else "Hungry." if hunger >= .35 else "Play."
        for words in ("hello", "how are you?"):
            for history in ("", "Caretaker: hello\nMochi: Hungry.\nCaretaker: hello\nMochi: Play.\nCaretaker: hello\nMochi: Sleepy.\n"):
                samples.append({"seed": seed, "observation": deepcopy(session.habitat.get_observation()),
                                "text": history + f"Caretaker: {words}\nMochi:", "target": target})
    return samples


def evaluate(brain, samples):
    rows = []
    for sample in samples:
        brain.reset(seed=sample["seed"])
        brain.context.append_text(sample["text"], brain.tokenizer)
        generated = brain.generate_grounded_speech(sample["observation"], temperature=0, max_new_tokens=8,
                                                   explicit_memories=sample.get("memories", []))
        rows.append({"seed": sample["seed"], "body": sample["observation"].body_state.to_dict(),
                     "text": sample["text"], "target": sample["target"], "generated": generated,
                     "correct": generated.lower() == sample["target"].lower()})
    return rows


def combine_speech_checkpoint(motor_path, voice_path, output_path):
    """Copy only speech weights; keep every motor/prefix tensor unchanged."""
    motor = torch.load(motor_path, map_location="cpu", weights_only=True)
    voice = torch.load(voice_path, map_location="cpu", weights_only=True)
    for key in ("ancestor_model_name", "ancestor_hash", "ancestor_revision"):
        if motor[key] != voice[key]:
            raise ValueError(f"Speech/motor ancestor mismatch: {key}")
    for key in ("speech_query_embed", "speech_body_query"):
        motor[key] = voice[key]
    if "speech_start_head" in voice:
        motor["speech_start_head"] = voice["speech_start_head"]
    motor["bridge_parameter_count"] = sum(
        tensor.numel()
        for value in motor.values()
        for tensor in (value.values() if isinstance(value, dict) else (value,))
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
    )
    motor["metadata"] = {**motor.get("metadata", {}),
                         "motor_component_sha256": sha256_file(motor_path),
                         "speech_component_sha256": sha256_file(voice_path),
                         "speech_training": voice.get("metadata", {}).get("speech_training"),
                         "world_dynamics": "terrarium-layered"}
    torch.save(motor, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-initializer", type=Path,
                        help="Continue a previous speech query while retaining this base checkpoint's motor weights")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--body-query", action="store_true", help="Also train the speech-only body readout")
    parser.add_argument("--train-seed-count", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--care-rollouts", type=Path, help="Include actual caretaker contexts and retrieved outcome memories")
    parser.add_argument("--boundary-grid", action="store_true", help="Add independent hunger/fatigue threshold combinations")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261010)
    train_seeds, test_seeds = list(range(3000, 3000 + args.train_seed_count)), list(range(9301, 9307))
    write_json(args.output / "plan.json", {
        "base_checkpoint": str(args.base_checkpoint), "base_sha256": sha256_file(args.base_checkpoint),
        "train_seeds": train_seeds, "test_seeds": test_seeds, "epochs": args.epochs,
        "trainable": "speech_query_embed + speech_body_query" if args.body_query else "speech_query_embed only",
        "lr": args.learning_rate, "batch_size": 12,
        "acceptance": "exact generated state word >= 90% overall and in each of three body classes",
        "scope": "supervised three-state vocabulary; no conversational claim",
        "evaluation_role": "development; reserve seeds 9701..9706 for final speech validation",
        "query_initializer": str(args.query_initializer) if args.query_initializer else None,
        "query_initializer_sha256": sha256_file(args.query_initializer) if args.query_initializer else None,
        "care_rollouts_sha256": sha256_file(args.care_rollouts) if args.care_rollouts else None,
        "boundary_grid": args.boundary_grid,
        "boundary_seeds": list(range(3100, 3370)) if args.boundary_grid else [],
    })
    (args.output / "source_snapshot.py").write_text(Path(__file__).read_text())
    session = TerrariumSession(checkpoint_path=args.base_checkpoint,
                               habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    if args.query_initializer:
        query = torch.load(args.query_initializer, map_location="cpu", weights_only=True)["speech_query_embed"]
        assert query.shape == brain.speech_query_embed.shape and torch.isfinite(query).all()
        with torch.no_grad():
            brain.speech_query_embed.copy_(query)
    for param in brain.parameters():
        param.requires_grad_(False)
    brain.speech_query_embed.requires_grad_(True)
    if args.body_query:
        brain.speech_body_query.requires_grad_(True)
    snapshots = {name: param.detach().clone() for name, param in brain.named_parameters()
                 if name != "speech_query_embed" and not (args.body_query and name.startswith("speech_body_query."))}
    plain_loss = language_loss(brain)
    train = make_samples(session, train_seeds)
    if args.boundary_grid:
        train += boundary_samples(session)
    if args.care_rollouts:
        rollouts = ProceduralDatasetGenerator.load_jsonl(args.care_rollouts)
        for sample in rollouts[::max(1, len(rollouts) // 300)]:
            body = sample.observation.body_state
            target = "Sleepy." if body.fatigue >= .85 else "Hungry." if body.hunger >= .35 else "Play."
            text = (sample.dialogue_text or "") + "Caretaker: hello\nMochi:"
            # Apply the same token cap as the live dialogue context.
            tokens = brain.tokenizer.encode(text, add_special_tokens=False)[-brain.context.max_tokens:]
            text = brain.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
            train.append({"seed": sample.world_seed, "observation": sample.observation,
                          "memories": sample.retrieved_memories, "text": text, "target": target})
    test = make_samples(session, test_seeds)
    baseline = evaluate(brain, test)
    write_json(args.output / "baseline.json", baseline)
    print("Baseline state-word accuracy:", sum(r["correct"] for r in baseline) / len(baseline), flush=True)
    params = [brain.speech_query_embed] + (list(brain.speech_body_query.parameters()) if args.body_query else [])
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    history = []
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(20261010 + epoch).shuffle(order)
        losses = []
        for start in range(0, len(order), 12):
            batch = [train[i] for i in order[start:start + 12]]
            optimizer.zero_grad()
            value = loss(brain, batch)
            assert torch.isfinite(value)
            value.backward()
            optimizer.step()
            losses.append(value.item())
        history.append(sum(losses) / len(losses))
        print(f"Epoch {epoch + 1}: loss {history[-1]:.4f}", flush=True)
    for name, param in brain.named_parameters():
        if name in snapshots:
            assert torch.equal(param, snapshots[name]), name
    assert language_loss(brain) == plain_loss
    rows = evaluate(brain, test)
    write_json(args.output / "candidate-speech.json", rows)
    per_state = {state: sum(r["correct"] for r in rows if r["target"] == state)
                 / sum(r["target"] == state for r in rows) for state in ("Hungry.", "Sleepy.", "Play.")}
    passed = all(value >= 0.90 for value in per_state.values())
    brain.save_bridge_checkpoint(args.output / "candidate.pt", extra_meta={
        "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
        "speech_training": {"objective": "next-token cross entropy",
                            "trainable": "speech_query_embed + speech_body_query" if args.body_query else "speech_query_embed",
                            "epochs": args.epochs, "train_samples": len(train), "vocabulary": list(per_state)},
        "query_initializer_sha256": sha256_file(args.query_initializer) if args.query_initializer else None,
    })
    write_json(args.output / "results.json", {
        "per_state_accuracy": per_state, "speech_gate_passed": passed, "history": history,
        "all_non_speech_parameters_bit_identical": True, "plain_language_loss": plain_loss,
        "checkpoint_sha256": sha256_file(args.output / "candidate.pt"),
    })
    print("Speech results:", per_state, "passed:", passed, flush=True)


if __name__ == "__main__":
    main()

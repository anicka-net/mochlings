"""Supervise a tiny body-to-first-token readout; keep the LM and motor frozen."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_repair import language_loss, write_json
from mochi.experiments.terrarium_speech_query import boundary_samples, evaluate, make_samples
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


@torch.no_grad()
def cache_first_logits(brain, samples, starts):
    cached = []
    for start in range(0, len(samples), 12):
        chunk = samples[start:start + 12]
        batch = brain.encoder.encode([s['observation'] for s in chunk])
        texts = [brain.tokenizer.encode(s['text'], add_special_tokens=False) for s in chunk]
        width = max(map(len, texts))
        ids = torch.tensor([[brain.tokenizer.eos_token_id] * (width - len(t)) + t for t in texts])
        mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for t in texts])
        prefix, attention, positions = brain.build_prefix_inputs(batch, ids, mask, query_type='speech')
        hidden = brain.model.base_model(inputs_embeds=prefix, attention_mask=attention,
                                       position_ids=positions).last_hidden_state[:, -1]
        logits = brain.model.get_output_embeddings()(hidden)
        chosen = logits[:, starts]
        logits[:, starts] = -float('inf')
        # All other vocabulary tokens stay frozen. Their logsumexp is one
        # competing class, exactly preserving first-token cross entropy.
        cached.append(torch.cat([chosen, logits.logsumexp(dim=-1, keepdim=True)], dim=-1))
    return torch.cat(cached)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--body-classifier', action='store_true', help='Constrain the first token to the supervised vocabulary')
    parser.add_argument('--classifier-initializer', type=Path, help='Reuse an independently trained body classifier')
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(20261010)
    vocabulary = ['Hungry.', 'Sleepy.', 'Play.']
    write_json(args.output/'plan.json', {
        'base_sha256': sha256_file(args.base_checkpoint), 'train_seeds': list(range(3000, 3048)),
        'boundary_seeds': list(range(3100, 3370)), 'development_seed_sets': [list(range(9301, 9307)), list(range(9401, 9407))],
        'trainable': 'speech_start_head only, 131 parameters', 'steps': args.steps, 'learning_rate': .01,
        'body_classifier': args.body_classifier,
        'classifier_initializer_sha256': sha256_file(args.classifier_initializer) if args.classifier_initializer else None,
        'batch': 'full cached training set', 'vocabulary': vocabulary,
        'scope': 'supervised body-state vocal readout; no conversational or emergent language claim',
        'criteria': 'exact generated word >=90% in each class on each development set',
        'source_sha256': sha256_file(Path(__file__)), 'brain_source_sha256': sha256_file(Path('mochi/brain/causal.py')),
    })
    (args.output/'source_snapshot.py').write_text(Path(__file__).read_text())
    session = TerrariumSession(checkpoint_path=args.base_checkpoint,
                               habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    if args.classifier_initializer:
        weights = torch.load(args.classifier_initializer, weights_only=True)
        expected = brain.speech_start_head.state_dict()
        keys = {'0.weight', '0.bias', '2.weight', '2.bias'}
        if set(weights) != keys or any(not isinstance(weights[k], torch.Tensor) or weights[k].shape != expected[k].shape
                                      or weights[k].dtype != expected[k].dtype or not torch.isfinite(weights[k]).all() for k in keys):
            raise ValueError('Incompatible body classifier')
        brain.speech_start_head.load_state_dict({**expected, **weights})
    starts = [brain.tokenizer.encode(word, add_special_tokens=False)[0] for word in vocabulary]
    assert len(set(starts)) == 3
    for param in brain.parameters():
        param.requires_grad_(False)
    brain.speech_start_head.requires_grad_(True)
    snapshots = {name: param.detach().clone() for name, param in brain.named_parameters()
                 if not name.startswith('speech_start_head.')}
    plain = language_loss(brain)
    train = make_samples(session, range(3000, 3048)) + boundary_samples(session)
    bodies = brain.encoder.encode([s['observation'] for s in train]).body_vector
    labels = torch.tensor([vocabulary.index(s['target']) for s in train])
    cached = None if args.body_classifier else cache_first_logits(brain, train, starts)
    print('Cached examples:', len(train), 'start token IDs:', starts, flush=True)
    optimizer = torch.optim.AdamW(brain.speech_start_head.parameters(), lr=.01)
    history = []
    for step in range(args.steps):
        optimizer.zero_grad()
        logits = brain.speech_start_head(bodies) if args.body_classifier else torch.cat(
            [cached[:, :3] + brain.speech_start_head(bodies), cached[:, 3:]], dim=-1)
        value = F.cross_entropy(logits, labels)
        assert torch.isfinite(value)
        value.backward()
        optimizer.step()
        if (step + 1) % 500 == 0:
            history.append({'step': step + 1, 'loss': value.item(), 'first_token_accuracy': (logits.argmax(-1) == labels).float().mean().item()})
            print(history[-1], flush=True)
    brain.speech_start_head.token_ids.copy_(torch.tensor(starts))
    brain.speech_start_head.vocabulary_only.fill_(args.body_classifier)
    for name, param in brain.named_parameters():
        if name in snapshots:
            assert torch.equal(param, snapshots[name]), name
    assert language_loss(brain) == plain
    results = {}
    for seed in (9301, 9401):
        rows = evaluate(brain, make_samples(session, range(seed, seed + 6)))
        write_json(args.output/f'speech-{seed}.json', rows)
        results[str(seed)] = {word: sum(r['correct'] for r in rows if r['target'] == word)
                             / sum(r['target'] == word for r in rows) for word in vocabulary}
    brain.save_bridge_checkpoint(args.output/'candidate.pt', extra_meta={
        'base_checkpoint_sha256': sha256_file(args.base_checkpoint),
        'speech_training': {'objective': 'body-classification cross entropy' if args.body_classifier else 'first-token cross entropy',
                            'trainable': 'speech_start_head', 'train_samples': len(train), 'steps': args.steps,
                            'vocabulary': vocabulary, 'vocabulary_only': args.body_classifier,
                            'classifier_initializer_sha256': sha256_file(args.classifier_initializer) if args.classifier_initializer else None},
    })
    passed = all(rate >= .9 for per_class in results.values() for rate in per_class.values())
    write_json(args.output/'results.json', {
        'speech_rates': results, 'gate_passed': passed, 'history': history,
        'all_other_parameters_bit_identical': True, 'plain_language_loss': plain,
        'checkpoint_sha256': sha256_file(args.output/'candidate.pt'),
    })
    print('Speech:', results, 'passed:', passed, flush=True)


if __name__ == '__main__':
    main()

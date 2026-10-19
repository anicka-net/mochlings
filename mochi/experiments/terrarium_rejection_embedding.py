"""Adapt only the working-state consumption-rejection feature, on local CPU.

Every parameter and working-projector column unrelated to that status stays
exact. States without a consumption rejection retain identical neural logits.
"""

import argparse
from pathlib import Path
import random

import torch

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_repair import language_loss, regression_checks, write_json
from mochi.grounding.dataset import ProceduralDatasetGenerator
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--play-rollouts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=60)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(20261010)
    session = TerrariumSession(checkpoint_path=args.base_checkpoint,
                               habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    rows = ProceduralDatasetGenerator.load_jsonl(args.play_rollouts)
    play = [s for s in rows if s.teacher_reason == 'exploratory_push_after_consumption_rejection']
    controls = []
    sources = [Path('runs/terrarium-repair-20261009-v2/rollouts.jsonl'),
               Path('runs/terrarium-repair-20261010-v8-continuous/rollouts.jsonl')]
    for source in sources:
        controls += [s for s in ProceduralDatasetGenerator.load_jsonl(source)
                     if s.observation.working_state.last_outcome_status == ActionStatus.REJECTED_NOT_EDIBLE
                     and s.observation.body_state.hunger >= .35]
    if not play or not controls:
        raise RuntimeError('Both genuine post-taste play and hungry-rejection controls are required')
    for s in play:
        w = s.observation.working_state
        assert w.last_action == ActionVerb.EAT and w.last_outcome_status == ActionStatus.REJECTED_NOT_EDIBLE
        assert s.target_verb == ActionVerb.PUSH and s.observation.body_state.hunger < .35
        assert any(e.id == s.target_id and w.matches_target(e) and e.distance <= .25
                   for e in s.observation.perceived_entities)
    # Assert the encoded schema instead of assuming the status-column index.
    blank = torch.tensor(WorkingInteractionState().to_vector())
    rejected = torch.tensor(WorkingInteractionState(last_outcome_status=ActionStatus.REJECTED_NOT_EDIBLE).to_vector())
    indices = (rejected - blank).nonzero().flatten().tolist()
    assert indices == [14]
    write_json(args.output/'plan.json', {
        'base_sha256': sha256_file(args.base_checkpoint), 'source_sha256': sha256_file(Path(__file__)),
        'play_data_sha256': sha256_file(args.play_rollouts),
        'control_sources': {str(p): sha256_file(p) for p in sources},
        'training_seeds': sorted({s.world_seed for s in play + controls}),
        'play_cases': len(play), 'hungry_controls': len(controls),
        'trainable': 'working_projector.proj.weight[:,14] only; 512 effective parameters',
        'steps': args.steps, 'lr': .001, 'weight_decay': 0, 'batch': '8 play + 8 hungry controls, sampled with replacement',
        'scope': 'previous9601/9603 validation failures explicitly adapted into training; final9901/10001/10101 sets unused',
    })
    (args.output/'source_snapshot.py').write_text(Path(__file__).read_text())
    trainer = SensorimotorTrainer(brain, lr=.001, weight_decay=0)
    for param in trainer.trainable_params:
        param.requires_grad_(False)
    weight = brain.working_projector.proj.weight
    weight.requires_grad_(True)
    grad_mask = torch.zeros_like(weight)
    grad_mask[:, 14] = 1
    hook = weight.register_hook(lambda grad: grad * grad_mask)
    snapshots = {name: param.detach().clone() for name, param in brain.named_parameters()}
    plain = language_loss(brain)
    observation = session.habitat.get_observation()
    baseline = tuple(t.detach().clone() for t in brain.forward_prefix_and_text(brain.encoder.encode([observation])))
    rng = random.Random(20261010)
    history = []
    for step in range(args.steps):
        batch = rng.choices(play, k=8) + rng.choices(controls, k=8)
        metrics = trainer.train_step(batch)
        if (step + 1) % 10 == 0:
            history.append({'step': step + 1, **metrics})
            print(history[-1], flush=True)
    hook.remove()
    brain.eval()
    for name, param in brain.named_parameters():
        if name == 'working_projector.proj.weight':
            assert torch.equal(param[:, :14], snapshots[name][:, :14])
            assert torch.equal(param[:, 15:], snapshots[name][:, 15:])
        else:
            assert torch.equal(param, snapshots[name]), name
    assert trainer.verify_backbone_unchanged()
    assert language_loss(brain) == plain
    after = brain.forward_prefix_and_text(brain.encoder.encode([observation]))
    assert all(torch.equal(a, b) for a, b in zip(baseline, after))
    brain.save_bridge_checkpoint(args.output/'candidate.pt', extra_meta={
        'base_checkpoint_sha256': sha256_file(args.base_checkpoint),
        'training': 'consumption-rejection working-state column only', 'steps': args.steps,
        'effective_parameters': 512, 'training_seeds': sorted({s.world_seed for s in play + controls}),
    })
    checks = regression_checks(brain, args.output)
    write_json(args.output/'results.json', {
        'history': history, 'checks': checks, 'checkpoint_sha256': sha256_file(args.output/'candidate.pt'),
        'all_other_parameters_and_columns_exact': True, 'nonrejection_logits_and_plain_language_exact': True,
    })


if __name__ == '__main__':
    main()

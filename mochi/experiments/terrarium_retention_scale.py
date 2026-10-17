"""One mean-versus-sum retention-loss control with unchanged acceptance gates."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_retention_precision as trial

PLAN = Path('research/tasks/retention-scale-plan-20261017.json')
ROOT = Path('runs/retention-scale-20261017')


def main():
    p = json.loads(PLAN.read_text())
    for name, digest in p['scale_input_sha256'].items():
        assert sha256_file(Path(name)) == digest, name
    mask = torch.load(Path(p['reuse_root'])/'decision-constraints.pt',
                      map_location='cpu', weights_only=True)['protected']
    assert int(mask.sum()) == p['penalty_normalizer'] == 75122
    assert p['penalties']['retained'] == p['mean_penalty_weight']/p['penalty_normalizer']
    with patch.object(trial, 'PLAN', PLAN), patch.object(trial, 'ROOT', ROOT):
        trial.main()


if __name__ == '__main__':
    main()

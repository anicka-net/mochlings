"""Prospective four-thread repeat of the stopped two-thread no-update preflight."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from mochi.checkpoints import sha256_file
from mochi.experiments import terrarium_live_attention_preflight as base

PLAN = Path('research/tasks/live-attention-threads4-20261015.json')
ROOT = Path('runs/live-attention-threads4-20261015')


def main():
    p = json.loads(PLAN.read_text())
    assert sha256_file(Path(__file__)) == p['thread_repeat_source_sha256']
    original = torch.set_num_threads
    with patch.object(base, 'PLAN', PLAN), patch.object(base, 'ROOT', ROOT), \
         patch.object(torch, 'set_num_threads', side_effect=lambda _: original(4)):
        base.main()


if __name__ == '__main__':
    main()

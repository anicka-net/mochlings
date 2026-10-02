"""CLI dispatcher for mochi.grounding."""

import sys
from mochi.grounding.cli import (
    dataset_main,
    inspect_dataset_main,
    train_main,
    eval_main,
    compare_main,
    closed_loop_main,
)

COMMANDS = {
    "dataset": dataset_main,
    "inspect": inspect_dataset_main,
    "train": train_main,
    "eval": eval_main,
    "compare": compare_main,
    "closed-loop": closed_loop_main,
}

def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python3 -m mochi.grounding <command> [args]")
        print(f"Available commands: {list(COMMANDS.keys())}")
        sys.exit(1)

    cmd = sys.argv.pop(1)
    COMMANDS[cmd]()

if __name__ == '__main__':
    main()

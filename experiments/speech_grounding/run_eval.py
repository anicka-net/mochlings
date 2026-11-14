"""CLI runner for the frozen speech grounding evaluation suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from mochi.checkpoints import resolve_checkpoint
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population_session import PopulationSession

from experiments.speech_grounding.battery import ACCEPTANCE_GATES, run_battery


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate speech grounding on Experiments A-E.")
    parser.add_argument("--arm", choices=("ancestor", "baseline", "candidate"), required=True)
    parser.add_argument("--split", choices=("dev", "held_out"), default="held_out")
    parser.add_argument("--checkpoint", default="mvp-0.11")
    parser.add_argument("--speech-adapter", default="none")
    parser.add_argument("--motor-adapter", default="mochi/adapters/motor_foraging_v1.pt")
    parser.add_argument("--out-dir", default="artifacts/speech_grounding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-sampling", action="store_true")
    parser.add_argument("--max-cues", type=int, default=None)
    args = parser.parse_args()

    ckpt = resolve_checkpoint(checkpoint_id=args.checkpoint, allow_download=False)
    sp: Optional[str] = None if args.speech_adapter in ("none", "", None) else args.speech_adapter
    mp: Optional[str] = None if args.motor_adapter in ("none", "", None) else args.motor_adapter

    session = PopulationSession(
        checkpoint_path=ckpt,
        seed=args.seed,
        count=2,
        family_demo=True,
        care_profile="cozy-v2",
        motor_adapter_path=mp,
        speech_adapter_path=sp,
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run_battery(
        session,
        split=args.split,
        include_sampling=args.include_sampling,
        max_cues=args.max_cues,
    )

    jsonl_path = out_dir / f"{args.arm}_{args.split}_transcripts.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in result["records"]:
            fh.write(json.dumps(rec) + "\n")

    summary = {
        "arm": args.arm,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "speech_adapter": sp,
        "metrics": result["metrics"],
        "gates": result["gates"],
        "all_gates_passed": result["all_gates_passed"],
        "boundary_sweep": result["boundary_sweep"],
        "transcripts_path": str(jsonl_path),
    }
    summary_path = out_dir / f"{args.arm}_{args.split}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"=== {args.arm} ({args.split}) | all_gates_passed={result['all_gates_passed']} ===")
    for k, v in result["metrics"].items():
        gate_info = ""
        if k in result["gates"]:
            op, thr = ACCEPTANCE_GATES.get(k, (">=", 0.75))
            status = "PASS" if result["gates"][k] else "FAIL"
            gate_info = f"  [{status} {op} {thr}]"
        print(f"  {k:40s} = {v}{gate_info}")
    print(f"Summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

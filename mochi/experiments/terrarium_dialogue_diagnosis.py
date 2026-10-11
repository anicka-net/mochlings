"""Development-only matched replay; authored gold history is an oracle control."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from mochi.experiments.terrarium_dialogue import equivalent
from mochi.experiments.terrarium_dialogue_audit import compare_rows, replay_turn, validate_inputs
from mochi.memory.engram import Engram
from mochi.perception.observation import Observation
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if output.exists():
        raise ValueError("Output already exists; preserve previous evidence")
    for name in ("checkpoint", "fixture", "archive"):
        actual = hashlib.sha256(Path(plan[name]).read_bytes()).hexdigest()
        if actual != plan[name + "_sha256"]:
            raise ValueError(f"{name} SHA mismatch")
    episodes = json.loads(Path(plan["fixture"]).read_text())
    archive = json.loads(Path(plan["archive"]).read_text())
    if plan["seeds"] != list(range(21000, 21048)) or len(episodes) != 48:
        raise ValueError("This protocol permits only the declared development set")
    validate_inputs(episodes, archive, plan["seeds"])
    if plan["generation"] != {"temperature": 0, "max_new_tokens": 16, "threads": 2}:
        raise ValueError("Generation settings differ from frozen protocol")
    arms = ["generated_history", "gold_history", "familiar_question", "gold_history_familiar_question"]
    if plan["arms"] != arms:
        raise ValueError("Arms differ from frozen protocol")
    torch.set_num_threads(2)
    session = TerrariumSession(checkpoint_path=Path(plan["checkpoint"]),
        habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    brain.eval()
    archived = {ep["seed"]: ep for ep in archive}
    output.mkdir(parents=True)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    all_rows = {}
    with torch.no_grad():
        for arm in arms:
            rows = []
            for ep in episodes:
                baseline_replies = []
                for i, turn in enumerate(ep["turns"]):
                    if arm == "generated_history":
                        prior = baseline_replies
                    elif arm.startswith("gold_history"):
                        prior = [t["target"] for t in ep["turns"][:i]]
                    else:
                        prior = [t["generated"] for t in archived[ep["seed"]]["turns"][:i]]
                    question = plan["question_substitutions"][turn["kind"]] if "familiar_question" in arm else None
                    result = replay_turn(brain, ep, i, prior, question,
                        observation_decode=Observation.from_dict, memory_decode=Engram.from_dict)._asdict()
                    row = {**result, "arm": arm, "seed": ep["seed"], "turn_index": i,
                        "kind": turn["kind"], "original_question": turn["question"],
                        "target": turn["target"], "correct": equivalent(result["generated"], turn["target"])}
                    rows.append(row)
                    if arm == "generated_history":
                        old = archived[ep["seed"]]["turns"][i]
                        if result["generated"] != old["generated"] or row["correct"] != old["correct"]:
                            (output / "baseline-mismatch.json").write_text(json.dumps({"row": row, "archived": old}, indent=2) + "\n")
                            raise RuntimeError("Historical baseline did not reproduce; stop interventions")
                        baseline_replies.append(result["generated"])
                print(arm, ep["seed"], flush=True)
            all_rows[arm] = rows
            (output / (arm + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
    baseline = all_rows[arms[0]]
    summaries = {arm: compare_rows(rows, baseline) for arm, rows in all_rows.items()}
    summaries["familiar_vs_gold"] = compare_rows(all_rows[arms[3]], all_rows[arms[1]])
    summaries["gold_vs_familiar"] = compare_rows(all_rows[arms[3]], all_rows[arms[2]])
    grouped = {}
    for arm, rows in all_rows.items():
        grouped[arm] = sum(all(r["correct"] for r in rows if r["seed"] == seed) for seed in plan["seeds"])
    payload = {"summaries": summaries, "all_five_correct_groups": grouped,
        "baseline_archive_exact": True,
        "conditional_groups_are_not_episode_acceptance": True,
        "reserved_evaluated": False, "limitations": plan["limitations"]}
    (output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)


if __name__ == "__main__":
    main()

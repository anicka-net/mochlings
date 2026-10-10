"""Local CPU bridge repair using the real paused terrarium stepping path.

World construction/scoring may know food identities; supervision receives only
observations and the same experienced memories available to the acting brain.
Run artifacts are isolated from the published checkpoint and benchmark files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch

from mochi.checkpoints import CHECKPOINT_CATALOG, sha256_file
from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.evaluation.language_sanity import conditional_target_loss, load_prompts_dataset
from mochi.experiments.mvp011_pipeline import evaluate_mvp011_caretaker_language
from mochi.experiments.mvp07b_pipeline import run_canonical_acceptance_trace
from mochi.grounding.caretaker_curriculum import CaretakerCurriculumGenerator
from mochi.grounding.dataset import GroundingSample, ProceduralDatasetGenerator
from mochi.grounding.evaluation import GroundingEvaluator
from mochi.grounding.rollout import BoundaryStateGenerator
from mochi.grounding.social_curriculum import SocialLanguageCurriculumGenerator
from mochi.grounding.teacher import InformationLimitedTeacher
from mochi.grounding.trainer import SensorimotorTrainer
from mochi.memory.engram import build_retrieval_key
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession

BASE = Path("checkpoints/grounding/childes_mvp011_bridge.pt")
TRAIN_SEEDS = list(range(2000, 2016))
EVAL_SEEDS = list(range(9001, 9007))
FINAL_SEEDS = list(range(9601, 9607))
STEPS = 20


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


@contextmanager
def capture_decisions(session, collect=None, teacher_control=False, interactions=False):
    habitat, brain = session.habitat, session.brain
    teacher = InformationLimitedTeacher()
    original_decide = brain.decide
    decisions = []

    def decide(observation):
        memories = [m for m, _ in session.memory_bank.retrieve(
            build_retrieval_key(observation), top_k=brain.max_retrieved_memories,
            min_similarity=brain.memory_min_similarity,
            current_tick=observation.tick, reinforce=False,
        )]
        label, reason = teacher.decide(observation, memories)
        if interactions and label.verb != ActionVerb.WAIT and observation.body_state.hunger < 0.35:
            working = observation.working_state
            # A consumption rejection establishes no nutritional usefulness,
            # not immovability. Explore another physical affordance using only
            # the visible cue and this experienced outcome.
            tasted = (working.last_action == ActionVerb.EAT
                      and working.last_outcome_status == ActionStatus.REJECTED_NOT_EDIBLE)
            target = next((e for e in sorted(observation.perceived_entities, key=lambda e: e.distance)
                           if tasted and working.matches_target(e) and e.distance <= teacher.contact_threshold), None)
            if target is None and label.verb == ActionVerb.LOOK:
                target = next(e for e in observation.perceived_entities if e.id == label.target_id)
            tasted = tasted and target is not None and working.matches_target(target)
            inspected = (working.recently_inspected and working.last_action == ActionVerb.LOOK
                         and target is not None and working.matches_target(target) and working.ticks_since_action <= 2)
            push_failed = target is not None and any(teacher._entity_matches_engram(target, m)
                              and m.content.action_verb.lower() == "push"
                              and m.content.outcome_delta.get("status") == "rejected_not_movable"
                              for m in memories)
            if target is not None and target.distance <= teacher.contact_threshold and (inspected or tasted) and not push_failed:
                label = Action(ActionVerb.PUSH, target.id)
                reason = {"reason": "exploratory_push_after_consumption_rejection" if tasted else "exploratory_push_after_inspection"}
        if collect is not None:
            slots = brain.encoder.encode([observation]).slot_to_entity_id[0]
            slot = 0 if label.target_id is None else slots.index(label.target_id) + 1
            collect.append(deepcopy(GroundingSample(
                sample_id=f"terrarium_{session.seed}_{habitat.tick}_{len(collect)}",
                curriculum_family="terrarium_caretaker_rollout", world_seed=session.seed,
                observation=observation, retrieved_memories=memories,
                target_verb=label.verb, target_slot=slot, target_id=label.target_id,
                teacher_reason=reason["reason"],
                dialogue_text=brain.tokenizer.decode(brain.context.token_ids, clean_up_tokenization_spaces=False)
                              if brain.context.token_ids else None,
            )))
        action = label if teacher_control else original_decide(observation)
        decisions.append(action.to_dict())
        return action

    with patch.object(brain, "decide", side_effect=decide):
        yield decisions


def trial(session, seed, distance, pointing, *, teacher_control=False,
          collect=None, recolor=False, words=None, interactions=False,
          reset=True, target_eid="red_berry"):
    if reset:
        session.reset_world(seed)
    session.set_paused(True)
    habitat, brain = session.habitat, session.brain
    # A developer fixture equivalent to a player dragging the initial circle.
    habitat.touch_mochling(False)
    x, y = (4.5 + distance, 12.2) if reset else (habitat.creature_pos.x + distance, habitat.creature_pos.y)
    habitat.begin_grab(target_eid)
    habitat.move_grabbed(target_eid, x, y)
    habitat.end_grab(target_eid, x, y)
    if recolor:
        # Random bijections preserve cue matches without fixing food to red.
        rng = random.Random(seed)
        colors, shapes = list(ColorType), list(ShapeType)
        rng.shuffle(colors)
        rng.shuffle(shapes)
        for entity in habitat.entities.values():
            entity.color = colors[list(ColorType).index(entity.color)]
            entity.shape = shapes[list(ShapeType).index(entity.shape)]
    if pointing:
        habitat.point_at(target_eid)
    utterance = session.handle_say(words) if words else None
    trace = []
    # Collection/teacher substitution is confined to this offline experiment.
    with capture_decisions(session, collect, teacher_control, interactions) as decisions:
        for tick in range(STEPS + 15 if interactions else STEPS):
            if interactions and tick == STEPS:
                habitat.point_at(None)
                habitat.move_entity("blue_star", habitat.creature_pos.x + 0.2, habitat.creature_pos.y)
            if interactions and tick == STEPS + 10:
                habitat.move_hand(habitat.creature_pos.x, habitat.creature_pos.y)
                habitat.touch_mochling(True)
            state = session.step(force_step=True)
            trace.append({
                "tick": state.tick, "action": decisions[-1],
                "status": state.mochling.action_status,
                "position": state.mochling.position, "body": state.mochling.body,
            })
    return {
        "seed": seed, "distance": distance, "pointing": pointing,
        "recolored": recolor, "controller": "teacher" if teacher_control else "learned",
        "words": words, "utterance": utterance,
        "toy_pushed": any(t["action"]["verb"] == "push" and t["action"]["target_id"] == "blue_star"
                          and t["status"] == "success" for t in trace[STEPS:STEPS + 10]),
        "touch_wait_rate": sum(t["action"]["verb"] == "wait" for t in trace[STEPS + 10:]) / 5
                           if interactions else None,
        "fed": any(t["action"]["verb"] == "eat"
                   and t["action"]["target_id"] == target_eid
                   and t["status"] == "success" for t in trace[:STEPS]),
        "counts": dict(Counter(t["action"]["verb"] for t in trace)),
        "final_body": trace[-1]["body"], "trace": trace,
    }


def evaluate_play(session, *, teacher_control=False, seeds=EVAL_SEEDS):
    return [trial(session, seed, distance, pointing,
                  teacher_control=teacher_control, recolor=recolor)
            for seed in seeds for distance in (1.0, 3.0)
            for pointing in (False, True) for recolor in (False, True)]


def evaluate_interactions(session, seeds):
    return [trial(session, seed, 1.0, True, words=words, interactions=True)
            for seed in seeds for words in (None, "hello", "look at the red circle")]


def interaction_failures(trials):
    metrics = {"feeding_rate": sum(t["fed"] for t in trials) / len(trials),
               "toy_push_rate": sum(t["toy_pushed"] for t in trials) / len(trials),
               "touch_wait_rate": sum(t["touch_wait_rate"] for t in trials) / len(trials)}
    failures = [name for name, threshold in (
        ("feeding_rate", 0.90), ("toy_push_rate", 0.80), ("touch_wait_rate", 0.90),
    ) if metrics[name] < threshold]
    return metrics, failures


def rates(trials):
    return {str(point): sum(t["fed"] for t in trials if t["pointing"] == point)
            / sum(t["pointing"] == point for t in trials) for point in (False, True)}


def language_loss(brain):
    # Keep raw per-item losses, so equality is not hidden by rounded reports.
    return [conditional_target_loss(brain.model, brain.tokenizer, item["prompt"], item["target"])
            for items in load_prompts_dataset().values() for item in items]


def regression_checks(brain, output):
    prior_bank = brain.memory_bank
    prior_context = list(brain.context.token_ids)
    brain.reset(seed=42)
    brain.attach_memory_bank(EngramMemoryBank(capacity=50))
    try:
        gen = ProceduralDatasetGenerator(seed=42)
        holdouts = {name: brain.evaluate(gen.load_jsonl(f"data/grounding/{name}.jsonl"))
                    for name in ("val", "test", "compositional_test", "counterfactual_test")}
        shortcuts = GroundingEvaluator(device="cpu").evaluate_shortcut_invariance(
            brain, gen.load_jsonl("data/grounding/test.jsonl"))
        caretaker = evaluate_mvp011_caretaker_language(brain, results_dir=output)
        acceptance = run_canonical_acceptance_trace(brain, results_dir=output, dynamics="mvp-0.11")
        return {"holdouts": holdouts, "shortcuts": shortcuts,
                "caretaker": caretaker, "acceptance": acceptance}
    finally:
        brain.attach_memory_bank(prior_bank)
        brain.context.token_ids[:] = prior_context


def promotion_failures(candidate_rates, checks):
    failures = []
    if candidate_rates["True"] < 0.90:
        failures.append("pointed feeding below 90%")
    if candidate_rates["False"] < 0.75:
        failures.append("unpointed feeding below 75%")
    if any(metric["action_acc"] < 0.94 for metric in checks["holdouts"].values()):
        failures.append("frozen benchmark regression below 94%")
    if not checks["caretaker"]["regression_thresholds_passed"]:
        failures.extend(checks["caretaker"]["regression_failures"])
    if checks["caretaker"]["touch_soothe_rate"] < 0.90:
        failures.append("touch soothe below 90%")
    if not checks["acceptance"]["gate_passed"]:
        failures.append("learned-memory acceptance gate failed")
    if any(checks["shortcuts"][name] != 1.0 for name in (
        "entity_shuffle_consistency", "id_scrambling_consistency", "hidden_affordance_invariance",
    )):
        failures.append("shortcut invariance failed")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-seed-count", type=int, help="Limit this round's declared training worlds")
    parser.add_argument("--rejection-play-repeats", type=int, default=1,
                        help="Weight genuine post-taste exploration labels; repeated rows are not independent evidence")
    parser.add_argument("--base-checkpoint", type=Path, default=BASE)
    parser.add_argument("--previous-rollouts", type=Path,
                        help="Rehearse prior locally collected failures during the next DAgger round")
    parser.add_argument("--interaction-round", action="store_true",
                        help="Train action and target heads on feeding, toy play, touch and actual dialogue context")
    parser.add_argument("--verb-only", action="store_true", help="Freeze target heads during an interaction round")
    parser.add_argument("--target-only", action="store_true", help="Freeze the verb head and query during an interaction round")
    parser.add_argument("--action-query", action="store_true", help="Also train the small action query during an interaction round")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--reuse-rollouts", action="store_true",
                        help="Use --previous-rollouts as this round's dataset without recollecting it")
    parser.add_argument("--repeated-care-round", action="store_true",
                        help="Collect three care cycles per seed without clearing memory or dialogue")
    parser.add_argument("--continuous-care-round", action="store_true",
                        help="Collect four-minute care episodes through the dialogue token cap")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Run regressions on an existing candidate without retraining or replaying saved trials")
    args = parser.parse_args()
    if args.reuse_rollouts and args.previous_rollouts is None:
        parser.error("--reuse-rollouts requires --previous-rollouts")
    if args.previous_rollouts and not args.previous_rollouts.is_file():
        parser.error("--previous-rollouts must name an existing JSONL file")
    if args.verb_only and not args.interaction_round:
        parser.error("--verb-only requires --interaction-round")
    if args.target_only and (not args.interaction_round or args.verb_only or args.action_query):
        parser.error("--target-only requires --interaction-round and excludes --verb-only/--action-query")
    if args.action_query and not args.interaction_round:
        parser.error("--action-query requires --interaction-round")
    lr = args.learning_rate if args.learning_rate is not None else (0.001 if args.interaction_round else 0.0003)
    head_modules = (["target_query_proj", "target_entity_proj"] if args.target_only else
                    ["verb_head"] if args.verb_only else ["verb_head", "target_query_proj", "target_entity_proj"])
    torch.set_num_threads(2)
    torch.manual_seed(20261009)
    if args.evaluate_only:
        session = TerrariumSession(checkpoint_path=args.output / "candidate.pt",
                                   habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
        checks = regression_checks(session.brain, args.output)
        baseline = json.loads((args.output / "baseline.json").read_text())
        candidate = json.loads((args.output / "candidate-play.json").read_text())
        result = {
            "baseline_rates": rates(baseline), "candidate_rates": rates(candidate),
            "checkpoint_sha256": sha256_file(args.output / "candidate.pt"),
            "ancestor_hash": session.brain.get_ancestor_hash(), **checks,
            "promotion_failures": promotion_failures(rates(candidate), checks),
        }
        if (args.output / "candidate-interactions.json").exists():
            metrics, failures = interaction_failures(json.loads((args.output / "candidate-interactions.json").read_text()))
            result["interactions"] = metrics
            result["promotion_failures"] += failures
        write_json(args.output / "results.json", result)
        print("Promotion failures:", result["promotion_failures"], flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source_snapshot.py").write_text(Path(__file__).read_text())
    train_seeds = TRAIN_SEEDS[::2] if args.previous_rollouts else TRAIN_SEEDS
    if args.train_seed_count is not None:
        if not 1 <= args.train_seed_count <= len(train_seeds):
            parser.error("--train-seed-count must be positive and within the training seed set")
        train_seeds = TRAIN_SEEDS[:args.train_seed_count]
    if args.rejection_play_repeats < 1:
        parser.error("--rejection-play-repeats must be positive")
    base_digest = sha256_file(args.base_checkpoint)
    if args.base_checkpoint == BASE:
        assert base_digest == CHECKPOINT_CATALOG["mvp-0.11"].expected_sha256
    write_json(args.output / "plan.json", {
        "base_sha256": base_digest, "train_seeds": train_seeds,
        "source_sha256": sha256_file(Path(__file__)),
        "runtime_sources": {name: sha256_file(Path(name)) for name in (
            "mochi/brain/causal.py", "mochi/grounding/teacher.py", "mochi/grounding/trainer.py",
            "mochi/brain/selection.py", "mochi/memory/engram.py",
            "mochi/terrarium/habitat.py", "mochi/terrarium/session.py",
        )},
        "previous_rollouts": str(args.previous_rollouts) if args.previous_rollouts else None,
        "previous_rollouts_sha256": sha256_file(args.previous_rollouts) if args.previous_rollouts else None,
        "evaluation_seeds": EVAL_SEEDS, "fresh_final_seeds": FINAL_SEEDS,
        "evaluation_role": "development after the first adaptive iteration",
        "steps_per_trial": STEPS,
        "epochs": args.epochs, "lr": lr,
        "trainable_modules": head_modules
                             if args.interaction_round else "sensorimotor_bridge",
        "interaction_round": args.interaction_round, "batch_size": 16,
        "action_query": args.action_query,
        "reuse_rollouts": args.reuse_rollouts,
        "repeated_care_round": args.repeated_care_round,
        "rejection_play_repeats": args.rejection_play_repeats,
        "continuous_care_round": args.continuous_care_round,
        "split": "world seeds disjoint; original and permuted shape/color cues",
        "promotion_gates": {
            "pointed_feeding_rate": 0.90, "unpointed_feeding_rate": 0.75,
            "offline_action_accuracy_minimum": 0.94,
            "caretaker_language": "existing regression gates plus touch >= 0.90",
            "ancestor": "exact tensors and text conditional loss unchanged",
            "interactions": "feeding >= 90%, toy push >= 80%, touch WAIT >= 90%",
        },
    })
    session = TerrariumSession(checkpoint_path=args.base_checkpoint,
                               habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    brain = session.brain
    initial_language_loss = language_loss(brain)
    baseline = evaluate_play(session)
    write_json(args.output / "baseline.json", baseline)
    print("Held-out baseline feeding:", rates(baseline), flush=True)
    teacher_trials = evaluate_play(session, teacher_control=True)
    write_json(args.output / "teacher.json", teacher_trials)
    print("Held-out teacher feeding:", rates(teacher_trials), flush=True)

    samples = ProceduralDatasetGenerator.load_jsonl(args.previous_rollouts) if args.reuse_rollouts else []
    if args.continuous_care_round:
        from mochi.experiments.terrarium_play_check import evaluate_continuous
        for seed in train_seeds[:2]:
            for teacher_control in (False, True):
                with capture_decisions(session, samples, teacher_control, interactions=True):
                    evaluate_continuous(session, [seed], ticks=600)
    if args.repeated_care_round:
        for seed in train_seeds[:4]:
            for teacher_control in (False, True):
                session.reset_world(seed)
                for cycle in range(3):
                    if cycle:
                        # Caretaker touch offers rest while appetite returns;
                        # physiology advances normally, with no drive edits.
                        for _ in range(25):
                            if session.habitat.body_state.hunger >= .40:
                                break
                            session.step(force_step=True)
                        h = session.habitat
                        eid = h.spawn_entity(kind="food", shape="circle", color="red",
                                             x=h.creature_pos.x + .6, y=h.creature_pos.y)
                    else:
                        eid = "red_berry"
                    trial(session, seed, .6, True, teacher_control=teacher_control,
                          collect=samples, words="hello", interactions=True,
                          reset=False, target_eid=eid)
    for seed in [] if args.reuse_rollouts or args.repeated_care_round or args.continuous_care_round else train_seeds:
        for pointing in (True,) if args.interaction_round else (False, True):
            for teacher_control in (False, True):
                for recolor in (False,) if args.interaction_round else ((False, True) if args.previous_rollouts else (True,)):
                    for words in (None, "hello", "look at the red circle") if args.interaction_round else (None,):
                        trial(session, seed, 1.0 if args.interaction_round or (seed // 2) % 2 == 0 else 3.0,
                              pointing, teacher_control=teacher_control, collect=samples, recolor=recolor,
                              words=words, interactions=args.interaction_round)
    with (args.output / "rollouts.jsonl").open("w") as output:
        for sample in samples:
            output.write(json.dumps(sample.to_dict()) + "\n")
    gen = ProceduralDatasetGenerator(seed=42)
    rehearsal = gen.load_jsonl("data/grounding/train.jsonl")
    rehearsal += BoundaryStateGenerator(seed=1042).generate_boundary_samples(200)
    rehearsal += SocialLanguageCurriculumGenerator(seed=42).generate_curriculum(
        num_push=120, num_language=300, num_composition=150)
    rehearsal += CaretakerCurriculumGenerator(seed=42).generate_curriculum(
        num_pointing=80, num_counterpoint_pairs=50, num_touch=50, num_hold=30, num_idle=60)
    train = rehearsal + samples
    post_taste = [sample for sample in samples if sample.teacher_reason == "exploratory_push_after_consumption_rejection"]
    for sample in post_taste:
        working = sample.observation.working_state
        assert working.last_action == ActionVerb.EAT and working.last_outcome_status == ActionStatus.REJECTED_NOT_EDIBLE
        assert any(e.id == sample.target_id and working.matches_target(e) and e.distance <= .25
                   for e in sample.observation.perceived_entities)
    if args.rejection_play_repeats > 1:
        if not post_taste:
            raise RuntimeError("Requested post-taste play training, but collection contained no such examples")
        train += post_taste * (args.rejection_play_repeats - 1)
        print("Post-taste cases:", len(post_taste), "weight:", args.rejection_play_repeats, flush=True)
    if args.previous_rollouts and not args.reuse_rollouts:
        train += gen.load_jsonl(args.previous_rollouts)
    print("Training samples:", len(train), "rollouts:", len(samples),
          dict(Counter(s.target_verb.value for s in samples)), flush=True)
    trainer = SensorimotorTrainer(brain, lr=lr)
    if args.interaction_round:
        for param in trainer.trainable_params:
            param.requires_grad_(False)
        for module in (getattr(brain, name) for name in head_modules):
            for param in module.parameters():
                param.requires_grad_(True)
        if args.action_query:
            brain.action_query_embed.requires_grad_(True)
    history = trainer.train_epochs(train, epochs=args.epochs, batch_size=16, shuffle_seed=20261009)
    assert trainer.verify_backbone_unchanged()
    assert language_loss(brain) == initial_language_loss
    assert sha256_file(args.base_checkpoint) == base_digest
    assert sha256_file(BASE) == CHECKPOINT_CATALOG["mvp-0.11"].expected_sha256
    checkpoint = args.output / "candidate.pt"
    write_json(args.output / "training.json", {
        "history": history, "ancestor_tensors_unchanged": True,
        "language_loss_before": initial_language_loss, "language_loss_after": language_loss(brain),
    })
    brain.save_bridge_checkpoint(checkpoint, extra_meta={
        "base_checkpoint_sha256": base_digest, "epochs": args.epochs,
        "train_samples": len(train), "train_world_seeds": train_seeds,
        "rollout_world_seeds": sorted({sample.world_seed for sample in samples}),
        "training_run": "local_cpu_terrarium_repair", "world_dynamics": "terrarium-layered",
        "trainable_modules": head_modules
                             if args.interaction_round else "sensorimotor_bridge",
        "action_query": args.action_query,
    })
    candidate = evaluate_play(session)
    write_json(args.output / "candidate-play.json", candidate)
    print("Held-out candidate feeding:", rates(candidate), flush=True)
    if args.interaction_round:
        interaction_trials = evaluate_interactions(session, seeds=EVAL_SEEDS)
        write_json(args.output / "candidate-interactions.json", interaction_trials)
        print("Interaction trials:", {
            "fed": sum(t["fed"] for t in interaction_trials),
            "toy_pushed": sum(t["toy_pushed"] for t in interaction_trials),
            "touch_wait": sum(t["touch_wait_rate"] for t in interaction_trials) / len(interaction_trials),
        }, flush=True)
    # Checkpoint-only regressions must not inherit gameplay memories or dialogue.
    session.reset_world(42)
    checks = regression_checks(brain, args.output)
    result = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "ancestor_hash": brain.get_ancestor_hash(), "ancestor_tensors_unchanged": True,
        "language_loss_before": initial_language_loss, "language_loss_after": language_loss(brain),
        "baseline_rates": rates(baseline), "candidate_rates": rates(candidate),
        "history": history, **checks,
        "promotion_failures": promotion_failures(rates(candidate), checks),
    }
    if args.interaction_round:
        metrics, failures = interaction_failures(interaction_trials)
        result["interactions"] = metrics
        result["promotion_failures"] += failures
    write_json(args.output / "results.json", result)


if __name__ == "__main__":
    main()

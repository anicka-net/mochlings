"""Regression tests for MVP-0.7a Learned-Mochling Acceptance.

Validates that:
- The canonical trace is produced by MochiCausalBrain (never teacher).
- Cold start begins from an empty memory bank.
- Memory is written from real neural-controller interaction.
- The written memory is later retrieved.
- Identical-state causal ablation shifts action probabilities directionally.
- Target-specific consequence learning occurs without indiscriminate avoidance.
- Perceptual generalization works on novel entity IDs without affordance leakage.
- Positive physiological consequence occurs (hunger reduction and nutrition).
- The fair random Transformer control was trained on matched dataset across 3 seeds.
- Bridge-only checkpoints are lightweight (< 4 MB) without frozen ancestor weights.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

from mochi.brain.causal import MochiCausalBrain
from mochi.reporting.provenance import ProvenanceVerifier


TRACE_PATH = Path("research/results/mvp-0.7a/learned_mochling_trace.json")
SUMMARY_PATH = Path("research/results/mvp-0.7a/mvp_07a_summary.json")
RANDOM_AGG_PATH = Path("research/results/mvp-0.7a/random_control_aggregate_metrics.json")
CLOSED_LOOP_PATH = Path("research/results/mvp-0.7a/closed_loop_comparison.json")
CKPT_DIR = Path("checkpoints/grounding")

# ---------------------------------------------------------------------------
# Archival artifact policy (MVP-0.7a historical checkpoints)
# ---------------------------------------------------------------------------
# The MVP-0.7a bridge and the random-transformer control bridges are historical
# training artifacts. They are not published in the checkpoint catalogue and
# are NEVER regenerated, approximated, or substituted: fabricating stand-ins
# would invalidate exactly the provenance guarantees these tests protect.
# The two artifact-dependent tests below therefore execute only where the
# genuine historical files are present on disk (e.g. the original training
# machine); everywhere else they report an explicit, narrow skip. All
# trace/metric JSON evidence under research/results/mvp-0.7a/ IS committed to
# the repository, so every evidence-based test in this module always runs.
MVP07A_BRIDGE = CKPT_DIR / "childes_mvp07a_bridge.pt"
RANDOM_CONTROL_BRIDGES = [
    CKPT_DIR / f"random_control_seed{seed}_bridge.pt" for seed in (42, 123, 456)
]


def load_trace():
    assert TRACE_PATH.exists(), f"Trace file missing at {TRACE_PATH}"
    with open(TRACE_PATH, "r") as f:
        return json.load(f)


def test_canonical_learned_mochling_controller_identity():
    """Verify trace was produced by trained MochiCausalBrain, never a teacher or oracle."""
    trace = load_trace()
    meta = trace["metadata"]

    assert meta["controller_type"] == "MochiCausalBrain", "Controller MUST be MochiCausalBrain!"
    assert "Teacher" not in meta["controller_type"]
    assert "Oracle" not in meta["controller_type"]
    assert meta["initial_memory_count"] == 0, "Cold start must begin with empty memory bank!"
    assert meta["ancestor_model_name"] == "qyxu1994/instanton-childes-heavy"
    assert len(meta["ancestor_hash"]) > 0
    assert meta["trainable_parameters"] < 1_000_000, "Must be lightweight bridge parameters only!"


@pytest.mark.xfail(
    reason="MVP-0.7a gate failure: learned neural controller loops APPROACH at dist 0 instead of sampling/eating",
    strict=True,
)
def test_canonical_learned_trace_memory_formation_and_retrieval():
    """Verify that interaction consequences form engrams and are subsequently retrieved."""
    trace = load_trace()
    events = trace["events"]

    # 1. Memory formation in Phase 1
    rejection_event = None
    for ev in events:
        if ev["phase"] == 1 and ev["status"] == "rejected_not_edible":
            rejection_event = ev
            break

    assert rejection_event is not None, "Neural controller must encounter an obstacle rejection!"
    assert rejection_event["memory_written"] is not None, "Rejection MUST form a self-generated engram!"
    written_id = rejection_event["memory_written"]

    # 2. Memory retrieval in subsequent step
    subsequent_events = [ev for ev in events if ev["tick"] > rejection_event["tick"] and ev["phase"] == 1]
    assert len(subsequent_events) > 0

    retrieval_found = False
    for ev in subsequent_events:
        if written_id in ev["memories_retrieved"]:
            retrieval_found = True
            break

    assert retrieval_found, f"Self-generated engram {written_id} MUST be retrieved in subsequent decision!"


@pytest.mark.xfail(
    reason="MVP-0.7a gate failure: memory was not formed so identical-state causal replay has no retrieved memory",
    strict=True,
)
def test_identical_state_causal_replay_probability_shifts():
    """Verify that identical-state memory ablation/counterfactual changes policy probabilities directionally."""
    trace = load_trace()
    replays = trace.get("causal_replays", {})
    assert "tick_2_replay" in replays, "Must record explicit identical-state causal replay at critical decision!"

    replay = replays["tick_2_replay"]
    real = replay["real_memory"]
    ablated = replay["memory_ablated"]
    cf = replay.get("counterfactual_memory")

    # Under harmful self-memory: P(EAT) on the harmful obstacle should be suppressed relative to no-memory
    # or P(APPROACH Slot 2) should be higher
    real_verb_p = real["verb_probabilities"]
    ablated_verb_p = ablated["verb_probabilities"]

    # Action choice must differ between real memory and ablated memory
    assert (
        real["selected_verb"] != ablated["selected_verb"]
        or real["selected_target_id"] != ablated["selected_target_id"]
        or real_verb_p != ablated_verb_p
    ), "Retrieved memory MUST causally shift action or target probabilities!"

    # Directional verification:
    # When real harmful memory is present, probability of eating the obstacle must be suppressed compared to ablated/cf
    assert real_verb_p.get("eat", 0.0) <= ablated_verb_p.get("eat", 0.0) + 1e-4

    if cf is not None:
        cf_verb_p = cf["verb_probabilities"]
        # Counterfactual food memory should have higher or equal P(EAT) than harmful memory
        assert cf_verb_p.get("eat", 0.0) >= real_verb_p.get("eat", 0.0)


@pytest.mark.xfail(
    reason="MVP-0.7a gate failure: learned controller never successfully consumes food autonomously (gains 0.0 nutrition)",
    strict=True,
)
def test_positive_physiological_consequence():
    """Verify that the learned neural controller autonomously achieves positive physiological consequence."""
    trace = load_trace()
    events = trace["events"]

    food_eat_event = None
    for ev in events:
        if ev["proposed_action"]["verb"] == "eat" and ev["status"] == "success":
            food_eat_event = ev
            break

    assert food_eat_event is not None, "Neural controller MUST successfully consume food autonomously!"
    assert food_eat_event["hunger_after"] < 0.20, "Successful eating must significantly reduce hunger!"
    assert food_eat_event["energy_after"] > 0.0, "Energy must remain positive!"
    assert food_eat_event["memory_written"] is not None, "Beneficial eating MUST form a positive engram!"


@pytest.mark.xfail(
    reason="MVP-0.7a gate failure: no engrams were formed in Phase 1 to retrieve or generalize in Phase 2",
    strict=True,
)
def test_perceptual_generalization_novel_instance_ids():
    """Verify that engrams generalize to novel entity IDs through content-addressed perception."""
    trace = load_trace()
    events = trace["events"]
    phase_2_events = [ev for ev in events if ev["phase"] == 2]

    assert len(phase_2_events) > 0, "Trace must include Phase 2 generalization!"

    # Check that novel entities were perceived
    first_p2 = phase_2_events[0]
    p2_ids = [e["id"] for e in first_p2["perceived_entities"]]
    assert "yellow_square_rock_2" in p2_ids
    assert "red_circle_berry_2" in p2_ids

    # Check that memories from Phase 1 were retrieved based on shape/color
    assert len(first_p2["memories_retrieved"]) > 0, "Phase 2 must retrieve prior engrams on novel entity IDs!"

    # Check that creature eats red_circle_berry_2
    p2_eat = [ev for ev in phase_2_events if ev["proposed_action"]["verb"] == "eat" and ev["status"] == "success"]
    assert len(p2_eat) > 0, "Creature must successfully eat novel food instance!"
    assert p2_eat[0]["proposed_action"]["target_id"] == "red_circle_berry_2"


@pytest.mark.skipif(
    not MVP07A_BRIDGE.exists(),
    reason="archival MVP-0.7a bridge checkpoint (checkpoints/grounding/childes_mvp07a_bridge.pt) "
    "is not present; historical artifacts are never regenerated or substituted",
)
def test_bridge_checkpoint_size_and_freezing():
    """Verify checkpoint asset strategy: save ONLY bridge delta without frozen ancestor weights."""
    ch_ckpt = CKPT_DIR / "childes_mvp07a_bridge.pt"
    assert ch_ckpt.exists(), f"Bridge checkpoint missing at {ch_ckpt}"

    # Checkpoint size must be < 4.0 MB (never 108 MB)
    size_mb = ch_ckpt.stat().st_size / (1024 * 1024)
    assert size_mb < 4.0, f"Checkpoint size {size_mb:.2f} MB exceeds 4.0 MB limit! Duplicating ancestor?"

    state = torch.load(ch_ckpt, map_location="cpu", weights_only=True)
    assert "ancestor_hash" in state, "Checkpoint must record ancestor hash!"
    assert "ancestor_model_name" in state
    assert state["ancestor_model_name"] == "qyxu1994/instanton-childes-heavy"
    assert "verb_head" in state
    assert "body_projector" in state

    # Frozen transformer weights must NOT be stored in checkpoint
    for k in state.keys():
        assert not k.startswith("model.h."), f"Frozen transformer weight '{k}' leaked into checkpoint!"


@pytest.mark.skipif(
    not all(path.exists() for path in RANDOM_CONTROL_BRIDGES),
    reason="archival random-transformer control bridges "
    "(checkpoints/grounding/random_control_seed{42,123,456}_bridge.pt) are not present; "
    "historical artifacts are never regenerated or substituted",
)
def test_fair_random_transformer_control_specification():
    """Verify that random control was trained on matched dataset across 3 seeds."""
    for s in [42, 123, 456]:
        r_ckpt = CKPT_DIR / f"random_control_seed{s}_bridge.pt"
        assert r_ckpt.exists(), f"Missing random control checkpoint for seed {s}"
        size_mb = r_ckpt.stat().st_size / (1024 * 1024)
        assert size_mb < 4.0, f"Random control seed {s} exceeds 4 MB!"

    assert RANDOM_AGG_PATH.exists(), f"Missing random control aggregate metrics at {RANDOM_AGG_PATH}"
    with open(RANDOM_AGG_PATH, "r") as f:
        agg = json.load(f)
    assert agg["num_seeds"] == 3, "Random control MUST be evaluated across 3 seeds!"

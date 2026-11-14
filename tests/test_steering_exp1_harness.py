"""Fast CPU-only unit tests for the steering_exp1 experiment harness invariants."""

from __future__ import annotations

import copy
import random

from experiments.steering_exp1.common import DEV_CUES, EVAL_CUES, wilcoxon_signed_rank
from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, ShapeType
from mochi.memory.engram import Engram, EngramContent, EngramMetadata
from mochi.terrarium.population_persistence import PopulationSaveManager
from tests.terrarium.test_population_transport import scripted_runtime


def test_dev_and_eval_cue_splits_are_disjoint_and_exhaustive():
    dev = set(DEV_CUES)
    evl = set(EVAL_CUES)
    assert len(dev) == 8
    assert len(evl) == 8
    assert dev.isdisjoint(evl)
    all_pairs = {(s, c) for s in ShapeType for c in ColorType}
    assert (dev | evl) == all_pairs


def test_snapshot_fork_restores_all_rngs_and_isolates_memory_banks():
    parent = scripted_runtime(seed=13, action=Action(ActionVerb.LOOK, target_id="red_berry"))
    parent.step()
    snap = PopulationSaveManager.save_to_dict(
        parent,
        seed=13,
        simulation_time=parent.habitat.sim_clock,
        is_paused=False,
        speed_multiplier=1.0,
        last_applied_player_seq=0,
    )

    fork_a = scripted_runtime(seed=99, action=Action(ActionVerb.LOOK, target_id="red_berry"))
    fork_b = scripted_runtime(seed=99, action=Action(ActionVerb.LOOK, target_id="red_berry"))

    PopulationSaveManager.restore_population(copy.deepcopy(snap), fork_a, checkpoint_path=None)
    PopulationSaveManager.restore_population(copy.deepcopy(snap), fork_b, checkpoint_path=None)

    # World, selector, and family birth RNG states match identically across forks
    assert fork_a.habitat.rng.getstate() == fork_b.habitat.rng.getstate()
    assert fork_a.family.birth_rng.getstate() == fork_b.family.birth_rng.getstate()
    for a_actor, b_actor in zip(fork_a.actors, fork_b.actors):
        assert (
            a_actor.cognition.brain.action_selector.rng.getstate()
            == b_actor.cognition.brain.action_selector.rng.getstate()
        )
        assert len(a_actor.cognition.memory_bank) == len(b_actor.cognition.memory_bank)

    # Mutating fork_a memory & stepping RNG must not leak into fork_b
    fork_a.actors[0].cognition.memory_bank.insert(
        Engram.create(
            key=[1.0] * 15,
            content=EngramContent(
                perceptual_features=[1.0] * 11,
                body_state_before={"energy": 0.5, "hunger": 0.5, "fatigue": 0.1, "curiosity": 0.5},
                action_verb="eat",
                outcome_delta={"delta_energy": 0.2, "delta_hunger": -0.3, "reward": 1.0},
                target_id="red_berry",
            ),
            metadata=EngramMetadata(timestamp=5, salience=0.9),
        )
    )
    fork_a.habitat.rng.random()
    assert len(fork_a.actors[0].cognition.memory_bank) == len(fork_b.actors[0].cognition.memory_bank) + 1
    assert fork_a.habitat.rng.getstate() != fork_b.habitat.rng.getstate()


def test_wilcoxon_symmetry_on_negative_diffs():
    pos = wilcoxon_signed_rank([0.5] * 16, [0.1] * 16)
    neg = wilcoxon_signed_rank([0.1] * 16, [0.5] * 16)
    expected_p = 2.0 / (2 ** 16)
    assert pos["p_two_sided"] == expected_p
    assert neg["p_two_sided"] == expected_p
    assert pos["w_plus"] == neg["w_minus"]
    assert pos["w_minus"] == neg["w_plus"]

"""Research-only negative outcome for a genuine rejected EAT (default: off).

The study in docs/NEGATIVE-OUTCOME-PROTOCOL-20261029.md needs one variable to differ
between its two arms: the outcome reward *recorded in the engram* of a genuine
`eat -> rejected_not_edible` interaction. These tests pin three things:

(a) with the option unset, memory content is byte-identical to the historical rule
    (the world's own reward, 0.0 for a rejection);
(b) with the option set, exactly one number of exactly one engram changes, while the
    world outcome, the body and the write decision (salience/reasons) stay identical;
(c) the option is unreachable from the CLI and from any care profile, and every run
    records its value in the configuration audit.
"""

import pytest

from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.experience import process_experience
from mochi.memory.salience import SalienceCalculator
from mochi.terrarium.cli import parse_args
from mochi.terrarium.population import SharedWorldRuntime
from tests.terrarium.test_population import scripted_population


def _rejected_eat_observation_and_outcome():
    """A real rejected EAT against a real inedible entity, without a live world."""
    runtime = scripted_population(action=Action(ActionVerb.EAT, "yellow_rock"))
    world = runtime.habitat
    rock = world.entities["yellow_rock"]
    runtime.actors[0].state.position = rock.position
    observation = world.get_observation(creature=runtime.actors[0].state)
    outcome = ActionOutcome(
        proposed_action=Action(ActionVerb.EAT, "yellow_rock"),
        executed_action=Action(ActionVerb.WAIT),
        status=ActionStatus.REJECTED_NOT_EDIBLE,
        nutrition_gained=0.0,
        displacement=0.0,
        reward=0.0,
        message="Entity yellow_rock (rock) is not edible",
    )
    return runtime, observation, outcome, rock


def _write(runtime, observation, outcome, **kwargs):
    bank = EngramMemoryBank(capacity=50)
    engram, salience, wrote, reasons = process_experience(
        observation, outcome.proposed_action, outcome.executed_action, outcome,
        {"delta_energy": -0.002, "delta_hunger": 0.002},
        runtime.actors[0].state.body_state, bank, tick=7, **kwargs)
    return engram, salience, wrote, reasons


def test_default_option_records_the_world_reward_and_writes_the_same_engram():
    runtime, observation, outcome, rock = _rejected_eat_observation_and_outcome()
    engram, salience, wrote, reasons = _write(runtime, observation, outcome)
    assert wrote is True and engram is not None
    assert engram.content.action_verb == "eat"
    assert engram.content.outcome_delta["status"] == "rejected_not_edible"
    assert engram.content.outcome_delta["reward"] == 0.0
    assert engram.content.target_id == "yellow_rock"
    # The rejection penalty is what makes a zero-reward failure salient at all.
    assert "rejected" in " ".join(reasons) or salience >= 0.25


def test_negative_option_changes_only_the_stored_reward():
    runtime, observation, outcome, rock = _rejected_eat_observation_and_outcome()
    base, base_salience, base_wrote, base_reasons = _write(runtime, observation, outcome)
    treated, sal, wrote, reasons = _write(runtime, observation, outcome,
                                          rejection_engram_reward=-0.5)
    # Write decision and its justification are identical: the memory-selection rule
    # is untouched, so the two arms cannot differ by which experiences are stored.
    assert (sal, wrote, reasons) == (base_salience, base_wrote, base_reasons)
    # Everything about the engram is identical except one number.
    assert treated.content.outcome_delta["reward"] == -0.5
    assert treated.content.action_verb == base.content.action_verb
    assert treated.content.target_id == base.content.target_id
    assert treated.content.perceptual_features == base.content.perceptual_features
    assert treated.key == base.key
    assert treated.metadata.salience == base.metadata.salience

    differing = [k for k in base.content.outcome_delta
                 if base.content.outcome_delta[k] != treated.content.outcome_delta[k]]
    assert differing == ["reward"]

    vector_base = base.content.to_vector().tolist()
    vector_treated = treated.content.to_vector().tolist()
    changed = [i for i, (a, b) in enumerate(zip(vector_base, vector_treated)) if a != b]
    assert len(changed) == 1, "exactly one of the 24 memory-content dimensions changes"
    assert vector_treated[changed[0]] == pytest.approx(-0.5)


def test_negative_option_leaves_other_rejections_and_successes_alone():
    runtime, observation, outcome, rock = _rejected_eat_observation_and_outcome()
    push_outcome = ActionOutcome(
        proposed_action=Action(ActionVerb.PUSH, "yellow_rock"),
        executed_action=Action(ActionVerb.WAIT),
        status=ActionStatus.REJECTED_NOT_MOVABLE,
        nutrition_gained=0.0, displacement=0.0, reward=0.0, message="not movable")
    engram, _, wrote, _ = _write(runtime, observation, push_outcome,
                                 rejection_engram_reward=-0.5)
    assert wrote is True
    assert engram.content.outcome_delta["reward"] == 0.0, "only EAT rejections are affected"

    success = ActionOutcome(
        proposed_action=Action(ActionVerb.EAT, "red_berry"),
        executed_action=Action(ActionVerb.EAT, "red_berry"),
        status=ActionStatus.SUCCESS,
        nutrition_gained=0.4, displacement=0.0, reward=1.8, message="Consuming berry")
    engram, _, wrote, _ = _write(runtime, observation, success,
                                 rejection_engram_reward=-0.5)
    assert wrote is True
    assert engram.content.outcome_delta["reward"] == 1.8, "a real meal keeps its value"


@pytest.mark.parametrize("bad", [0.5, float("inf"), float("nan")])
def test_runtime_rejects_a_non_negative_or_non_finite_value(bad):
    runtime = scripted_population()
    with pytest.raises(ValueError):
        SharedWorldRuntime(runtime.habitat, runtime.actors,
                           research_rejection_engram_reward=bad)


def test_runtime_defaults_to_none_and_records_the_value_in_the_configuration_audit():
    runtime = scripted_population()
    assert runtime.research_rejection_engram_reward is None
    audits = runtime.step()
    for audit in audits.values():
        assert audit["world_state"]["configuration"]["research_rejection_engram_reward"] is None

    treated = scripted_population()
    treated.research_rejection_engram_reward = -0.5
    audits = treated.step()
    for audit in audits.values():
        assert audit["world_state"]["configuration"]["research_rejection_engram_reward"] == -0.5


def test_the_option_is_not_reachable_from_the_cli():
    args = parse_args(["--family-demo", "--offline"])
    assert not hasattr(args, "research_rejection_engram_reward")
    with pytest.raises(SystemExit):
        parse_args(["--family-demo", "--offline", "--research-rejection-engram-reward", "-0.5"])

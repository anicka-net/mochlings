"""A geometric contact must mean the same thing to motor, validator and selector."""
import math
import torch

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator, within_contact
from mochi.brain.selection import OrganismActionSelector, compute_valid_action_mask
from mochi.terrarium.habitat import TerrariumHabitat


def test_diagonal_motor_endpoint_is_contact_for_selection_and_validation():
    world = TerrariumHabitat(seed=42)
    world.apply_cognitive_action(Action(ActionVerb.APPROACH, 'nest'))
    for _ in range(40):
        world.step_physics(.05)
    observation = world.get_observation()
    target = next(e for e in observation.perceived_entities if e.id == 'nest')
    assert math.isclose(target.distance, .25, abs_tol=1e-12)
    verbs = list(ActionVerb)
    mask = compute_valid_action_mask(observation, verbs)
    assert not bool(mask[verbs.index(ActionVerb.APPROACH)])
    action, status, _ = ActionValidator.validate_and_clamp(
        Action(ActionVerb.APPROACH, 'nest'), world.creature_pos, world.entities,
        world.reach_distance, world.view_distance)
    assert status == ActionStatus.ALREADY_AT_TARGET and action.verb == ActionVerb.WAIT

    selector = OrganismActionSelector(verbs, seed=42)
    _, telemetry = selector.select_action(torch.zeros(1, len(verbs)),
        torch.zeros(1, len(observation.perceived_entities) + 1), observation,
        [e.id for e in observation.perceived_entities])
    assert telemetry.exploration_probability > 0


def test_contact_tolerance_only_absorbs_numerical_roundoff():
    assert within_contact(math.nextafter(.25, math.inf))
    assert not within_contact(.250001)
    assert within_contact(math.nextafter(.5, math.inf), .5)
    assert not within_contact(.500001, .5)

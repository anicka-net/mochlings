"""Per-parent breeding cooldown and the optional end_grab flick-toss.

WS-1 backend: a birth cools down only its own two parents, so unrelated
rested adults pair immediately; the legacy global `cooldown_until_sim`
stays as a backward-compatible mirror (and the sole fallback for older
saves without per-parent records). The optional `vx` on `end_grab` imparts
a horizontal rolling velocity to a released bouncy ball only; zero and
non-ball releases keep the historical rest-on-release behaviour exactly.
Scripted fixtures are explicitly scripted physical controllers, not
trained Mochlings; save/load tests construct genuine brains from the same
trained checkpoint. CPU only.
"""
import json
import random
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.encoder import SensoryEncoder
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import (
    BIRTH_COOLDOWN_SECONDS,
    CreatureActor,
    SharedWorldRuntime,
    create_founders,
)
from mochi.terrarium.population_persistence import PopulationSaveManager
from mochi.terrarium.protocol import parse_player_command

FOUNDER_COATS = (('#A5D8F3', '#6A85D6'), ('#9CDCB4', '#6AAB7B'),
                 ('#FFDFD3', '#FF9AA2'), ('#E6D7FF', '#9F86FF'))


class ScriptedTestBrain:
    """Explicitly scripted physical test controller, not a trained Mochling."""

    def __init__(self, action, seed):
        self.action = action
        self.memory_bank = EngramMemoryBank()
        self.context = SimpleNamespace(token_ids=[])
        self.action_selector = SimpleNamespace(rng=random.Random(seed))
        self.encoder = SensoryEncoder()
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        self.action_selector.rng.random()
        return self.action

    def get_last_selection_telemetry(self):
        return {}

    def get_last_memory_state(self):
        return {'engrams_retrieved': []}


@pytest.fixture(scope='module')
def checkpoint_path():
    from mochi.checkpoints import LATEST_CHECKPOINT_ID, resolve_checkpoint
    return resolve_checkpoint(checkpoint_id=LATEST_CHECKPOINT_ID, allow_download=False)


def scripted_family(count=2, *, checkpoint=None):
    world = TerrariumHabitat(seed=42)
    nest = world.nest_pos
    actors = []
    for i in range(count):
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(nest.x + .2 * i, nest.y))
        brain = ScriptedTestBrain(Action(ActionVerb.EAT, 'red_berry'), i)
        appearance = MochlingAppearance(base_color=FOUNDER_COATS[i][0],
                                        accent_color=FOUNDER_COATS[i][1])
        cognition = CognitionState(brain, brain.memory_bank, appearance)
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Actor {i + 1}', state, cognition))
    runtime = SharedWorldRuntime(world, actors)
    if checkpoint is not None:
        runtime.family.checkpoint_path = str(checkpoint)
    return runtime


def make_eligible(runtime):
    nest = runtime.habitat.nest_pos
    for actor in runtime.actors:
        actor.state.position = Vec2D(nest.x, nest.y)
        actor.state.body_state = BodyState(energy=.9, hunger=.2, fatigue=.1, curiosity=.5)


# --- Per-parent breeding cooldown -------------------------------------------


def test_birth_cooldown_blocks_only_its_own_parents(checkpoint_path):
    population = scripted_family(count=4, checkpoint=checkpoint_path)
    assert [a.id for a in population.actors] == ['mochi-1', 'mochi-2',
                                                  'mochi-3', 'mochi-4']
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):  # 20 boundaries = 8 simulated seconds
        population.step()
    assert len(population.actors) == 5
    assert population.family.pending is None
    birth_clock = population.habitat.sim_clock
    # The cooldown is recorded per parent; the legacy mirror tracks the max.
    assert population.family.parent_cooldowns == {
        'mochi-1': pytest.approx(birth_clock + BIRTH_COOLDOWN_SECONDS),
        'mochi-2': pytest.approx(birth_clock + BIRTH_COOLDOWN_SECONDS),
    }
    assert population.family.cooldown_until_sim == pytest.approx(
        max(population.family.parent_cooldowns.values()))

    # The two parents are blocked by their own per-parent cooldown.
    make_eligible(population)
    blocked = population.request_pair('mochi-1', 'mochi-2')
    assert blocked['status'] == 'error'
    assert 'mochi-1 birth cooldown in progress' in blocked['message']
    assert 'mochi-2 birth cooldown in progress' in blocked['message']

    # Two other rested adults in the nest are immediately ready and pair.
    view = population.family_view()
    pair_34 = next(p for p in view['pairs'] if p['parent_ids'] == ['mochi-3', 'mochi-4'])
    assert pair_34['ready'] is True and pair_34['reasons'] == []
    pair_12 = next(p for p in view['pairs'] if p['parent_ids'] == ['mochi-1', 'mochi-2'])
    assert pair_12['ready'] is False
    assert any('birth cooldown in progress' in r for r in pair_12['reasons'])
    assert population.request_pair('mochi-3', 'mochi-4')['status'] == 'ok'


def test_reset_family_clears_per_parent_cooldowns(checkpoint_path):
    population = scripted_family(count=2, checkpoint=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        population.step()
    assert population.family.parent_cooldowns
    assert population.reset_family()['status'] == 'ok'
    assert population.family.parent_cooldowns == {}
    assert population.family.cooldown_until_sim == 0.0


def _save(runtime, path):
    return PopulationSaveManager.save_to_file(
        path, runtime, seed=42, simulation_time=runtime.habitat.sim_clock,
        is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)


def test_save_load_preserves_parent_cooldowns(checkpoint_path, tmp_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        population.step()
    assert len(population.actors) == 3
    expected = dict(population.family.parent_cooldowns)
    assert set(expected) == {'mochi-1', 'mochi-2'}
    post_path = _save(population, tmp_path / 'post_birth.json')

    fresh = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    PopulationSaveManager.load_from_file(post_path, fresh,
                                          checkpoint_path=checkpoint_path)
    assert fresh.family.parent_cooldowns == pytest.approx(expected)
    assert fresh.family.cooldown_until_sim == pytest.approx(
        population.family.cooldown_until_sim)
    make_eligible(fresh)
    blocked = fresh.request_pair('mochi-1', 'mochi-2')
    assert blocked['status'] == 'error'
    assert 'birth cooldown in progress' in blocked['message']


def test_legacy_save_without_parent_cooldowns_keeps_global_fallback(
        checkpoint_path, tmp_path):
    population = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    make_eligible(population)
    assert population.request_pair('mochi-1', 'mochi-2')['status'] == 'ok'
    for _ in range(20):
        population.step()
    post_path = _save(population, tmp_path / 'post_birth.json')
    data = json.loads(post_path.read_text())
    assert 'parent_cooldowns' in data['family']
    del data['family']['parent_cooldowns']  # simulate an older save
    legacy_path = tmp_path / 'legacy_post_birth.json'
    legacy_path.write_text(json.dumps(data))

    fresh = create_founders(seed=42, count=2, checkpoint_path=checkpoint_path)
    PopulationSaveManager.load_from_file(legacy_path, fresh,
                                          checkpoint_path=checkpoint_path)
    assert fresh.family.parent_cooldowns == {}
    assert fresh.family.cooldown_until_sim == pytest.approx(
        population.family.cooldown_until_sim)
    make_eligible(fresh)
    blocked = fresh.request_pair('mochi-1', 'mochi-2')
    assert blocked['status'] == 'error'
    assert 'birth cooldown in progress' in blocked['message']


# --- Optional end_grab flick-toss velocity ----------------------------------


def _flat(seed: int = 42) -> TerrariumHabitat:
    world = TerrariumHabitat(seed=seed)
    world.reset()
    return world


def test_end_grab_vx_rolls_bouncy_ball():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
    assert world._play_toy_kind(world.entities[ball]) == "ball"
    assert world.begin_grab(ball, x=5.0, y=3.5)
    assert world.end_grab(ball, 5.0, 3.5, vx=2.5)
    assert world.held_entity_id is None
    assert world.toy_velocities[ball].x == pytest.approx(2.5)
    assert world.toy_velocities[ball].y == pytest.approx(0.0, abs=1e-9)
    # The recorded velocity rolls the ball through the shared toy physics.
    for _ in range(5):
        world.step_physics(0.1)
    assert world.entities[ball].position.x > 5.5
    assert ball in world.toy_velocities


def test_end_grab_without_vx_leaves_ball_at_rest():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
    assert world.begin_grab(ball, x=5.0, y=3.5)
    assert world.end_grab(ball, 5.0, 3.5, vx=0.0)
    assert ball not in world.toy_velocities
    for _ in range(5):
        world.step_physics(0.1)
    assert ball not in world.toy_velocities
    assert world.entities[ball].position.x == pytest.approx(5.0)
    assert world.entities[ball].position.y == pytest.approx(3.5)


def test_end_grab_vx_does_not_impart_velocity_to_non_ball():
    world = _flat()
    berry = world.spawn_entity("food", "circle", "red", 6.0, 3.5)
    assert world.begin_grab(berry, x=6.0, y=3.5)
    assert world.end_grab(berry, 6.0, 3.5, vx=2.5)
    assert berry not in world.toy_velocities
    for _ in range(5):
        world.step_physics(0.1)
    assert world.toy_velocities == {}
    assert world.entities[berry].position.x == pytest.approx(6.0)
    assert world.entities[berry].position.y == pytest.approx(3.5)


def test_end_grab_vx_clamps_to_playful_bounds():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
    assert world.begin_grab(ball, x=5.0, y=3.5)
    assert world.end_grab(ball, 5.0, 3.5, vx=42.0)
    assert world.toy_velocities[ball].x == pytest.approx(4.5)
    assert world.begin_grab(ball, x=5.0, y=3.5)
    assert world.end_grab(ball, 5.0, 3.5, vx=-42.0)
    assert world.toy_velocities[ball].x == pytest.approx(-4.5)


def test_parse_end_grab_accepts_optional_finite_vx():
    base = {'command': 'end_grab', 'entity_id': 'ball', 'x': 5.0, 'y': 3.5}
    cmd = parse_player_command(dict(base))
    assert cmd.vx == 0.0
    cmd = parse_player_command({**base, 'vx': 2.5})
    assert cmd.vx == pytest.approx(2.5)
    with pytest.raises(ValueError):
        parse_player_command({**base, 'vx': 'not-a-number'})
    with pytest.raises(ValueError):
        parse_player_command({**base, 'vx': float('inf')})
    with pytest.raises(ValueError):
        parse_player_command({**base, 'vx': float('nan')})

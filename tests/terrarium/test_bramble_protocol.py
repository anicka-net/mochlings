"""Bramblebounce protocol and command dispatch tests."""
import json
import random
from types import SimpleNamespace

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import (
    PlaceBrambleCommand,
    WorldState,
    parse_player_command,
)
from mochi.terrarium.session import TerrariumSession


def test_place_bramble_command_parsing_and_validation():
    cmd = parse_player_command({"command": "place_bramble", "x": 3.5, "player_seq": 2})
    assert isinstance(cmd, PlaceBrambleCommand)
    assert cmd.x == 3.5 and cmd.player_seq == 2

    disabled = parse_player_command({"command": "place_bramble", "x": None})
    assert isinstance(disabled, PlaceBrambleCommand)
    assert disabled.x is None

    for payload in (
        {"command": "place_bramble"},
        {"command": "place_bramble", "x": True},
        {"command": "place_bramble", "x": False},
        {"command": "place_bramble", "x": "3.5"},
        {"command": "place_bramble", "x": float("nan")},
        {"command": "place_bramble", "x": float("inf")},
        {"command": "place_bramble", "x": -float("inf")},
        {"command": "place_bramble", "x": 3.5, "extra": 1},
    ):
        with pytest.raises(ValueError):
            parse_player_command(payload)


def test_world_state_bramblebounce_roundtrip():
    from mochi.terrarium.protocol import CaretakerView, MochlingStateView

    mochling = MochlingStateView(
        position={"x": 0.0, "y": 0.0}, heading=0.0,
        action={"verb": "wait", "target_id": None}, action_status="success",
        body={}, working_state={}, appearance={})
    state = WorldState(
        tick=0, sim_time=0.0, is_paused=False, speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 2.5, "y": 2.5, "radius": 1.8},
        entities=[], mochling=mochling, player=CaretakerView(),
        bramblebounce={"x": 5.0, "active": True},
    )
    data = json.loads(state.to_json())
    assert data["bramblebounce"] == {"x": 5.0, "active": True}
    assert WorldState.from_dict(data).bramblebounce == {"x": 5.0, "active": True}

    state.bramblebounce = None
    assert "bramblebounce" not in state.to_dict()


def test_single_session_dispatches_and_clears_bramble(tmp_path):
    session = TerrariumSession(
        checkpoint_path="checkpoints/grounding/childes_mvp07b_bridge.pt",
        seed=42, device="cpu")
    marker = session.habitat.bramblebounce
    session.set_paused(True)

    ack = session.dispatch_command({"command": "place_bramble", "x": 4.5, "player_seq": 1})
    assert ack["status"] == "ok" and ack["command"] == "place_bramble"
    assert marker.active and marker.x == 4.5
    state = session.get_world_state()
    assert json.loads(state.to_json())["bramblebounce"] == marker.snapshot()

    # Out-of-bounds x is rejected without calling the habitat API.
    for bad_x in (-0.1, float(session.habitat.width) + 0.1):
        ack = session.dispatch_command({"command": "place_bramble", "x": bad_x})
        assert ack["status"] == "error"
        assert marker.active and marker.x == 4.5

    path = tmp_path / "save.json"
    assert session.dispatch_command(
        {"command": "save_world", "filepath": str(path)})["status"] == "ok"
    assert session.dispatch_command({"command": "place_bramble", "x": 7.0})["status"] == "ok"
    assert session.dispatch_command(
        {"command": "load_world", "filepath": str(path)})["status"] == "ok"
    assert session.habitat.bramblebounce.snapshot()["active"] is False
    assert session.get_world_state().bramblebounce == session.habitat.bramblebounce.snapshot()

    assert session.dispatch_command({"command": "place_bramble", "x": 2.0})["status"] == "ok"
    session.reset_world()
    assert session.habitat.bramblebounce.snapshot()["active"] is False

    assert session.dispatch_command(
        {"command": "place_bramble", "x": None})["status"] == "ok"
    assert session.habitat.bramblebounce.snapshot()["active"] is False


class ScriptedContext:
    def __init__(self, max_tokens=512):
        self.token_ids = []
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.token_ids)


class ScriptedBrain:
    def __init__(self, seed=0):
        self.memory_bank = EngramMemoryBank(capacity=50)
        self.context = ScriptedContext()
        self.action_selector = SimpleNamespace(
            rng=random.Random(seed), contact_threshold=.25, reach_distance=1.,
            p_base=.05, w_curiosity=.5, w_hunger=.5, w_harmful=.5, p_max=.3)
        self.checkpoint_identity = {"checkpoint_id": "scripted-test-bridge", "sha256": "0" * 64}
        self.model_name = "scripted-ancestor"
        self.ancestor_revision = "main"
        self.memory_enabled = True
        self.memory_min_similarity = 0.6
        self.max_retrieved_memories = 4
        self.supported_verbs = [ActionVerb.WAIT]
        self.last_selection_telemetry = None

    def decide(self, observation):
        return Action(ActionVerb.WAIT)

    def get_last_selection_telemetry(self):
        return {"selected_verb": "wait", "selected_target_id": None,
                "raw_verb_probs": {"wait": 1.0}, "valid_verb_mask": {"wait": True},
                "post_mask_verb_probs": {"wait": 1.0}, "target_probabilities": [],
                "exploration_probability": 0.0, "exploration_fired": False}

    def get_last_memory_state(self):
        return {"engrams_retrieved": []}

    def get_ancestor_hash(self):
        return "scriptedhash"

    def trainable_parameter_count(self):
        return 123

    def reset(self, seed=0):
        self.context.token_ids = []
        self.action_selector.rng.seed(seed)
        self.last_selection_telemetry = None

    def attach_memory_bank(self, bank):
        self.memory_bank = bank


def _scripted_population_session(seed=7):
    world = TerrariumHabitat(seed=seed)
    actors = []
    for i in range(2):
        brain = ScriptedBrain(seed + i)
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(world.creature_pos.x + 2 * i, world.creature_pos.y))
        cognition = CognitionState(brain, brain.memory_bank,
                                   MochlingAppearance(pattern_seed=seed + i))
        actors.append(CreatureActor(f"mochi-{i + 1}", f"Mochling {i + 1}", state, cognition))
    return PopulationSession(SharedWorldRuntime(world, actors), seed=seed)


def test_population_session_dispatches_and_clears_bramble(tmp_path):
    session = _scripted_population_session()
    marker = session.habitat.bramblebounce
    session.set_paused(True)

    ack = session.dispatch_command({"command": "place_bramble", "x": 5.25, "player_seq": 1})
    assert ack["status"] == "ok" and ack["command"] == "place_bramble"
    assert marker.active and marker.x == 5.25
    state = session.get_world_state()
    assert json.loads(state.to_json())["bramblebounce"] == marker.snapshot()

    ack = session.dispatch_command({"command": "place_bramble", "x": float(session.habitat.width) + 1.0})
    assert ack["status"] == "error"
    assert marker.active and marker.x == 5.25

    path = tmp_path / "population_save.json"
    assert session.dispatch_command(
        {"command": "save_world", "filepath": str(path)})["status"] == "ok"
    assert session.dispatch_command({"command": "place_bramble", "x": 6.0})["status"] == "ok"
    assert session.dispatch_command(
        {"command": "load_world", "filepath": str(path)})["status"] == "ok"
    assert session.habitat.bramblebounce.snapshot()["active"] is False
    assert session.get_world_state().bramblebounce == session.habitat.bramblebounce.snapshot()

    assert session.dispatch_command({"command": "place_bramble", "x": 2.0})["status"] == "ok"
    session.reset_world()
    assert session.habitat.bramblebounce.snapshot()["active"] is False

    assert session.dispatch_command(
        {"command": "place_bramble", "x": None})["status"] == "ok"
    assert session.habitat.bramblebounce.snapshot()["active"] is False

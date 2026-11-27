"""Causal Construction Sandbox backend tests (WS-B, CPU-only, deterministic).

PressurePlate occupancy sensing, BerryDispenser stock/cooldown actuation, the
directed acyclic wiring graph, typed player commands, session dispatch, the
honest autonomous-vs-caretaker audit attribution, full save/load persistence
(including legacy saves without a `devices` block) and the zero-neural-leakage
boundary. Scripted fixtures are explicit physical test controllers, not
trained Mochlings; the real-controller suites stay in their own files.
"""
import copy
import json
import random
from types import SimpleNamespace

import pytest
import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.creature import CreatureState
from mochi.terrarium.devices import (
    AUTONOMOUS_SOURCE,
    CARETAKER_SOURCE,
    DISPENSER_KIND,
    PLATE_KIND,
    DeviceGraph,
)
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.population import CreatureActor, SharedWorldRuntime
from mochi.terrarium.population_persistence import PopulationSaveManager
from mochi.terrarium.population_session import PopulationSession
from mochi.terrarium.protocol import WorldState, parse_player_command


class ScriptedContext:
    """Minimal rolling-context stand-in with the real token-count surface."""

    def __init__(self, max_tokens=512):
        self.token_ids = []
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.token_ids)


class RecordedTestBrain:
    """Scripted test controller exposing the serialization surface of a brain."""

    def __init__(self, seed=0, action=None):
        self.action = action or Action(ActionVerb.WAIT)
        self.memory_bank = EngramMemoryBank(capacity=50)
        self.context = ScriptedContext()
        self.action_selector = SimpleNamespace(
            rng=random.Random(seed), contact_threshold=.25, reach_distance=1.,
            p_base=.05, w_curiosity=.5, w_hunger=.5, w_harmful=.5, p_max=.3)
        self.checkpoint_identity = {"checkpoint_id": "scripted-test-bridge", "sha256": "0" * 64}
        self.model_name = "scripted-ancestor"
        self.ancestor_revision = "main"
        self.memory_enabled = True
        self.memory_min_similarity = .6
        self.max_retrieved_memories = 4
        self.supported_verbs = [ActionVerb.LOOK, ActionVerb.APPROACH, ActionVerb.WAIT]
        self.last_selection_telemetry = None
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        self.action_selector.rng.random()
        return self.action

    def get_last_selection_telemetry(self):
        return {"selected_verb": self.action.verb.value,
                "selected_target_id": self.action.target_id,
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


def scripted_runtime(seed=7, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG):
    world = TerrariumHabitat(seed=seed, profile=profile)
    actors = []
    for i in range(2):
        brain = RecordedTestBrain(seed + i)
        state = world.primary_creature if i == 0 else CreatureState(
            position=Vec2D(world.creature_pos.x + 2 * i, world.creature_pos.y))
        cognition = CognitionState(brain, brain.memory_bank,
                                   MochlingAppearance(pattern_seed=seed + i))
        actors.append(CreatureActor(f'mochi-{i + 1}', f'Mochling {i + 1}', state, cognition))
    return SharedWorldRuntime(world, actors)


def scripted_session(seed=7, profile=TerrariumHabitat.PROFILE_FLAT_DEBUG):
    return PopulationSession(scripted_runtime(seed, profile), seed=seed)


def build_contraption(session, *, link=True):
    """Place one plate under the primary creature and one dispenser nearby."""
    creature = session.runtime.actors[0].state
    plate = session.devices.place_device(PLATE_KIND, creature.position.x,
                                        creature.position.y, session.habitat)
    dispenser = session.devices.place_device(
        DISPENSER_KIND, min(plate.x + 3.0, session.habitat.width - 1.0), plate.y,
        session.habitat)
    if link:
        session.devices.connect(plate.id, dispenser.id)
    return plate, dispenser


def dispense_events(session):
    return [e for e in session.device_events if e["event"] == "dispense"]


def edge_events(session):
    return [e for e in session.device_events if e["event"] == "plate_rising_edge"]


def off_plate_position(session, plate):
    return Vec2D(min(plate.x + 5.0, session.habitat.width - 1.0), plate.y)


def device_command(session, payload):
    ack = session.dispatch_command(payload)
    assert ack is not None and ack["type"] == "player_ack", ack
    return ack


def traversal_sequence(session, plate):
    """Deterministic occupancy script.

    Cross the plate (honest edge), leave, re-enter inside the debounce window
    (blocked), then wait past both the debounce and the dispenser cooldown and
    cross again (second honest edge and dispense).
    """
    creature = session.runtime.actors[0].state
    on_plate = Vec2D(plate.x, plate.y)
    creature.position = on_plate
    session.step()                    # 0.4s: rising edge -> dispense
    creature.position = off_plate_position(session, plate)
    session.step_physics(0.2)         # 0.6s: falling edge
    creature.position = on_plate
    session.step_physics(0.2)         # 0.8s: re-entry inside debounce -> no signal
    creature.position = off_plate_position(session, plate)
    while session.habitat.sim_clock < 7.0:
        session.step()                # leave the debounce and cooldown behind
    creature.position = on_plate
    session.step()                    # second rising edge -> dispense


# --- Construction: place, move, connect, disconnect, test, remove --------

def test_place_move_connect_disconnect_remove_and_manual_test():
    session = scripted_session()

    ack = device_command(session, {"command": "place_device", "kind": "pressure_plate",
                                   "x": 5.0, "y": 5.0, "player_seq": 1})
    assert ack["status"] == "ok" and ack["device"]["kind"] == PLATE_KIND
    assert ack["device"]["id"] == "plate-1" and ack["device"]["trigger_count"] == 0

    ack = device_command(session, {"command": "place_device", "kind": "berry_dispenser",
                                   "x": 8.0, "y": 5.0, "player_seq": 2})
    assert ack["status"] == "ok" and ack["device"]["kind"] == DISPENSER_KIND
    assert ack["device"]["stock"] == 6 and ack["device"]["max_stock"] == 6
    assert ack["device"]["dispensed_count"] == 0

    ack = device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                                   "target_id": "dispenser-1", "player_seq": 3})
    assert ack["status"] == "ok" and ack["link"]["id"] == "link-1"
    assert set(session.devices.links) == {"link-1"}

    ack = device_command(session, {"command": "move_device", "device_id": "plate-1",
                                   "x": 6.0, "y": 6.0, "player_seq": 4})
    assert ack["status"] == "ok"
    assert session.devices.devices["plate-1"].x == pytest.approx(6.0)
    assert session.devices.devices["plate-1"].y == pytest.approx(6.0)

    # Manual caretaker test of the wired plate fires an honest attributed signal.
    entities_before = set(session.habitat.entities)
    ack = device_command(session, {"command": "test_device", "device_id": "plate-1",
                                   "player_seq": 5})
    assert ack["status"] == "ok"
    assert [e["source"] for e in ack["events"]] == [CARETAKER_SOURCE, CARETAKER_SOURCE]
    assert ack["events"][0]["event"] == "plate_rising_edge"
    assert ack["events"][1]["event"] == "dispense"
    assert ack["events"][1]["status"] == "dispensed"
    new_entities = set(session.habitat.entities) - entities_before
    assert len(new_entities) == 1
    spawned = session.habitat.entities[next(iter(new_entities))]
    assert spawned.entity_type.value == "food" and spawned.shape.value == "circle"
    assert spawned.color.value == "red"
    assert spawned.affordances.is_edible and spawned.affordances.is_movable
    assert spawned.affordances.nutrition == pytest.approx(0.45)
    assert not spawned.regrows

    # Disconnect by link id, reconnect, then disconnect by endpoints.
    ack = device_command(session, {"command": "disconnect_devices", "link_id": "link-1",
                                   "player_seq": 6})
    assert ack["status"] == "ok" and ack["link"]["id"] == "link-1"
    assert session.devices.links == {}
    device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                             "target_id": "dispenser-1", "player_seq": 7})
    ack = device_command(session, {"command": "disconnect_devices", "source_id": "plate-1",
                                   "target_id": "dispenser-1", "player_seq": 8})
    assert ack["status"] == "ok" and ack["link"]["source_id"] == "plate-1"

    # Removing a device cascades its attached links.
    device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                             "target_id": "dispenser-1", "player_seq": 9})
    ack = device_command(session, {"command": "remove_device", "device_id": "plate-1",
                                   "player_seq": 10})
    assert ack["status"] == "ok"
    assert set(session.devices.devices) == {"dispenser-1"}
    assert session.devices.links == {}


def test_invalid_device_commands_are_rejected():
    session = scripted_session()
    device_command(session, {"command": "place_device", "kind": "pressure_plate",
                             "x": 5.0, "y": 5.0, "player_seq": 1})
    device_command(session, {"command": "place_device", "kind": "berry_dispenser",
                             "x": 8.0, "y": 5.0, "player_seq": 2})

    # Out-of-bounds placements are rejected without mutating the graph.
    for bad_x, bad_y in ((-0.5, 5.0), (5.0, -1.0), (999.0, 5.0), (5.0, 999.0)):
        ack = device_command(session, {"command": "place_device", "kind": "pressure_plate",
                                       "x": bad_x, "y": bad_y, "player_seq": 3})
        assert ack["status"] == "error" and "bounds" in ack["message"], ack
    ack = device_command(session, {"command": "move_device", "device_id": "dispenser-1",
                                   "x": 999.0, "y": 5.0, "player_seq": 4})
    assert ack["status"] == "error" and "bounds" in ack["message"]
    assert set(session.devices.devices) == {"plate-1", "dispenser-1"}

    # Unknown device kinds never parse.
    with pytest.raises(ValueError, match="place_device kind"):
        parse_player_command({"command": "place_device", "kind": "gate", "x": 1.0, "y": 1.0})
    with pytest.raises(ValueError, match="Unknown command"):
        parse_player_command({"command": "detonate_device"})

    # Wrong endpoint types: a dispenser cannot source, a plate cannot receive.
    ack = device_command(session, {"command": "connect_devices", "source_id": "dispenser-1",
                                   "target_id": "plate-1", "player_seq": 5})
    assert ack["status"] == "error" and "pressure plates" in ack["message"]
    device_command(session, {"command": "place_device", "kind": "pressure_plate",
                              "x": 10.0, "y": 5.0, "player_seq": 6})
    ack = device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                                   "target_id": "plate-2", "player_seq": 7})
    assert ack["status"] == "error" and "berry dispensers" in ack["message"]
    # Self-links are rejected at parse time.
    with pytest.raises(ValueError, match="itself"):
        parse_player_command({"command": "connect_devices", "source_id": "plate-1",
                              "target_id": "plate-1"})

    # Unknown ids and duplicate links are rejected.
    device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                             "target_id": "dispenser-1", "player_seq": 8})
    ack = device_command(session, {"command": "connect_devices", "source_id": "plate-1",
                                   "target_id": "dispenser-1", "player_seq": 9})
    assert ack["status"] == "error" and "already wired" in ack["message"]
    for payload in ({"command": "connect_devices", "source_id": "plate-9",
                     "target_id": "dispenser-1"},
                    {"command": "connect_devices", "source_id": "plate-1",
                     "target_id": "dispenser-9"},
                    {"command": "move_device", "device_id": "plate-9", "x": 1.0, "y": 1.0},
                    {"command": "remove_device", "device_id": "plate-9"},
                    {"command": "test_device", "device_id": "plate-9"},
                    {"command": "disconnect_devices", "link_id": "link-9"}):
        ack = device_command(session, {**payload, "player_seq": 10})
        assert ack["status"] == "error", payload

    # Unknown presets are rejected at parse time; the known preset loads a
    # wired pair.
    for bad_preset in ("mega_factory", "nope"):
        with pytest.raises(ValueError, match="load_device_preset"):
            parse_player_command({"command": "load_device_preset", "preset": bad_preset})
    ack = device_command(session, {"command": "load_device_preset", "player_seq": 12})
    assert ack["status"] == "ok"
    assert ack["preset"] == "starter_contraption"
    assert ack["plate_id"] in session.devices.devices
    assert ack["dispenser_id"] in session.devices.devices
    kinds = sorted(device["kind"] for device in
                   [session.devices.devices[i].to_dict()
                    for i in session.devices.devices])
    assert kinds == [DISPENSER_KIND, PLATE_KIND]
    assert len(session.devices.links) == 1
    link = next(iter(session.devices.links.values()))
    assert link.source_id == ack["plate_id"] and link.target_id == ack["dispenser_id"]
    preset_plate = session.devices.devices[ack["plate_id"]]
    assert 0 < preset_plate.x < session.habitat.width
    assert 0 < preset_plate.y < session.habitat.height

    # Clear removes everything.
    ack = device_command(session, {"command": "clear_devices", "player_seq": 13})
    assert ack["status"] == "ok"
    assert session.devices.devices == {} and session.devices.links == {}


def test_starter_contraption_preset_settles_onto_layered_surfaces():
    session = scripted_session(profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    ack = device_command(session, {"command": "load_device_preset", "player_seq": 1})
    assert ack["status"] == "ok"
    plate = session.devices.devices[ack["plate_id"]]
    dispenser = session.devices.devices[ack["dispenser_id"]]
    link = session.devices.links[ack["link_id"]]
    assert (link.source_id, link.target_id) == (plate.id, dispenser.id)
    # Both devices sit cleanly on a real habitat surface near the nest/meadow.
    assert session.habitat.topology is not None
    for device in (plate, dispenser):
        assert 0.5 <= device.x <= session.habitat.width - 0.5
        assert 0.5 <= device.y <= session.habitat.height - 0.5
        best = min(session.habitat.topology.surfaces.values(),
                   key=lambda s: s.distance_to_point(Vec2D(device.x, device.y)))
        assert best.distance_to_point(Vec2D(device.x, device.y)) <= 0.05


# --- Autonomous traversal vs unlinked sham control -------------------------

def test_autonomous_traversal_triggers_dispenser_with_honest_attribution():
    session = scripted_session()
    plate, dispenser = build_contraption(session)
    entities_before = set(session.habitat.entities)

    traversal_sequence(session, plate)

    edges = edge_events(session)
    dispenses = dispense_events(session)
    # Two honest rising edges (the debounced re-entry produced no signal).
    assert len(edges) == 2 and len(dispenses) == 2
    # Honest attribution: real occupancy, named actors, never caretaker tests.
    assert all(e["source"] == AUTONOMOUS_SOURCE for e in edges + dispenses)
    assert all(e["actor_ids"] == ["mochi-1"] for e in edges + dispenses)
    assert all(e["device_id"] == plate.id for e in edges)
    assert all(e["device_id"] == dispenser.id for e in dispenses)
    assert all(e["triggered_by"] == plate.id for e in dispenses)
    assert [e["status"] for e in dispenses] == ["dispensed", "dispensed"]
    # Two ordinary real edible berries spawned on the surface.
    spawned_ids = {e["entity_id"] for e in dispenses}
    assert len(spawned_ids) == 2
    for eid in spawned_ids:
        entity = session.habitat.entities[eid]
        assert entity.entity_type.value == "food"
        assert entity.shape.value == "circle" and entity.color.value == "red"
        assert entity.affordances.is_edible and entity.affordances.is_movable
        assert entity.affordances.nutrition == pytest.approx(0.45)
        assert not entity.regrows
        assert 0.5 <= entity.position.x <= session.habitat.width - 0.5
        assert 0.5 <= entity.position.y <= session.habitat.height - 0.5
    assert set(session.habitat.entities) - entities_before == spawned_ids
    assert dispenser.stock == 4 and dispenser.dispensed_count == 2
    assert plate.trigger_count == 2


def test_unlinked_sham_control_dispenses_nothing_under_matched_occupancy():
    linked = scripted_session()
    sham = scripted_session()
    linked_plate, linked_dispenser = build_contraption(linked, link=True)
    sham_plate, sham_dispenser = build_contraption(sham, link=False)
    sham_entities_before = set(sham.habitat.entities)

    traversal_sequence(linked, linked_plate)
    traversal_sequence(sham, sham_plate)

    # Identical occupancy, no wiring: the sham plate still senses the creature
    # (the occupancy signal is real) but nothing is dispensed and no berry
    # appears.
    assert len(edge_events(sham)) == 2
    assert all(e["source"] == AUTONOMOUS_SOURCE for e in edge_events(sham))
    assert dispense_events(sham) == []
    assert set(sham.habitat.entities) == sham_entities_before
    assert sham_dispenser.stock == 6 and sham_dispenser.dispensed_count == 0
    # The causal link is the ONLY difference: the two dispensed berries.
    assert len(dispense_events(linked)) == 2
    # No silent physiological credit: nobody ate, so hunger and energy are
    # identical whether or not the machine dispensed berries. (Curiosity may
    # differ honestly: the spawned berries are real perceivable novelty.)
    for a, b in zip(linked.runtime.actors, sham.runtime.actors):
        assert a.state.body_state.hunger == b.state.body_state.hunger
        assert a.state.body_state.energy == b.state.body_state.energy


def test_manual_test_is_attributed_separately_from_occupancy():
    session = scripted_session()
    plate, dispenser = build_contraption(session)
    # Autonomous crossing first.
    creature = session.runtime.actors[0].state
    creature.position = Vec2D(plate.x, plate.y)
    session.step()
    assert [e["source"] for e in session.device_events] == \
        [AUTONOMOUS_SOURCE, AUTONOMOUS_SOURCE]
    # A caretaker test of the same plate is honestly labelled, with no actors.
    ack = device_command(session, {"command": "test_device", "device_id": plate.id,
                                   "player_seq": 1})
    assert ack["status"] == "ok"
    test_events = ack["events"]
    assert [e["source"] for e in test_events] == [CARETAKER_SOURCE, CARETAKER_SOURCE]
    assert all(e["actor_ids"] == [] for e in test_events)
    # The manual test consumed the debounce window: an immediate re-crossing
    # inside it produces no further autonomous signal.
    events_before = len(session.device_events)
    creature.position = off_plate_position(session, plate)
    session.step()
    creature.position = Vec2D(plate.x, plate.y)
    session.step_physics(0.2)
    assert len([e for e in list(session.device_events)[events_before:]
                if e["event"] == "plate_rising_edge"]) == 0


# --- Cooldown and finite stock ----------------------------------------------

def test_cooldown_and_finite_stock_are_enforced():
    session = scripted_session()
    _, dispenser = build_contraption(session, link=False)
    habitat = session.habitat
    events = []
    # Manual caretaker tests: the first dispenses, a trigger inside the 6s
    # cooldown window is honestly blocked, then the stock drains to zero and
    # the dispenser reports empty instead of inventing berries.
    for sim_clock in (0.0, 3.0, 6.0, 13.0, 20.0, 27.0, 34.0, 41.0):
        events.extend(session.devices.manual_test(dispenser.id, habitat, sim_clock))
    statuses = [e["status"] for e in events]
    assert statuses == ["dispensed", "cooldown"] + ["dispensed"] * 5 + ["empty"]
    assert [e["stock"] for e in events] == [5, 5, 4, 3, 2, 1, 0, 0]
    assert dispenser.stock == 0 and dispenser.dispensed_count == 6
    assert dispenser.next_ready_sim == pytest.approx(34.0 + 6.0)
    # No entity ever appeared for the blocked or empty triggers.
    assert all(e["entity_id"] is None
               for e in events if e["status"] != "dispensed")

    # A wired plate edge obeys the same gates deterministically.
    plate = session.devices.place_device(PLATE_KIND, dispenser.x + 2.0, dispenser.y,
                                         habitat)
    session.devices.connect(plate.id, dispenser.id)
    creature = session.runtime.actors[0].state
    creature.position = Vec2D(plate.x, plate.y)
    entities_before = set(habitat.entities)
    session.step()
    assert len(edge_events(session)) == 1
    assert dispense_events(session)[-1]["status"] == "empty"
    assert dispenser.dispensed_count == 6
    assert set(habitat.entities) == entities_before


# --- Zero neural leakage -----------------------------------------------------

def test_devices_never_leak_into_observation():
    session = scripted_session()
    plate, dispenser = build_contraption(session)
    creature = session.runtime.actors[0].state
    creature.position = Vec2D(plate.x, plate.y)
    session.step()
    dispensed_id = dispense_events(session)[0]["entity_id"]

    observation = session.runtime.observation_for(session.runtime.actors[0])
    payload = json.dumps(observation.to_dict())
    # The devices and their wiring are invisible to the organism.
    for device_id in (plate.id, dispenser.id):
        assert device_id not in payload
    assert "pressure_plate" not in payload and "berry_dispenser" not in payload
    assert "plate" not in payload and "dispenser" not in payload
    perceived_ids = {e.id for e in observation.perceived_entities}
    assert plate.id not in perceived_ids and dispenser.id not in perceived_ids
    # The dispensed berry IS an ordinary observable world entity.
    assert dispensed_id in perceived_ids
    # The frontend view carries the authoritative device state for the player.
    state = session.get_world_state()
    assert isinstance(state, WorldState)
    view = state.to_dict()["devices"]
    assert {d["id"] for d in view["devices"]} == {plate.id, dispenser.id}
    assert view["links"][0]["source_id"] == plate.id
    assert any(d["stock"] == 5 for d in view["devices"] if d["kind"] == DISPENSER_KIND)
    assert any(e["event"] == "dispense" for e in view["recent_events"])


def test_legacy_worldstate_omits_devices_and_parser_rejects_actor_targets():
    # A WorldState without devices keeps its exact legacy wire shape.
    from mochi.terrarium.protocol import CaretakerView, MochlingStateView
    state = WorldState(
        tick=0, sim_time=0.0, is_paused=False, speed_multiplier=1.0,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 8.0, "y": 6.0, "radius": 2.0},
        entities=[], mochling=MochlingStateView(
            position={"x": 1.0, "y": 1.0}, heading=0.0,
            action={"verb": "wait", "target_id": None}, action_status="success",
            body={"energy": 1.0, "hunger": 0.0, "fatigue": 0.0, "curiosity": 0.5},
            working_state={}, appearance={}),
        player=CaretakerView())
    assert "devices" not in state.to_dict()
    # And a population frame always carries the (possibly empty) device view.
    session = scripted_session()
    view = session.get_world_state().to_dict()
    assert view["devices"]["devices"] == [] and view["devices"]["links"] == []
    # Device commands never accept an actor target.
    with pytest.raises(ValueError, match="does not support mochling_id"):
        parse_player_command({"command": "place_device", "kind": "pressure_plate",
                              "x": 1.0, "y": 1.0, "mochling_id": "mochi-1"})


# --- Persistence: save/load round trip and legacy saves ----------------------

def _save_session_bundle(session, path=None, *, with_devices=True):
    kwargs = dict(seed=session.seed, simulation_time=session.simulation_time,
                  is_paused=session.is_paused,
                  speed_multiplier=session.speed_multiplier,
                  last_applied_player_seq=session.last_applied_player_seq)
    if with_devices:
        kwargs["devices"] = session.devices.to_dict()
    if path is None:
        return PopulationSaveManager.save_to_dict(session.runtime, **kwargs)
    return PopulationSaveManager.save_to_file(path, session.runtime, **kwargs)


def exercised_session(seed=7):
    """One deterministic construction-and-play script."""
    session = scripted_session(seed=seed)
    plate, dispenser = build_contraption(session)
    creature = session.runtime.actors[0].state
    creature.position = Vec2D(plate.x, plate.y)
    session.step()
    session.devices.manual_test(dispenser.id, session.habitat,
                                session.habitat.sim_clock + 7.0)
    creature.position = off_plate_position(session, plate)
    session.step()
    return session


def continue_play(session):
    """Post-boundary play: a blocked re-entry, then a cooldown-gated edge."""
    plate = session.devices.devices["plate-1"]
    creature = session.runtime.actors[0].state
    creature.position = Vec2D(plate.x, plate.y)
    session.step()                    # re-entry inside the debounce: no signal
    creature.position = off_plate_position(session, plate)
    session.step()
    creature.position = Vec2D(plate.x, plate.y)
    session.step()                    # honest edge; dispense cooldown-blocked


def test_save_load_round_trip_preserves_devices_links_stock_and_cooldown(tmp_path):
    first = exercised_session(seed=7)
    saved = _save_session_bundle(first)
    assert saved["devices"] == first.devices.to_dict()
    assert len(saved["devices"]["devices"]) == 2
    assert len(saved["devices"]["links"]) == 1

    second = scripted_session(seed=7)
    meta = PopulationSaveManager.restore_population(copy.deepcopy(saved), second.runtime)
    assert meta["devices"] == saved["devices"]
    second._apply_load_meta(meta)
    # Devices, links, stock, cooldown, counters and signal state all survive.
    assert second.devices.to_dict() == first.devices.to_dict()
    assert second.devices.devices["dispenser-1"].stock == 4
    assert second.devices.devices["dispenser-1"].next_ready_sim == \
        pytest.approx(first.devices.devices["dispenser-1"].next_ready_sim)
    assert second.devices.devices["dispenser-1"].next_ready_sim == \
        pytest.approx(0.4 + 7.0 + 6.0)
    assert second.devices.devices["plate-1"].trigger_count == 1
    assert second.devices.devices["plate-1"].active is False
    assert second.devices.devices["plate-1"].occupied_by == []

    # Exact continuation: identical device futures after the save boundary.
    first_events_before = len(first.device_events)
    continue_play(first)
    continue_play(second)
    assert [d.to_dict() for d in second.devices.devices.values()] == \
        [d.to_dict() for d in first.devices.devices.values()]
    assert list(second.device_events) == list(first.device_events)[first_events_before:]


def test_session_save_world_and_load_world_commands_round_trip(tmp_path):
    first = exercised_session(seed=7)
    path = tmp_path / "contraption.json"
    ack = first.dispatch_command({"command": "save_world", "filepath": str(path),
                                  "player_seq": 1})
    assert ack["status"] == "ok"
    assert json.loads(path.read_text())["devices"] == first.devices.to_dict()

    second = scripted_session(seed=7)
    ack = second.dispatch_command({"command": "load_world", "filepath": str(path),
                                   "player_seq": 1})
    assert ack["status"] == "ok"
    assert second.devices.to_dict() == first.devices.to_dict()
    # The loaded graph keeps working: continued play produces identical
    # device futures and identical fresh audit events.
    first_events_before = len(first.device_events)
    continue_play(first)
    continue_play(second)
    assert list(second.device_events) == list(first.device_events)[first_events_before:]
    assert [d.to_dict() for d in second.devices.devices.values()] == \
        [d.to_dict() for d in first.devices.devices.values()]
    # reset_world clears the construction cleanly.
    second.reset_world()
    assert second.devices.devices == {} and second.devices.links == {}
    assert list(second.device_events) == []


def test_legacy_save_without_devices_loads_cleanly(tmp_path):
    first = exercised_session(seed=7)
    path = tmp_path / "legacy.json"
    # A save written by the previous format: no `devices` key at all.
    _save_session_bundle(first, path, with_devices=False)
    assert "devices" not in json.loads(path.read_text())

    second = scripted_session(seed=7)
    ack = second.dispatch_command({"command": "load_world", "filepath": str(path),
                                   "player_seq": 1})
    assert ack["status"] == "ok"
    # The honest legacy default: an empty device graph, fully playable.
    assert second.devices.devices == {} and second.devices.links == {}
    assert isinstance(second.devices, DeviceGraph)
    second.step()
    assert second.get_world_state().to_dict()["devices"]["devices"] == []
    # And the loaded session still accepts fresh constructions.
    ack = device_command(second, {"command": "load_device_preset", "player_seq": 2})
    assert ack["status"] == "ok"
    assert len(second.devices.devices) == 2 and len(second.devices.links) == 1


def test_malformed_devices_block_rejects_the_whole_save():
    first = exercised_session(seed=7)
    bundle = _save_session_bundle(first)
    live_positions = [Vec2D(a.state.position.x, a.state.position.y)
                      for a in first.runtime.actors]
    ambient_python, ambient_torch = random.getstate(), torch.get_rng_state().clone()

    corrupt_variants = (
        {"devices": "nope"},
        {"devices": {"devices": "nope"}},
        {"devices": {"devices": [{"kind": "wormhole", "id": "w", "x": 1, "y": 1}]}},
        {"devices": {"devices": [{"kind": PLATE_KIND, "id": "p", "x": 1, "y": 1,
                                  "radius": -1.0}]}},
        {"devices": {"devices": [{"kind": PLATE_KIND, "id": "p", "x": 1, "y": 1},
                                 {"kind": PLATE_KIND, "id": "p", "x": 2, "y": 1}]}},
        {"devices": {"devices": [], "links": [{"id": "l", "source_id": "ghost",
                                               "target_id": "boo"}]}},
        {"devices": {"devices": [{"kind": DISPENSER_KIND, "id": "d", "x": 1, "y": 1,
                                  "stock": 9, "max_stock": 6}]}},
    )
    for corrupt in corrupt_variants:
        broken = copy.deepcopy(bundle)
        broken.update(copy.deepcopy(corrupt))
        with pytest.raises(ValueError):
            PopulationSaveManager.restore_population(broken, first.runtime)
    # A dangling link (target device removed) is corruption too.
    broken = copy.deepcopy(bundle)
    broken["devices"]["devices"] = [d for d in broken["devices"]["devices"]
                                    if d["kind"] != DISPENSER_KIND]
    with pytest.raises(ValueError):
        PopulationSaveManager.restore_population(broken, first.runtime)

    # Nothing live moved: world, actors and ambient RNG untouched.
    assert [a.state.position for a in first.runtime.actors] == live_positions
    assert random.getstate() == ambient_python
    assert torch.equal(torch.get_rng_state(), ambient_torch)


# --- Determinism -------------------------------------------------------------

def test_fixed_seed_headless_replay_is_identical():
    def run(seed):
        session = exercised_session(seed=seed)
        continue_play(session)
        return ([dict(e) for e in session.device_events],
                session.devices.to_dict(),
                [(a.id, a.state.position.x, a.state.position.y)
                 for a in session.runtime.actors],
                session.habitat.rng.getstate())

    first, second = run(7), run(7)
    assert first == second
    assert first[0] == second[0]
    assert first[1] == second[1]


def test_device_graph_round_trip_serialization_is_exact():
    session = exercised_session(seed=7)
    graph = session.devices
    restored = DeviceGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    assert restored.to_dict() == graph.to_dict()
    # The restored graph continues identically on the same clock.
    habitat = session.habitat
    sim_clock = habitat.sim_clock + 1.0
    before = graph.step(habitat, session.runtime.actors, sim_clock)
    after = restored.step(habitat, session.runtime.actors, sim_clock)
    assert before == after == []
    for malformed in ({"devices": [{"kind": "wormhole", "id": "w", "x": 0, "y": 0}]},
                      {"devices": [{"kind": PLATE_KIND, "id": "p", "x": 0, "y": 0},
                                   {"kind": PLATE_KIND, "id": "p", "x": 1, "y": 0}]},
                      {"devices": [{"kind": DISPENSER_KIND, "id": "d", "x": 0, "y": 0,
                                    "stock": 9, "max_stock": 6}]}):
        with pytest.raises(ValueError):
            DeviceGraph.from_dict(malformed)

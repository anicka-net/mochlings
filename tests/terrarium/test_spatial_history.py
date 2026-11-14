"""Tests for the passive spatial history recorder.

The recorder is an observer: it must be off by default, must not change a single
decision, must not touch the Python or Torch RNG, must be reproducible from the
same events, must stay bounded, and must never merge two timelines. These tests
drive the real population runtime on CPU and compare recording-on against
recording-off runs, plus unit-level checks of the event semantics.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from mochi.terrarium import spatial_history as sh
from mochi.terrarium.day_cycle import CARE_PROFILE_COZY_V2
from mochi.terrarium.population_session import PopulationSession

HABITAT_PROFILE = "layered_habitat"
DECISIONS = 12
REPO_ROOT = Path(__file__).resolve().parents[2]


def _session(record_history: bool, *, max_events: int = 4096,
             log_dir: Path | None = None,
             checkpoint_path: Path | None = None) -> PopulationSession:
    session = PopulationSession(
        seed=81, count=2, habitat_profile=HABITAT_PROFILE, family_demo=True,
        record_history=record_history, history_max_events=max_events,
        checkpoint_path=checkpoint_path)
    session.runtime.family.care_profile = CARE_PROFILE_COZY_V2
    return session


def _prepare(session: PopulationSession) -> None:
    seq = session.last_applied_player_seq
    for command in ("pause", "step", "step"):
        seq += 1
        ack = session.dispatch_command({"command": command, "player_seq": seq})
        assert ack.get("status") == "ok", ack
    seq += 1
    ack = session.dispatch_command({"command": "pair_mochlings", "player_seq": seq,
                                    "parent_a": "mochi-1", "parent_b": "mochi-2"})
    assert ack.get("status") == "ok", ack
    for _ in range(22):
        seq += 1
        session.dispatch_command({"command": "step", "player_seq": seq})
    seq += 1
    ack = session.dispatch_command({"command": "resume", "player_seq": seq})
    assert ack.get("status") == "ok", ack


def _decisions(session: PopulationSession) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    for _ in range(DECISIONS):
        session.step(force_step=True)
        for actor_id, audit in session.runtime.last_step_audits.items():
            executed = audit["executed_action"]
            out.setdefault(actor_id, []).append((
                audit["tick"],
                (audit["proposed_action"] or {}).get("verb"),
                executed.get("verb"), executed.get("target_id"), executed.get("status"),
                json.dumps((audit["model_inputs"] or {}).get("raw_verb_probs"), sort_keys=True),
                json.dumps((audit["model_inputs"] or {}).get("post_mask_verb_probs"), sort_keys=True),
                audit["body_state"]["energy"],
            ))
    return out


def _positions(session: PopulationSession) -> dict[str, tuple]:
    return {actor.id: (round(actor.state.position.x, 6), round(actor.state.position.y, 6))
            for actor in session.runtime.actors}


# -- off by default ---------------------------------------------------------

def test_history_is_off_by_default_and_absent_from_the_contract():
    session = _session(record_history=False)
    assert session.history is None
    assert session.history_snapshot() is None
    with pytest.raises(ValueError):
        session.dump_history("/tmp/unused-history.json")


# -- decision and RNG equivalence ------------------------------------------

def test_recording_changes_no_decision_between_actors():
    off = _session(record_history=False)
    on = _session(record_history=True)
    for session in (off, on):
        _prepare(session)
    assert _decisions(off) == _decisions(on)
    assert _positions(off) == _positions(on)


def test_recording_consumes_no_randomness():
    off = _session(record_history=False)
    on = _session(record_history=True)
    for session in (off, on):
        _prepare(session)
    py_state = random.getstate()
    torch_state = torch.get_rng_state().clone()
    try:
        random.seed(1234)
        torch.manual_seed(1234)
        _decisions(off)
        off_py = random.getstate()
        off_torch = torch.get_rng_state().clone()
        random.setstate(py_state)
        torch.set_rng_state(torch_state)
        random.seed(1234)
        torch.manual_seed(1234)
        _decisions(on)
        assert random.getstate() == off_py
        assert torch.equal(torch.get_rng_state(), off_torch)
    finally:
        random.setstate(py_state)
        torch.set_rng_state(torch_state)


# -- reproducibility and boundedness ---------------------------------------

def test_history_is_reproducible_from_the_same_events(tmp_path: Path):
    first = _session(record_history=True)
    second = _session(record_history=True)
    for session in (first, second):
        _prepare(session)
        _decisions(session)
    a = first.dump_history(tmp_path / "a.json").read_text()
    b = second.dump_history(tmp_path / "b.json").read_text()
    assert a == b
    payload = json.loads(a)
    assert payload["schema"] == sh.HISTORY_SCHEMA
    assert payload["events"], "the recorder must have recorded events"


def test_history_is_bounded_and_reports_dropped_events():
    session = _session(record_history=True, max_events=25)
    _prepare(session)
    _decisions(session)
    history = session.history
    assert len(history.events) <= 25
    assert history.total_events > 25
    assert history.dropped_events == history.total_events - len(history.events)


def test_grid_counters_are_bounded_by_the_habitat():
    session = _session(record_history=True)
    _prepare(session)
    _decisions(session)
    snapshot = session.history_snapshot()
    cells = [row["cell"] for row in snapshot["categories"]["actor_activity"]["cells"]]
    assert len(cells) <= 36 * 14
    assert all(len(cell) == 2 for cell in cells)


# -- event semantics --------------------------------------------------------

def test_categories_are_reported_separately_and_never_scored():
    session = _session(record_history=True)
    _prepare(session)
    _decisions(session)
    snapshot = session.history_snapshot()
    assert set(snapshot["categories"]) == {
        "actor_activity", "resource_availability", "resource_use",
        "object_history", "caretaker_activity", "family"}
    for forbidden in ("score", "garden", "territory", "tradition", "role", "intent"):
        assert forbidden not in json.dumps(snapshot).lower()


def test_actor_events_record_what_physically_happened_not_intent():
    history = sh.SpatialHistory()
    audits = {"mochi-1": {
        "tick": 10, "timeline_epoch": 1,
        "world_state": {
            "entities": {}, "nest_pos": {"x": 0.0, "y": 0.0},
            "actors": {"mochi-1": {"position": {"x": 3.0, "y": 12.0}}},
            "caretaker": {"position": {"x": 1.0, "y": 1.0},
                          "last_applied_player_seq": 0},
            "care_events": [],
        },
        "executed_action": {"verb": "wait", "target_id": None,
                            "status": "rejected_out_of_range", "source": "controller"},
    }}
    history.observe(audits)
    event = history.events[-1]
    assert event["kind"] == sh.ACTOR_ACTIVITY
    # The executed action and its status are recorded; no verb the model proposed
    # is available here, and no intention is inferred.
    assert event["verb"] == "wait"
    assert event["status"] == "rejected_out_of_range"
    assert "proposed" not in json.dumps(event).lower()


def test_resource_use_requires_a_real_eat_of_an_edible_entity():
    """Effects are attributed to the boundary at which the action was executed.

    An audit carries the *pre-action* world and the actions executed at that
    boundary, so a consumption shows up as an entity missing from the NEXT audit.
    The recorder therefore attributes the disappearance to the earlier tick's
    executed actions, and only an `eat` on an edible entity counts as resource use.
    """
    berry = {"position": {"x": 2.0, "y": 2.0}, "entity_type": "food",
             "affordances": {"is_edible": True, "nutrition": 0.4},
             "shape": "circle", "color": "red"}
    base = {"nest_pos": {"x": 0.0, "y": 0.0},
            "actors": {"mochi-1": {"position": {"x": 0.0, "y": 0.0}}},
            "caretaker": {"position": {"x": 9.0, "y": 9.0}, "last_applied_player_seq": 0},
            "care_events": []}

    def observe(history, tick, entities, verb, status="success"):
        history.observe({"mochi-1": {
            "tick": tick, "timeline_epoch": 1,
            "world_state": {**base, "entities": entities},
            "executed_action": {"verb": verb, "target_id": "berry",
                                "status": status, "source": "controller"},
            # The runtime always reports what the body gained; only a positive gain
            # is a meal, so a synthetic success must say so too.
            "outcome": {"nutrition_gained": 0.4 if verb == "eat" else 0.0}}})

    # A push that removes the entity is an object movement, never a meal.
    pushed = sh.SpatialHistory()
    observe(pushed, 10, {"berry": berry}, "push")
    observe(pushed, 11, {}, "wait")
    assert sh.events_of_kind(pushed.events, sh.RESOURCE_USE) == []
    assert sh.events_of_kind(pushed.events, sh.OBJECT_MOVEMENT)

    # A real executed eat on an edible entity is a resource-use event, recorded at
    # the tick of the eating decision and at the entity's own position.
    eaten = sh.SpatialHistory()
    observe(eaten, 10, {"berry": berry}, "eat")
    observe(eaten, 11, {}, "wait")
    uses = sh.events_of_kind(eaten.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["tick"] == 10
    assert uses[0]["nutrition"] == pytest.approx(0.4)
    assert uses[0]["position"] == {"x": 2.0, "y": 2.0}
    assert uses[0]["actor_id"] == "mochi-1"


def test_timeline_epoch_change_starts_a_new_window_and_never_merges():
    history = sh.SpatialHistory()
    base = {"entities": {}, "nest_pos": {"x": 0.0, "y": 0.0},
            "actors": {"mochi-1": {"position": {"x": 1.0, "y": 1.0}}},
            "caretaker": {"position": {"x": 9.0, "y": 9.0}, "last_applied_player_seq": 0},
            "care_events": []}
    for tick, epoch in ((5, 1), (6, 1), (5, 2), (6, 2)):
        history.observe({"mochi-1": {
            "tick": tick, "timeline_epoch": epoch, "world_state": base,
            "executed_action": {"verb": "wait", "target_id": None,
                                "status": "success", "source": "controller"}}})
    assert len(history.windows) == 1
    assert history.windows[0]["epoch"] == 1
    assert history.windows[0]["last_tick"] == 6
    snapshot = history.snapshot()
    assert snapshot["window"]["epoch"] == 2
    assert snapshot["window"]["first_tick"] == 5
    # Only the second timeline's two events remain in the live window.
    assert len(history.events) == 2


def test_game_save_does_not_carry_the_history():
    session = _session(record_history=True)
    _prepare(session)
    _decisions(session)
    saved = session.runtime and __import__(
        "mochi.terrarium.population_persistence", fromlist=["PopulationSaveManager"])
    data = saved.PopulationSaveManager.save_to_dict(
        session.runtime, seed=81, simulation_time=session.simulation_time,
        is_paused=True, speed_multiplier=1.0,
        last_applied_player_seq=session.last_applied_player_seq)
    # `decision_history` is the pre-existing per-actor cognition field; the spatial
    # history must not add anything of its own to the save.
    assert "spatial_history" not in json.dumps(data).lower()
    assert sh.HISTORY_SCHEMA not in json.dumps(data)


# -- attribution correctness -------------------------------------------------

def _audit(tick: int, actor_id: str, verb: str, target: str | None,
           status: str = "success", source: str = "controller",
           world: dict | None = None, epoch: int = 1,
           nutrition_gained: float | None = None) -> dict:
    """One audit row, shaped like the runtime's own.

    `nutrition_gained` mirrors what the body actually gained: the recorder treats a
    zero-gain eat as not-a-meal, so a synthetic success without a gain would be
    rejected on purpose. It defaults to the target's nutrition when the target is
    the standard berry.
    """
    if nutrition_gained is None:
        nutrition_gained = 0.4 if verb == "eat" and status == "success" else 0.0
    return {"tick": tick, "timeline_epoch": epoch, "mochling_id": actor_id,
            "world_state": world or _world(), "executed_action":
            {"verb": verb, "target_id": target, "status": status, "source": source},
            "outcome": {"nutrition_gained": nutrition_gained}}


def _world(entities: dict | None = None, actors: dict | None = None,
           care_events: list | None = None) -> dict:
    return {"entities": entities or {},
            "actors": actors or {"mochi-1": {"position": {"x": 1.0, "y": 1.0}}},
            "nest_pos": {"x": 0.0, "y": 0.0},
            "caretaker": {"position": {"x": 9.0, "y": 9.0}, "last_applied_player_seq": 0},
            "care_events": care_events or []}


def _berry(nutrition: float = 0.4) -> dict:
    return {"position": {"x": 2.0, "y": 2.0}, "entity_type": "food",
            "affordances": {"is_edible": True, "nutrition": nutrition},
            "shape": "circle", "color": "red", "id": "berry"}


def test_two_actors_targeting_one_berry_attribute_to_the_successful_eater_only():
    """Regression: the old attributor stored the LAST actor whose verb targeted the
    entity, so a failed second eater could steal the meal.

    Boundary 10: mochi-1 eats successfully, mochi-2 also proposes eat on the same
    entity and is rejected (the entity is consumed in the same boundary). The
    consumption seen at boundary 11 must be mochi-1's, never mochi-2's.
    """
    history = sh.SpatialHistory()
    # Boundary 10: the berry is still in the pre-action snapshot; both actors act,
    # mochi-1 successfully, mochi-2 rejected (the berry is already gone by then).
    history.observe({"mochi-1": _audit(10, "mochi-1", "eat", "berry", "success",
                                       world=_world({"berry": _berry()})),
                     "mochi-2": _audit(10, "mochi-2", "eat", "berry",
                                       "rejected_not_edible",
                                       world=_world({"berry": _berry()},
                                                    actors={"mochi-1": {"position": {"x": 1.0, "y": 1.0}},
                                                            "mochi-2": {"position": {"x": 9.0, "y": 2.0}}}))})
    # Boundary 11: the berry is gone; the effect belongs to boundary 10's actions.
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None, world=_world()),
                     "mochi-2": _audit(11, "mochi-2", "wait", None, world=_world())})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["actor_id"] == "mochi-1"
    assert uses[0]["ambiguous"] is False
    assert uses[0]["source"] == "controller"
    # Exactly one consumption is counted, no matter how many actors tried.
    assert history.snapshot()["categories"]["resource_use"]["nutrition_consumed"] == pytest.approx(0.4)


def test_two_successful_eaters_on_one_entity_are_marked_ambiguous_not_guessed():
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()}))})
    history.observe({"mochi-1": _audit(11, "mochi-1", "eat", "berry", "success",
                                       world=_world({"berry": _berry()})),
                     "mochi-2": _audit(11, "mochi-2", "eat", "berry", "success",
                                       world=_world({"berry": _berry()}))})
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None, world=_world())})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["actor_id"] is None
    assert uses[0]["ambiguous"] is True
    assert uses[0]["candidate_actors"] == ["mochi-1", "mochi-2"]
    assert uses[0]["source"] == "ambiguous"


def test_a_disappearing_edible_entity_without_a_successful_eat_is_not_a_meal():
    """No successful eat means no eater; the event says the object left and why."""
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()}))})
    # mochi-1 tries to eat and fails at boundary 10; the berry is gone by boundary 11
    # for another reason, so the change cannot be attributed to that failed eat.
    history.observe({"mochi-1": _audit(10, "mochi-1", "eat", "berry",
                                       "rejected_out_of_range",
                                       world=_world({"berry": _berry()}))})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None, world=_world())})
    assert sh.events_of_kind(history.events, sh.RESOURCE_USE) == []
    departures = [event for event in sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT)
                  if event.get("departed")]
    assert len(departures) == 1
    assert departures[0]["cause"] == "unattributed"
    assert departures[0]["actor_id"] is None
    assert departures[0]["ambiguous"] is False


def test_a_caretaker_hand_feed_is_recorded_as_a_caretaker_resource_use():
    """A hand-feed consumes real food, but it is not the creature's neural action."""
    history = sh.SpatialHistory()
    berry = _berry()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": berry}))})
    care_event = {"kind": "hand_feed", "source": "caretaker", "mochling_id": "mochi-1",
                  "entity_id": "berry", "nutrition": 0.4, "tick": 10}
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world(care_events=[care_event]))})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["actor_id"] == "mochi-1"
    assert uses[0]["source"] == "caretaker"
    assert uses[0]["nutrition"] == pytest.approx(0.4)
    # A caretaker feed is still food that was consumed, and it is counted once.
    assert history.snapshot()["categories"]["resource_use"]["nutrition_consumed"] == pytest.approx(0.4)


def test_a_regrown_entity_is_a_new_arrival_and_never_a_phantom_meal():
    """Consumption plus regrowth between two observations yields one meal and one
    arrival; the regrown entity must not be attributed to anyone."""
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()}))})
    regrown = {"position": {"x": 2.0, "y": 2.0}, "entity_type": "food",
               "affordances": {"is_edible": True, "nutrition": 0.4},
               "shape": "circle", "color": "red", "id": "berry_2"}
    # Boundary 11's snapshot shows the regrown entity; the consumption is the effect
    # of boundary 10's wait, and boundary 12 removes the regrown one.
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world({"berry_2": regrown}))})
    history.observe({"mochi-1": _audit(12, "mochi-1", "eat", "berry_2", "success",
                                       world=_world({"berry_2": regrown}))})
    history.observe({"mochi-1": _audit(13, "mochi-1", "wait", None, world=_world())})
    assert len(sh.events_of_kind(history.events, sh.RESOURCE_USE)) == 1
    arrivals = sh.events_of_kind(history.events, sh.RESOURCE_AVAILABILITY)
    assert len(arrivals) == 1
    assert arrivals[0]["subject_id"] == "berry_2"
    assert arrivals[0]["actor_id"] is None


def test_a_moved_entity_is_attributed_only_to_a_successful_mover():
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()}))})
    moved = dict(_berry())
    moved["position"] = {"x": 3.5, "y": 2.0}
    history.observe({"mochi-1": _audit(11, "mochi-1", "push", "berry",
                                       "rejected_out_of_range",
                                       world=_world({"berry": moved}))})
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None,
                                       world=_world({"berry": moved}))})
    movements = [event for event in sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT)
                 if event.get("arrived") and event.get("moved_from")]
    assert len(movements) == 1
    assert movements[0]["actor_id"] is None
    assert movements[0]["cause"] == "unattributed"


# -- boundedness of the complete recorder ------------------------------------

def test_every_persistent_structure_is_bounded():
    """The advertised boundedness covers the whole recorder, not just the ring."""
    history = sh.SpatialHistory(max_events=4, max_routes=3, max_actors_per_cell=3)
    actors = {f"a{index}": {"position": {"x": float(index), "y": float(index)}}
              for index in range(6)}
    # Walk the actors around so many distinct cell pairs are seen.
    for tick in range(1, 60):
        current = {actor_id: {"position": {"x": float((index + tick) % 12),
                                           "y": float((index * 3 + tick) % 12)}}
                   for index, actor_id in enumerate(sorted(actors))}
        history.observe({actor_id: _audit(tick, actor_id, "wait", None,
                                          world=_world(actors=current),
                                          epoch=1)
                         for actor_id in current})
    # Family events: hundreds of distinct ids, all of which must be forgotten once
    # the runtime's own ring no longer holds them.
    events = [{"id": f"birth-{index}", "kind": "birth", "tick": tick,
               "child_id": f"child-{index}", "parent_ids": ["a0", "a1"],
               "position": {"x": 1.0, "y": 1.0}}
              for index, tick in enumerate(range(60, 200))]
    history.observe({"a0": _audit(200, "a0", "wait", None, world=_world(actors=actors))},
                    family_events=events)
    assert len(history._routes) <= 3
    assert len(history.events) <= 4
    assert len(history._family_seen) <= len(events)
    assert history._grid and all(len(slot["actors"]) <= 3
                                 for slot in history._grid.values())
    # Actor identities not present in the current world are forgotten.
    history.observe({"a0": _audit(201, "a0", "wait", None,
                                  world=_world(actors={"a0": {"position": {"x": 1.0, "y": 1.0}}}))})
    assert set(history._last) <= {"a0", "__caretaker__"}
    for slot in history._grid.values():
        assert set(slot["actors"]) <= {"a0"}


def test_family_events_are_seen_once_and_never_re_emitted():
    history = sh.SpatialHistory()
    events = [{"id": "birth-1", "kind": "birth", "tick": 5, "child_id": "mochi-3",
               "parent_ids": ["mochi-1", "mochi-2"], "position": {"x": 1.0, "y": 1.0}},
              {"id": "birth-2", "kind": "birth", "tick": 9, "child_id": "mochi-4",
               "parent_ids": ["mochi-1", "mochi-2"], "position": {"x": 1.0, "y": 1.0}}]
    for tick in (5, 6, 9, 10):
        history.observe({"mochi-1": _audit(tick, "mochi-1", "wait", None)}, family_events=events)
    emitted = [event["subject_id"] for event in sh.events_of_kind(history.events, sh.FAMILY_EVENT)]
    assert emitted == ["birth-1", "birth-2"]


def test_an_epoch_change_forgets_previous_executed_actions():
    """A new timeline must never attribute its first entity change to the actions of
    the timeline that came before it."""
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()}), epoch=1)})
    # Timeline 1: mochi-1 eats the berry (action recorded, effect not yet observed).
    history.observe({"mochi-1": _audit(11, "mochi-1", "eat", "berry", "success",
                                       world=_world(), epoch=1)})
    # Timeline 2 starts with an empty world: the berry was never on this timeline.
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None,
                                       world=_world(), epoch=2)})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert uses == [], "the previous timeline's eat must not leak into the new one"
    assert sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT) == []


def test_history_dump_carries_world_identity_so_a_file_is_attributable(tmp_path):
    session = _session(record_history=True)
    _prepare(session)
    _decisions(session)
    meta = {"seed": 81, "habitat_profile": HABITAT_PROFILE,
            "checkpoint_id": "mvp-0.11",
            "checkpoint_sha256": session.primary_actor.cognition.brain
            .checkpoint_identity["sha256"]}
    target = session.dump_history(tmp_path / "history.json", meta=meta)
    payload = json.loads(target.read_text())
    assert payload["world"]["seed"] == 81
    assert payload["world"]["habitat_profile"] == HABITAT_PROFILE
    assert payload["world"]["checkpoint_sha256"] == meta["checkpoint_sha256"]
    # The window also names the timeline it belongs to.
    assert payload["epoch"] == session.timeline_epoch
    assert payload["schema"] == sh.HISTORY_SCHEMA


def test_loading_a_save_starts_a_new_window_and_adopts_the_loaded_history():
    """A load opens a new window, and the previous timeline's history is not replayed.

    The first version of this test never stepped the loading session before the load,
    so both the window count and the attribution assertion could not fail. The session
    now steps, the save carries a caretaker feed and a pairing event, and the loaded
    window must (a) hold neither of them, (b) be marked as a new epoch, and (c) keep
    attributing this world's own changes to this world's own actions.
    """
    from mochi.checkpoints import resolve_checkpoint
    from mochi.terrarium.population_persistence import PopulationSaveManager

    recording = _session(record_history=True)
    _prepare(recording)
    _decisions(recording)
    # Give the save some real caretaker history to carry into the loaded world: a
    # genuine hand-feed through the ordinary command path.
    actor_position = recording.runtime.actors[0].state.position
    edible_match = next(((entity_id, entity) for entity_id, entity
                         in recording.habitat.entities.items()
                         if entity.affordances.is_edible
                         and entity.position.distance_to(actor_position) <= 1.4), None)
    if edible_match is None:
        any_edible = next(((entity_id, entity) for entity_id, entity
                           in recording.habitat.entities.items()
                           if entity.affordances.is_edible), None)
        if any_edible is not None:
            food, entity = any_edible
            recording.habitat.move_entity(food, actor_position.x + 0.5, actor_position.y)
        else:
            food = recording.habitat.spawn_entity("food", "circle", "red", actor_position.x + 0.5, actor_position.y)
            entity = recording.habitat.entities[food]
    else:
        food, entity = edible_match
    # The caretaker has to be within hand reach of both the food and the mochling;
    # this is the test placing its own hand between them.
    recording.habitat.caretaker_pos = entity.position
    seq = recording.last_applied_player_seq + 1
    ack = recording.dispatch_command({"command": "hand_feed", "entity_id": food,
                                      "mochling_id": "mochi-1", "player_seq": seq})
    assert ack.get("status") == "ok", ack
    saved = PopulationSaveManager.save_to_dict(
        recording.runtime, seed=81, simulation_time=recording.simulation_time,
        is_paused=True, speed_multiplier=1.0,
        last_applied_player_seq=recording.last_applied_player_seq)
    assert saved["care_events"], "the save must carry the caretaker history"

    checkpoint = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    fresh = _session(record_history=True)
    # Step before the load: a window and a watermark now exist, so the test can see
    # whether the load opens a new one instead of quietly extending the old timeline.
    fresh.step(force_step=True)
    assert fresh.history._epoch == 1
    PopulationSaveManager.restore_population(saved, fresh.runtime,
                                             checkpoint_path=checkpoint)
    fresh._apply_load_meta({"simulation_time": 12.0})
    assert fresh.window_epoch == 2

    for _ in range(6):
        fresh.step(force_step=True)
    assert fresh.history._epoch == 2
    assert fresh.history.windows and fresh.history.windows[-1]["epoch"] == 1
    # The loaded caretaker feed and the loaded pairing event are history, not events
    # of this window: neither may appear at the loaded world's first tick.
    caretaker = sh.events_of_kind(fresh.history.events, sh.CARETAKER_ACTIVITY)
    assert caretaker == []
    pairing_ticks = [event["tick"] for event in
                     sh.events_of_kind(fresh.history.events, sh.FAMILY_EVENT)]
    assert 1 not in pairing_ticks
    # And the window really is this world's: its own decisions are recorded.
    assert sh.events_of_kind(fresh.history.events, sh.ACTOR_ACTIVITY)


# -- non-interference: bodies, world physics and save/load -------------------

def _world_fingerprint(session: PopulationSession) -> dict:
    """Entity tables, actor bodies and energy: everything recording must not touch."""
    entities = {entity_id: (entity.get("entity_type") if isinstance(entity, dict)
                            else entity.entity_type.value,
                            round(float(entity["position"]["x"] if isinstance(entity, dict)
                                        else entity.position.x), 6),
                            round(float(entity["position"]["y"] if isinstance(entity, dict)
                                        else entity.position.y), 6),
                            round(float((entity["affordances"]["nutrition"]
                                         if isinstance(entity, dict) else
                                         entity.affordances.nutrition)), 6))
                for entity_id, entity in session.habitat.entities.items()}
    bodies = {actor.id: (round(actor.state.body_state.energy, 6),
                         round(actor.state.body_state.hunger, 6),
                         round(actor.state.body_state.fatigue, 6),
                         round(actor.state.body_state.curiosity, 6))
              for actor in session.runtime.actors}
    return {"entities": entities, "bodies": bodies,
            "replenishment": [dict(item) for item in session.habitat.replenishment_queue]}


def test_recording_does_not_change_bodies_world_physics_or_food():
    """Recording on and off must leave the world physically identical.

    Decisions are already pinned (tick, verbs, targets, probabilities, energy); this
    also pins the entity tables, the nutrition of every food, the body trajectory and
    the regrowth queue, i.e. the physics the recorder observes.
    """
    plain = _session(record_history=False)
    _prepare(plain)
    _decisions(plain)
    recording = _session(record_history=True)
    _prepare(recording)
    _decisions(recording)

    assert _decisions(plain) == _decisions(recording)
    assert _world_fingerprint(plain) == _world_fingerprint(recording)
    assert _positions(plain) == _positions(recording)


def test_recording_does_not_change_save_or_restore_behaviour():
    from mochi.terrarium.population_persistence import PopulationSaveManager
    from mochi.checkpoints import resolve_checkpoint

    checkpoint = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False)
    payloads = []
    for recording in (False, True):
        session = _session(record_history=recording)
        _prepare(session)
        _decisions(session)
        payloads.append(PopulationSaveManager.save_to_dict(
            session.runtime, seed=81, simulation_time=session.simulation_time,
            is_paused=True, speed_multiplier=1.0,
            last_applied_player_seq=session.last_applied_player_seq))
    # The game save is identical whether or not history is being recorded. Wall-clock
    # telemetry (save timestamp and per-decision latency) is excluded because it
    # measures the host, not the world.
    def strip(payload):
        def prune(node):
            if isinstance(node, dict):
                return {key: prune(value) for key, value in node.items()
                        if key not in ("last_decision_latency_ms", "timestamp")}
            if isinstance(node, list):
                return [prune(item) for item in node]
            return node
        return prune(payload)

    assert strip(payloads[0]) == strip(payloads[1])

    restored = _session(record_history=False)
    meta = PopulationSaveManager.restore_population(payloads[1], restored.runtime,
                                                    checkpoint_path=checkpoint)
    assert meta["seed"] == 81
    restored.step(force_step=True)
    assert not restored.history


def test_recorded_meals_match_real_successful_controller_eats_in_a_live_world():
    """The recorder's `resource_use` events must correspond to the audit's own
    successful controller eats — not to failed attempts or to another actor's action.

    This is the realistic version of the synthetic attribution tests: a real family
    world, real food, real founders, and the audit stream as ground truth.
    """
    session = _session(record_history=True)
    truth = set()

    def capture() -> None:
        """Ground truth from the audit stream the recorder is observing."""
        audits = session.runtime.last_step_audits or {}
        for actor_id, audit in audits.items():
            executed = audit["executed_action"] or {}
            gained = float((audit.get("outcome") or {}).get("deltas", {})
                           .get("nutrition_gained") or 0.0)
            if (executed.get("verb") == "eat" and executed.get("status") == "success"
                    and gained > 0.0 and executed.get("source") == "controller"):
                truth.add((audit["tick"], actor_id, executed.get("target_id")))

    # The preparation phase counts too: founders eat during it, and the recorder
    # observes those boundaries.
    seq = session.last_applied_player_seq
    for command in ("pause", "step", "step"):
        seq += 1
        session.dispatch_command({"command": command, "player_seq": seq})
        capture()
    seq += 1
    session.dispatch_command({"command": "pair_mochlings", "player_seq": seq,
                              "parent_a": "mochi-1", "parent_b": "mochi-2"})
    for _ in range(22):
        seq += 1
        session.dispatch_command({"command": "step", "player_seq": seq})
        capture()
    seq += 1
    session.dispatch_command({"command": "resume", "player_seq": seq})
    for _ in range(60):
        session.step(force_step=True)
        capture()

    uses = [event for event in sh.events_of_kind(session.history.events, sh.RESOURCE_USE)
            if event.get("source") == "controller"]
    recorded = {(event["tick"], event["actor_id"], event["subject_id"]) for event in uses}
    # A vacuous set equality is the classic way for this test to pass while proving
    # nothing, so the ground truth must be non-empty first.
    assert truth, "no successful controller meal happened; the comparison would be empty"
    assert recorded == truth, (recorded - truth, truth - recorded)
    assert not any(event.get("ambiguous") for event in uses)


# -- regressions for defects found by the independent runtime review ----------

def test_a_family_event_without_a_tick_field_is_recorded_once():
    """Real family events carry `sim_time`, not `tick`.

    The first version keyed deduplication on the event's tick and fell back to the
    frame's tick when it was absent, so every event still in the runtime's ring was
    re-recorded on every boundary for the rest of the timeline. Identity, not tick,
    is the key.
    """
    history = sh.SpatialHistory()
    pair = {"id": "birth-1", "kind": "pairing", "sim_time": 2.0,
            "parent_ids": ["mochi-1", "mochi-2"], "child_id": None}
    for tick in range(10, 16):
        history.observe({"mochi-1": _audit(tick, "mochi-1", "wait", None)},
                        family_events=[pair])
    family = sh.events_of_kind(history.events, sh.FAMILY_EVENT)
    assert len(family) == 1
    assert family[0]["subject_id"] == "birth-1"


def test_a_zero_gain_eat_is_not_a_meal_and_does_not_make_a_real_meal_ambiguous():
    """A meal is what the body gained, not what the action was called.

    Two actors can both "succeed" at eating (one gains, the other gains nothing
    because the entity was already consumed), and treating the zero-gain one as a
    second eater would mark a single real meal ambiguous.
    """
    history = sh.SpatialHistory()
    # Boundary 10 executes both eats; the berry is gone at boundary 11.
    history.observe({"mochi-1": _audit(10, "mochi-1", "eat", "berry",
                                       world=_world({"berry": _berry()}),
                                       nutrition_gained=0.4),
                     "mochi-2": _audit(10, "mochi-2", "eat", "berry",
                                       world=_world({"berry": _berry()}),
                                       nutrition_gained=0.0)})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None, world=_world())})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["ambiguous"] is False
    assert uses[0]["actor_id"] == "mochi-1"
    assert uses[0]["nutrition"] == pytest.approx(0.4)


def test_looking_at_or_approaching_an_object_is_never_credited_with_moving_it():
    """Attention and locomotion are not physical causation."""
    star = {"position": {"x": 2.0, "y": 2.0}, "entity_type": "toy",
            "affordances": {"is_edible": False, "nutrition": 0.0},
            "shape": "star", "color": "blue", "id": "star"}

    # A caretaker moved the star while one creature only looked at it.
    looked = sh.SpatialHistory()
    looked.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                      world=_world({"star": star}))})
    looked.observe({"mochi-1": _audit(10, "mochi-1", "look", "star",
                                      world=_world({"star": star}))})
    moved = dict(star, position={"x": 5.0, "y": 5.0})
    looked.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                      world=_world({"star": moved}))})
    movements = sh.events_of_kind(looked.events, sh.OBJECT_MOVEMENT)
    assert len(movements) == 1
    assert movements[0]["actor_id"] is None
    assert movements[0]["cause"] == "unattributed"

    # A bystander's look must not make a real pusher ambiguous.
    pushed = sh.SpatialHistory()
    pushed.observe({"mochi-1": _audit(10, "mochi-1", "look", "star",
                                      world=_world({"star": star})),
                    "mochi-2": _audit(10, "mochi-2", "push", "star",
                                      world=_world({"star": star}))})
    pushed.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                      world=_world({"star": moved}))})
    movements = sh.events_of_kind(pushed.events, sh.OBJECT_MOVEMENT)
    assert len(movements) == 1
    assert movements[0]["actor_id"] == "mochi-2"
    assert movements[0]["cause"] == "push"
    assert movements[0]["ambiguous"] is False


def test_caretaker_actions_are_recorded_past_the_ring_buffer():
    """`care_events` is a 24-entry ring, so its length stops growing.

    The first version used that length as a cursor and therefore never recorded a
    caretaker action after the 24th. The cursor is the player sequence now.
    """
    history = sh.SpatialHistory()
    events = [{"kind": "hand_feed", "mochling_id": "mochi-1", "entity_id": f"f{n}",
               "nutrition": 0.4, "tick": 1, "player_seq": n + 1} for n in range(24)]
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world(care_events=list(events)))},
                    epoch=1)
    assert len(sh.events_of_kind(history.events, sh.CARETAKER_ACTIVITY)) == 24
    # The ring is full: appending trims the oldest, so len(events) stays 24.
    events.append({"kind": "hand_feed", "mochling_id": "mochi-1", "entity_id": "f24",
                   "nutrition": 0.4, "tick": 2, "player_seq": 25})
    del events[:-24]
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world(care_events=list(events)))},
                    epoch=1)
    caretaker = sh.events_of_kind(history.events, sh.CARETAKER_ACTIVITY)
    assert len(caretaker) == 25
    assert caretaker[-1]["target_id"] == "f24"


def test_a_caretaker_feed_for_an_earlier_entity_never_steals_a_later_creature_meal():
    """The care-event ring holds old feeds; an id alone must not match them."""
    history = sh.SpatialHistory()
    old_feed = {"kind": "hand_feed", "mochling_id": "mochi-2", "entity_id": "berry",
                "nutrition": 0.4, "tick": 3, "player_seq": 1}
    # The old feed is in the ring from the first frame on, so the feeding watermark
    # has already passed it before any creature meal happens.
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()},
                                                    care_events=[old_feed]))})
    # A creature eats a *new* berry that reuses the same id, with the stale feed
    # still in the ring: the meal is the creature's, not the caretaker's.
    history.observe({"mochi-1": _audit(11, "mochi-1", "eat", "berry",
                                       world=_world({"berry": _berry()},
                                                    care_events=[old_feed]))})
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None,
                                       world=_world(care_events=[old_feed]))})
    uses = [event for event in sh.events_of_kind(history.events, sh.RESOURCE_USE)
            if event["tick"] == 11]
    assert len(uses) == 1
    assert uses[0]["source"] == "controller"
    assert uses[0]["actor_id"] == "mochi-1"


def test_a_loaded_timeline_does_not_replay_the_previous_world_care_or_family_events():
    """A loaded save carries the old timeline's history; the new window adopts it."""
    history = sh.SpatialHistory()
    feed = {"kind": "hand_feed", "mochling_id": "mochi-1", "entity_id": "berry",
            "nutrition": 0.4, "tick": 5, "player_seq": 7}
    birth = {"id": "birth-1", "kind": "birth", "sim_time": 5.0,
             "parent_ids": ["mochi-1", "mochi-2"], "child_id": "mochi-3"}
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world(care_events=[feed]))},
                    family_events=[birth], epoch=1)
    assert len(sh.events_of_kind(history.events, sh.CARETAKER_ACTIVITY)) == 1
    assert len(sh.events_of_kind(history.events, sh.FAMILY_EVENT)) == 1

    # The save is loaded: the session adopts the loaded history as seen, then the
    # new window's first boundary arrives with a new epoch.
    history.adopt(_world(care_events=[feed]), [birth], epoch=2)
    history.observe({"mochi-1": _audit(1, "mochi-1", "wait", None,
                                       world=_world(care_events=[feed]))},
                    family_events=[birth], epoch=2)
    assert history.windows[-1]["epoch"] == 1
    assert len(sh.events_of_kind(history.events, sh.CARETAKER_ACTIVITY)) == 0
    assert len(sh.events_of_kind(history.events, sh.FAMILY_EVENT)) == 0
    # The pre-load timeline is remembered as a summary, not merged into this one.
    assert history.windows[-1]["events_recorded"] >= 2


def test_a_cross_cell_move_is_both_a_departure_and_an_arrival():
    history = sh.SpatialHistory()
    star = {"position": {"x": 0.4, "y": 0.4}, "entity_type": "toy",
            "affordances": {"is_edible": False, "nutrition": 0.0},
            "shape": "star", "color": "blue", "id": "star"}
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"star": star}))})
    moved = dict(star, position={"x": 3.6, "y": 3.6})
    history.observe({"mochi-1": _audit(10, "mochi-1", "push", "star",
                                       world=_world({"star": star}))})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world({"star": moved}))})
    categories = history.snapshot()["categories"]["object_history"]
    assert [cell["cell"] for cell in categories["arrived"]] == [[3, 3]]
    assert [cell["cell"] for cell in categories["departed"]] == [[0, 0]]


def test_sealing_records_the_final_boundary_that_no_audit_can_show():
    """Audits hold the pre-action world, so the last meal is only visible after it."""
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "eat", "berry",
                                       world=_world({"berry": _berry()}))})
    # Boundary 10's own snapshot still shows the berry: the audit is pre-action.
    assert sh.events_of_kind(history.events, sh.RESOURCE_USE) == []
    # The session is shutting down: the berry is gone now, and the last boundary's
    # eat is the reason.
    history.seal({}, {"care_events": []})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["actor_id"] == "mochi-1"
    # Sealing again is harmless: nothing looks changed the second time.
    history.seal({}, {"care_events": []})
    assert len(sh.events_of_kind(history.events, sh.RESOURCE_USE)) == 1


def test_every_cognition_boundary_is_recorded_at_raised_speed():
    """One physics call can cross several boundaries; each must be observed.

    The first version observed once per `advance_physics` call. At 2x speed that
    call runs two decisions and keeps only the last audit, so the earlier boundary's
    meal was lost and its entity change was attributed to the wrong actor.
    """
    session = _session(record_history=True)
    _prepare(session)
    session.set_speed(2.0)
    for _ in range(4):
        session.step(force_step=True)
    recorded = {(event["tick"], event["actor_id"]) for event in
                sh.events_of_kind(session.history.events, sh.ACTOR_ACTIVITY)}
    decided = {(row["tick"], actor.id) for actor in session.runtime.actors
               for row in actor.cognition.decision_history}
    assert decided <= recorded, sorted(decided - recorded)
    # And every boundary was observed, not just the last one of each physics call.
    assert len({tick for tick, _ in decided}) >= 8


def test_archiving_an_actor_does_not_erase_the_world_history(tmp_path, monkeypatch):
    """A population change is not a world change.

    `archive_mochling` advances the audit epoch (so IPC dedupe keys stay honest), and
    the first version treated any epoch change as a new window, so archiving a child
    discarded everything the recorder had learned about the place.
    """
    monkeypatch.chdir(tmp_path)
    session = _session(record_history=True,
                       checkpoint_path=REPO_ROOT / "checkpoints/grounding/childes_mvp011_bridge.pt")
    _prepare(session)
    for _ in range(6):
        session.step(force_step=True)
    before_events = len(session.history.events)
    before_grid = len(session.history._grid)
    seq = session.last_applied_player_seq + 1
    ack = session.dispatch_command({"command": "archive_mochling", "mochling_id": "mochi-3",
                                    "player_seq": seq})
    assert ack.get("status") == "ok", ack
    for _ in range(4):
        session.step(force_step=True)
    # No window was closed, and the aggregate still holds the place's history.
    assert list(session.history.windows) == []
    assert len(session.history._grid) >= before_grid
    assert session.history.total_events > before_events


def test_a_reset_does_not_mislabel_the_sidecar_with_the_new_world(tmp_path):
    """The dump belongs to the window that produced it, not to the live session."""
    session = _session(record_history=True)
    _prepare(session)
    for _ in range(4):
        session.step(force_step=True)
    old_epoch = session.history.epoch
    session.reset_world(seed=99)
    # No boundary of the new world has been observed yet, so the data is still the
    # previous timeline's. Labelling it with the new epoch would misattribute the file.
    target = tmp_path / "history.json"
    session.dump_history(target)
    payload = json.loads(target.read_text())
    assert payload["world"]["timeline_epoch"] == old_epoch
    assert payload["world"]["session_timeline_epoch"] == session.timeline_epoch
    assert payload["world"]["window_epoch"] == session.window_epoch
    assert payload["epoch"] == old_epoch


def test_the_family_seen_set_shrinks_with_the_runtime_ring():
    """The identity set is bounded by the runtime's own ring, not by history."""
    history = sh.SpatialHistory()
    many = [{"id": f"birth-{index}", "kind": "birth", "sim_time": float(index),
             "parent_ids": ["mochi-1", "mochi-2"], "child_id": f"child-{index}"}
            for index in range(24)]
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None)},
                    family_events=many, epoch=1)
    assert len(history._family_seen) == 24
    # The ring trims to its last two entries: the set must follow, or it would keep
    # remembering ids the runtime has already forgotten.
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None)},
                    family_events=many[-2:], epoch=1)
    assert len(history._family_seen) == 2
    # A trimmed id that comes back is a new event, not a duplicate.
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None)},
                    family_events=[many[0]], epoch=1)
    assert ("birth-0", "birth") in history._family_seen


def test_the_recorded_nutrition_is_the_gain_not_the_entity_label():
    """`resource_use.nutrition` must be what the body gained, not the food's label."""
    lean = {"position": {"x": 2.0, "y": 2.0}, "entity_type": "food",
            "affordances": {"is_edible": True, "nutrition": 0.4},
            "shape": "circle", "color": "red", "id": "berry"}
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "eat", "berry",
                                       world=_world({"berry": lean}),
                                       nutrition_gained=0.25)})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None, world=_world())})
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["nutrition"] == pytest.approx(0.25)


def test_an_entity_removed_after_only_a_look_is_unattributed():
    """The removal path must not credit attention either, not just the movement path."""
    star = {"position": {"x": 2.0, "y": 2.0}, "entity_type": "toy",
            "affordances": {"is_edible": False, "nutrition": 0.0},
            "shape": "star", "color": "blue", "id": "star"}
    history = sh.SpatialHistory()
    history.observe({"mochi-1": _audit(10, "mochi-1", "look", "star",
                                       world=_world({"star": star}))})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None, world=_world())})
    departures = [event for event in sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT)
                  if event.get("departed")]
    assert len(departures) == 1
    assert departures[0]["actor_id"] is None
    assert departures[0]["cause"] == "unattributed"


def test_a_caretaker_hand_feed_does_not_make_a_cell_a_multi_creature_gathering():
    """`gathering` is about creatures co-occupying a place, not about the caretaker."""
    history = sh.SpatialHistory()
    actors = {"mochi-1": {"position": {"x": 2.2, "y": 2.2}}}
    for tick in range(10, 18):
        history.observe({"mochi-1": _audit(tick, "mochi-1", "wait", None,
                                           world=_world({"berry": _berry()},
                                                        actors=actors))})
    feed = {"kind": "hand_feed", "mochling_id": "mochi-1", "entity_id": "berry",
            "nutrition": 0.4, "tick": 18, "player_seq": 9}
    history.observe({"mochi-1": _audit(18, "mochi-1", "wait", None,
                                       world=_world(care_events=[feed], actors=actors))},
                    epoch=1)
    cells = [row for row in history.gathering(minimum_actors=2) if row["cell"] == [2, 2]]
    assert cells == []
    cell = next(row for row in history._cells("actor_decisions") if row["cell"] == [2, 2])
    assert cell["distinct_actors"] == 1


def test_a_newborn_is_not_pruned_from_the_cell_it_was_born_in():
    """A birth event names a child the pre-action actor table cannot contain yet."""
    history = sh.SpatialHistory()
    adult = {"mochi-1": {"position": {"x": 3.5, "y": 12.2}}}
    history.observe({"mochi-1": _audit(20, "mochi-1", "wait", None,
                                       world=_world(actors=adult))})
    birth = {"id": "birth-1", "kind": "birth", "sim_time": 9.0,
             "parent_ids": ["mochi-1", "mochi-2"], "child_id": "mochi-3"}
    history.observe({"mochi-1": _audit(23, "mochi-1", "wait", None,
                                       world=_world(actors=adult))},
                    family_events=[birth], epoch=1)
    # The family event is placed at the nest; the identity set must still hold the
    # child that the pre-action actor table does not know about yet.
    assert history._grid[(0, 0)]["family"] == 1
    assert "mochi-3" in history._grid[(0, 0)]["actors"]


def test_sealing_then_more_movement_does_not_double_attribute():
    """A sealed boundary's actions are used once; later motion has no observed cause."""
    history = sh.SpatialHistory()
    star = {"position": {"x": 0.4, "y": 0.4}, "entity_type": "toy",
            "affordances": {"is_edible": False, "nutrition": 0.0},
            "shape": "star", "color": "blue", "id": "star"}
    history.observe({"mochi-1": _audit(10, "mochi-1", "push", "star",
                                       world=_world({"star": star}))})
    pushed = dict(star, position={"x": 1.6, "y": 0.4})
    history.seal({"star": pushed}, {"care_events": []})
    seal_events = [event for event in sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT)]
    assert len(seal_events) == 1
    assert seal_events[0]["actor_id"] == "mochi-1"
    # Something moves the star again before the next boundary is observed: the one
    # recorded push must not be blamed for it a second time.
    moved_again = dict(star, position={"x": 5.4, "y": 0.4})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world({"star": pushed}))})
    history.observe({"mochi-1": _audit(12, "mochi-1", "wait", None,
                                       world=_world({"star": moved_again}))})
    movements = sh.events_of_kind(history.events, sh.OBJECT_MOVEMENT)
    assert len(movements) == 2
    assert movements[-1]["actor_id"] is None
    assert movements[-1]["cause"] == "unattributed"


def test_a_caretaker_event_without_a_player_sequence_is_recorded_and_attributable():
    """A hand-made or legacy care event must not look 'already seen'."""
    history = sh.SpatialHistory()
    # A feed without player_seq: it must still be recorded, and it must still explain
    # the food that disappears in the same frame.
    feed = {"kind": "hand_feed", "mochling_id": "mochi-1", "entity_id": "berry",
            "nutrition": 0.4, "tick": 10}
    history.observe({"mochi-1": _audit(10, "mochi-1", "wait", None,
                                       world=_world({"berry": _berry()},
                                                    care_events=[feed]))})
    history.observe({"mochi-1": _audit(11, "mochi-1", "wait", None,
                                       world=_world(care_events=[feed]))})
    caretaker = sh.events_of_kind(history.events, sh.CARETAKER_ACTIVITY)
    assert len(caretaker) == 1
    uses = sh.events_of_kind(history.events, sh.RESOURCE_USE)
    assert len(uses) == 1
    assert uses[0]["source"] == "caretaker"


def test_a_dump_seals_the_final_boundary_only_while_its_window_is_open(tmp_path):
    """A dump of the live window includes the last boundary; a dump after a reset does not.

    Audits are pre-action, so the very last boundary of a session is invisible to any
    observation. Sealing at dump time records it — but only while the live world is the
    window's world. After a reset, the live entities belong to another world, and
    sealing would invent movements between two different worlds.
    """
    session = _session(record_history=True)
    _prepare(session)
    for _ in range(4):
        session.step(force_step=True)
    open_target = tmp_path / "open.json"
    session.dump_history(open_target)
    opened = json.loads(open_target.read_text())
    assert opened["world"]["window_open"] is True
    assert opened["world"]["seed"] == 81
    assert opened["world"]["timeline_epoch"] == session.history.epoch
    # The seal is real: the recorder's snapshot now is the live world, so a later
    # boundary cannot re-report the same changes as new.
    assert set(session.history._entities) == set(session.habitat.entities)
    assert session.history._last_executed == {}

    # A reset closes this window without a boundary: the sidecar must say so and must
    # not fabricate cross-world movement events.
    session.reset_world(seed=99)
    events_before = len(session.history.events)
    closed_target = tmp_path / "closed.json"
    session.dump_history(closed_target)
    closed = json.loads(closed_target.read_text())
    assert closed["world"]["window_open"] is False
    # The data still belongs to the old world, and says so.
    assert closed["world"]["seed"] == 81
    assert closed["world"]["session_seed"] == 99
    assert closed["world"]["timeline_epoch"] == 1
    assert closed["world"]["session_timeline_epoch"] == session.timeline_epoch
    assert len(closed["events"]) == events_before


def test_a_command_before_the_first_boundary_of_a_reset_window_is_recorded():
    """Adoption must not swallow a real event of the new window.

    A reset clears the world but a command can still be dispatched before the first
    cognition boundary of the new window (here a hand-feed). That event belongs to the
    new window and must be recorded; the previous window's history is what adoption is
    for.
    """
    session = _session(record_history=True)
    _prepare(session)
    for _ in range(3):
        session.step(force_step=True)
    session.reset_world(seed=99)
    # A caretaker feed is a real event of the new window, dispatched before the new
    # window's first cognition boundary.
    actor_position = session.runtime.actors[0].state.position
    food, entity = next((entity_id, entity) for entity_id, entity
                        in session.habitat.entities.items()
                        if entity.affordances.is_edible
                        and entity.position.distance_to(actor_position) <= 1.4)
    session.habitat.caretaker_pos = entity.position
    seq = session.last_applied_player_seq + 1
    ack = session.dispatch_command({"command": "hand_feed", "entity_id": food,
                                    "mochling_id": "mochi-1", "player_seq": seq})
    assert ack.get("status") == "ok", ack
    session.step(force_step=True)
    caretaker = sh.events_of_kind(session.history.events, sh.CARETAKER_ACTIVITY)
    assert len(caretaker) == 1, "the new window's own caretaker event was swallowed"
    assert caretaker[0]["epoch"] == session.window_epoch

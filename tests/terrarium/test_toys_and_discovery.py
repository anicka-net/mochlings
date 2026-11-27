"""WS-3: interactive toys, benign taste discovery and ambient micro-events.

Everything here verifies the strict zero-leakage invariant (AGENTS.md 2.2):
play and taste semantics are world state only. Learned controllers receive
observable cues (shape, colour, distance, interaction outcomes); taste tags,
toy kinds and nutrition numbers never enter `Observation` or engram features.
"""

from __future__ import annotations

import pytest

from mochi.actions.schema import Action, ActionStatus, ActionVerb
from mochi.core.entities import ShapeType, ColorType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.experience import process_experience
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import MochlingStateView


def _flat(seed: int = 42) -> TerrariumHabitat:
    world = TerrariumHabitat(seed=seed)
    world.reset()
    return world


def _layered(seed: int = 42) -> TerrariumHabitat:
    world = TerrariumHabitat(seed=seed, profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    world.reset()
    return world


def _engram_for(world: TerrariumHabitat, obs_before, proposed: Action, outcome, deltas):
    """Run the canonical experience pipeline on one real world outcome.

    `obs_before` is the observation the creature had when deciding, so the
    engram's perceptual features bind to the action target even after the
    world consumed it (an eaten food entity is gone by write time).
    """
    bank = EngramMemoryBank(capacity=16)
    engram, salience, wrote, reasons = process_experience(
        observation_before=obs_before,
        proposed_action=proposed,
        executed_action=outcome.executed_action,
        outcome=outcome,
        deltas=deltas,
        body_state_after=world.body_state,
        memory_bank=bank,
        tick=0,
    )
    return engram, salience, wrote, reasons


# --- Bouncy Ball -----------------------------------------------------------


def test_bouncy_ball_push_rolls_with_velocity_and_decelerates():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
    assert world._play_toy_kind(world.entities[ball]) == "ball"
    world.creature_pos = Vec2D(4.0, 3.5)

    outcome, deltas = world.apply_cognitive_action(Action(ActionVerb.PUSH, ball))
    assert outcome.status is ActionStatus.SUCCESS
    assert outcome.reward == pytest.approx(0.15 + TerrariumHabitat.PLAY_PUSH_ENGAGEMENT_REWARD)
    # The push itself barely displaces the ball; it starts an elastic roll.
    assert world.toy_velocities[ball].x == pytest.approx(TerrariumHabitat.BALL_PUSH_SPEED)
    assert world.toy_velocities[ball].y == pytest.approx(0.0, abs=1e-9)
    assert outcome.displacement == pytest.approx(TerrariumHabitat.BALL_PUSH_DISPLACEMENT, abs=1e-6)

    # Rolling: the ball keeps moving and friction decelerates it monotonically.
    speeds = []
    for _ in range(10):
        world.step_physics(0.1)
        speeds.append(world.toy_velocities[ball].norm())
    assert speeds[-1] < speeds[0]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(speeds, speeds[1:]))
    assert world.entities[ball].position.x > 5.3

    # Low friction keeps the roll alive but finite: the ball eventually rests.
    for _ in range(400):
        world.step_physics(0.1)
    assert ball not in world.toy_velocities


def test_bouncy_ball_bounces_off_wall_with_restitution():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 15.3, 3.5)
    world.toy_velocities[ball] = Vec2D(2.4, 0.0)
    world.step_physics(0.1)
    # Wall bounce: clamped to the boundary, velocity reflected with restitution,
    # then one step of rolling friction is applied within the same tick.
    friction = 1.0 - TerrariumHabitat.BALL_ROLL_FRICTION_PER_S * 0.1
    assert world.entities[ball].position.x == pytest.approx(world.width - 0.5)
    assert world.toy_velocities[ball].x == pytest.approx(-2.4 * TerrariumHabitat.BALL_RESTITUTION * friction)
    # Vertical walls bounce the same way.
    world.entities[ball].position = Vec2D(4.0, 11.9)
    world.toy_velocities[ball] = Vec2D(0.0, 2.0)
    world.step_physics(0.1)
    assert world.entities[ball].position.y == pytest.approx(world.height - 0.5)
    assert world.toy_velocities[ball].y == pytest.approx(-2.0 * TerrariumHabitat.BALL_RESTITUTION * friction)


def test_bouncy_ball_push_grants_curiosity_relief_and_positive_engram():
    world = _flat()
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
    world.creature_pos = Vec2D(4.0, 3.5)
    world.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.6)
    curiosity_before = world.body_state.curiosity
    obs_before = world.get_observation()

    proposed = Action(ActionVerb.PUSH, ball)
    outcome, deltas = world.apply_cognitive_action(proposed)
    assert outcome.status is ActionStatus.SUCCESS
    # Real engagement: curiosity relief is granted by the world outcome itself.
    assert deltas["engagement_curiosity_relief"] == pytest.approx(TerrariumHabitat.PLAY_CURIOSITY_RELIEF)
    assert curiosity_before - world.body_state.curiosity == pytest.approx(
        TerrariumHabitat.PLAY_CURIOSITY_RELIEF)
    assert deltas["reward"] == pytest.approx(0.15 + TerrariumHabitat.PLAY_PUSH_ENGAGEMENT_REWARD)

    engram, salience, wrote, reasons = _engram_for(world, obs_before, proposed, outcome, deltas)
    assert wrote, f"expected a PUSH engram, got salience={salience} reasons={reasons}"
    assert engram is not None
    assert engram.content.action_verb == "push"
    assert engram.content.outcome_delta["reward"] > 0.0


def test_bouncy_ball_roll_is_deterministic_under_seed():
    trajectories = []
    for _ in range(2):
        world = _flat(seed=1234)
        ball = world.spawn_entity("toy", "circle", "blue", 5.0, 3.5)
        world.creature_pos = Vec2D(4.0, 3.5)
        world.apply_cognitive_action(Action(ActionVerb.PUSH, ball))
        path = []
        for _ in range(50):
            world.step_physics(0.1)
            path.append((round(world.entities[ball].position.x, 9),
                         round(world.entities[ball].position.y, 9)))
        trajectories.append(path)
    assert trajectories[0] == trajectories[1]


# --- Wind Chime -----------------------------------------------------------


def test_wind_chime_push_rings_and_grants_engagement():
    world = _flat()
    # The world's standing blue star is the wind chime (star + blue toy cues).
    chime = "blue_star"
    assert world._play_toy_kind(world.entities[chime]) == "chime"
    chime_pos = world.entities[chime].position
    world.creature_pos = Vec2D(chime_pos.x - 0.8, chime_pos.y)
    world.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.6)
    curiosity_before = world.body_state.curiosity
    obs_before = world.get_observation()

    proposed = Action(ActionVerb.PUSH, chime)
    outcome, deltas = world.apply_cognitive_action(proposed)
    assert outcome.status is ActionStatus.SUCCESS
    assert deltas["engagement_curiosity_relief"] == pytest.approx(TerrariumHabitat.PLAY_CURIOSITY_RELIEF)
    assert curiosity_before - world.body_state.curiosity == pytest.approx(
        TerrariumHabitat.PLAY_CURIOSITY_RELIEF)
    # Presentation-only pulse record for the frontend ripple ring.
    pulse = world.last_chime_pulse
    assert pulse is not None and pulse["entity_id"] == chime
    assert pulse["x"] == pytest.approx(world.entities[chime].position.x)
    assert pulse["y"] == pytest.approx(world.entities[chime].position.y)

    engram, salience, wrote, reasons = _engram_for(world, obs_before, proposed, outcome, deltas)
    assert wrote, f"expected a chime PUSH engram, got salience={salience} reasons={reasons}"
    assert engram.content.action_verb == "push"
    assert engram.content.outcome_delta["reward"] > 0.0


# --- Cozy Cushion ----------------------------------------------------------


def _resting_world(*, with_cushion: bool, cushion_offset=(0.5, 0.0)):
    world = _flat()
    world.creature_pos = Vec2D(8.0, 8.0)
    world.body_state = BodyState(energy=0.6, hunger=0.3, fatigue=0.6, curiosity=0.5)
    if with_cushion:
        world.spawn_entity("toy", "square", "green",
                           8.0 + cushion_offset[0], 8.0 + cushion_offset[1])
    fatigue_before = world.body_state.fatigue
    world.step_simulation(Action(ActionVerb.WAIT))
    return fatigue_before - world.body_state.fatigue


def test_cozy_cushion_grants_fatigue_rest_bonus():
    with_cushion = _resting_world(with_cushion=True)
    without = _resting_world(with_cushion=False)
    expected_bonus = TerrariumHabitat.CUSHION_REST_BONUS * 0.06  # 15% of fatigue_recovery
    assert with_cushion - without == pytest.approx(expected_bonus, abs=1e-9)


def test_cozy_cushion_bonus_requires_resting_within_radius():
    near = _resting_world(with_cushion=True, cushion_offset=(1.0, 0.0))
    far = _resting_world(with_cushion=True, cushion_offset=(1.3, 0.0))
    baseline = _resting_world(with_cushion=False)
    assert TerrariumHabitat.CUSHION_REST_RADIUS == 1.2
    assert near - baseline == pytest.approx(
        TerrariumHabitat.CUSHION_REST_BONUS * 0.06, abs=1e-9)
    # Beyond the cushion radius the ordinary rest recovery applies unchanged.
    assert far == pytest.approx(baseline, abs=1e-9)


# --- Benign taste discovery -------------------------------------------------


def test_taste_discovery_catalog_nutrition_and_tags():
    world = _flat()
    mint = world.spawn_entity("food", "triangle", "green", 4.0, 4.0)
    tart = world.spawn_entity("food", "square", "yellow", 5.0, 4.0)
    berry = world.spawn_entity("food", "circle", "red", 6.0, 4.0)
    assert world.entities[mint].affordances.nutrition == pytest.approx(0.25)
    assert world.entities[tart].affordances.nutrition == pytest.approx(0.05)
    assert world.entities[berry].affordances.nutrition == pytest.approx(0.40)  # historical default
    assert world.taste_tags[mint] == "mint"
    assert world.taste_tags[tart] == "tart"
    # Only tray-spawned discovery items are flavoured: the baseline berry is not.
    assert berry not in world.taste_tags
    # The baseline sweet red berry is unchanged.
    assert world.entities["red_berry"].affordances.nutrition == pytest.approx(0.45)


def test_mint_herb_eat_is_benign_energy_refresh():
    world = _flat()
    world.creature_pos = Vec2D(8.0, 8.0)
    world.body_state = BodyState(energy=0.4, hunger=0.6, fatigue=0.1, curiosity=0.5)
    mint = world.spawn_entity("food", "triangle", "green", 8.5, 8.0, authored=True)
    energy_before = world.body_state.energy

    obs, outcome, deltas = world.step_simulation(Action(ActionVerb.EAT, mint))
    assert outcome.status is ActionStatus.SUCCESS
    assert outcome.nutrition_gained == pytest.approx(0.25)
    # Mild authored +0.10 energy refresh, reported honestly in the deltas.
    assert deltas["delta_energy_boost"] == pytest.approx(TerrariumHabitat.MINT_ENERGY_BOOST)
    assert world.body_state.energy > energy_before
    assert world.taste_outcome == "mint"


def test_tart_yellow_pod_eat_is_benign_low_nutrition_discovery():
    world = _flat()
    world.creature_pos = Vec2D(8.0, 8.0)
    world.body_state = BodyState(energy=0.4, hunger=0.6, fatigue=0.1, curiosity=0.5)
    tart = world.spawn_entity("food", "square", "yellow", 8.5, 8.0, authored=True)
    energy_before = world.body_state.energy
    hunger_before = world.body_state.hunger
    obs_before = world.get_observation()

    proposed = Action(ActionVerb.EAT, tart)
    obs, outcome, deltas = world.step_simulation(proposed)
    assert outcome.status is ActionStatus.SUCCESS
    # ZERO harm: no energy penalty, no pain path — the pod is simply meagre.
    assert world.body_state.energy > energy_before
    assert world.body_state.hunger < hunger_before
    assert outcome.nutrition_gained == pytest.approx(0.05)
    # Presentation-only flavour record for the frontend "yuck" wiggle.
    assert world.taste_outcome == "tart"

    # The engram bank records the REAL outcome: low nutrition, nothing else.
    engram, salience, wrote, reasons = _engram_for(world, obs_before, proposed, outcome, deltas)
    assert wrote, f"expected a tart-eat engram, got salience={salience} reasons={reasons}"
    assert engram.content.outcome_delta["nutrition_gained"] == pytest.approx(0.05)
    assert engram.content.outcome_delta["reward"] > 0.0
    # 11-dim observable layout: shape one-hot (circle, square, triangle, star),
    # colour one-hot (red, blue, green, yellow), then geometry. No taste label.
    features = engram.content.perceptual_features
    assert len(features) == 11
    assert features[1] == 1.0  # square
    assert features[4 + 3] == 1.0  # yellow


def test_eaten_tart_pod_regrows_with_its_own_identity():
    world = _flat()
    world.creature_pos = Vec2D(8.0, 8.0)
    tart = world.spawn_entity("food", "square", "yellow", 8.5, 8.0, authored=True)
    world.step_simulation(Action(ActionVerb.EAT, tart))
    queued = [item for item in world.replenishment_queue if item["prefix"] == "tart_pod"]
    assert len(queued) == 1
    assert queued[0]["taste"] == "tart"
    assert queued[0]["nutrition"] == pytest.approx(0.05)
    for _ in range(120):
        world.step_physics(0.1)
    regrown = [e for e in world.entities.values() if e.id.startswith("tart_pod")]
    assert len(regrown) == 1
    assert regrown[0].shape is ShapeType.SQUARE
    assert regrown[0].color is ColorType.YELLOW
    assert regrown[0].affordances.nutrition == pytest.approx(0.05)
    assert world.taste_tags.get(regrown[0].id) == "tart"


# --- Strict zero-leakage (AGENTS.md 2.2) ------------------------------------


def test_play_and_taste_state_never_leaks_into_observation():
    world = _flat()
    world.creature_pos = Vec2D(8.0, 8.0)
    world.spawn_entity("toy", "circle", "blue", 8.6, 8.0)     # bouncy ball
    world.spawn_entity("toy", "star", "blue", 9.2, 8.0)      # wind chime
    world.spawn_entity("toy", "square", "green", 9.8, 8.0)   # cozy cushion
    world.spawn_entity("food", "triangle", "green", 8.6, 8.6)  # mint herb
    world.spawn_entity("food", "square", "yellow", 9.2, 8.6)   # tart pod

    obs = world.get_observation()
    payload = obs.to_dict()
    # No privileged play/taste labels anywhere in the observation payload.
    serialized = repr(payload)
    for forbidden in ("tart", "mint", "taste", "toy_kind", "chime", "cushion",
                      "nutrition", "is_toy", "entity_name"):
        assert forbidden not in serialized, f"leaked {forbidden!r} into Observation"
    # Observable cues are all the creature ever gets.
    for perceived in obs.perceived_entities:
        cue = (perceived.shape.value, perceived.color.value)
        assert cue in {
            ("circle", "red"), ("circle", "yellow"), ("square", "yellow"),
            ("star", "blue"), ("triangle", "green"), ("circle", "blue"),
            ("star", "blue"), ("square", "green"), ("square", "yellow"),
        }


def test_taste_outcome_is_presentation_only_protocol_state():
    base = dict(position={"x": 1.0, "y": 2.0}, heading=0.0,
                action={"verb": "eat", "target_id": None}, action_status="success",
                body={"energy": 1.0, "hunger": 0.0, "fatigue": 0.0, "curiosity": 0.0},
                working_state={}, appearance={})
    quiet = MochlingStateView(**base)
    assert "taste_outcome" not in quiet.to_dict()
    flavoured = MochlingStateView(**base, taste_outcome="tart")
    assert flavoured.to_dict()["taste_outcome"] == "tart"
    # Round trip: a frame without the field stays compatible, a tart frame carries it.
    assert MochlingStateView(**quiet.to_dict()).taste_outcome is None
    assert MochlingStateView(**flavoured.to_dict()).taste_outcome == "tart"


# --- Deterministic ambient micro-events --------------------------------------


def _firefly_fingerprint(world: TerrariumHabitat):
    return sorted(
        (eid, round(ent.position.x, 9), round(ent.position.y, 9))
        for eid, ent in world.entities.items()
        if eid.startswith(TerrariumHabitat.AMBIENT_MOTE_ID_PREFIX)
    )


def test_firefly_mote_appears_on_schedule_and_fades_out():
    world = _layered()
    first_seen_at = None
    gone_by = None
    for _ in range(400):  # 200 simulated seconds at 0.5 s cadence
        world.step_simulation(Action(ActionVerb.WAIT), dt_physics=0.5)
        motes = _firefly_fingerprint(world)
        if motes and first_seen_at is None:
            first_seen_at = world.sim_clock
            mote_ids = [m[0] for m in motes]
        if first_seen_at is not None and not motes and gone_by is None:
            gone_by = world.sim_clock
    assert first_seen_at is not None, "no firefly mote ever appeared"
    assert TerrariumHabitat.FIREFLY_MIN_INTERVAL_S <= first_seen_at \
        <= TerrariumHabitat.FIREFLY_MAX_INTERVAL_S + 0.5
    # The mote is transient: it drifts for ~12 s and then fades out.
    assert gone_by is not None
    assert gone_by - first_seen_at <= TerrariumHabitat.FIREFLY_LIFETIME_S + 0.5
    for mote_id in mote_ids:
        assert mote_id not in world.entities


def test_firefly_mote_is_benign_and_not_baseline_population():
    world = _layered(seed=7)
    # Wait for the schedule to produce a mote naturally (guaranteed within
    # ~75 simulated seconds).
    mote_id = None
    for _ in range(160):
        world.step_simulation(Action(ActionVerb.WAIT), dt_physics=0.5)
        motes = [eid for eid in world.entities
                 if eid.startswith(TerrariumHabitat.AMBIENT_MOTE_ID_PREFIX)]
        if motes:
            mote_id = motes[0]
            break
    assert mote_id is not None, "no firefly mote ever appeared"
    mote = world.entities[mote_id]
    assert mote.shape is ShapeType.STAR and mote.color is ColorType.YELLOW
    assert mote.affordances.is_edible is False
    assert mote.affordances.is_movable is False
    # A transient ambient phenomenon is not baseline population: authored
    # motes never count towards the food cap.
    assert mote.authored is True
    assert all(e.authored for e in world.entities.values()
               if e.id.startswith(TerrariumHabitat.AMBIENT_MOTE_ID_PREFIX))
    # PUSH on a non-movable mote is clamped to a WAIT by the validator.
    world.creature_pos = Vec2D(mote.position.x, mote.position.y + 0.5)
    outcome, _ = world.apply_cognitive_action(Action(ActionVerb.PUSH, mote_id))
    assert outcome.executed_action.verb is ActionVerb.WAIT


def test_firefly_micro_events_are_deterministic_under_identical_seeds():
    runs = []
    for _ in range(2):
        world = _layered(seed=99)
        log = []
        for _ in range(300):  # 150 simulated seconds
            world.step_simulation(Action(ActionVerb.WAIT), dt_physics=0.5)
            log.append(_firefly_fingerprint(world))
        runs.append(log)
    assert runs[0] == runs[1]
    # And the schedule actually produced events in that window.
    assert any(frame for frame in runs[0])


def test_flat_debug_arena_has_no_ambient_micro_events():
    world = _flat(seed=99)
    for _ in range(300):
        world.step_simulation(Action(ActionVerb.WAIT), dt_physics=0.5)
    assert not [e for e in world.entities
                if e.startswith(TerrariumHabitat.AMBIENT_MOTE_ID_PREFIX)]


def test_restored_firefly_entity_expires_cleanly():
    """A save carries the entity table but not the drift record; the orphan fades."""
    world = _layered(seed=11)
    from mochi.core.entities import create_toy
    stale = create_toy(entity_id="firefly_mote_9", position=Vec2D(6.0, 7.0),
                       color=ColorType.YELLOW, shape=ShapeType.STAR, name="firefly_mote_9")
    world.entities[stale.id] = stale
    world.step_physics(0.5)
    assert stale.id not in world.entities
    assert stale.id not in world.ambient_motes


def test_reset_clears_play_and_ambient_state():
    world = _layered(seed=5)
    from mochi.core.entities import create_toy
    ball = world.spawn_entity("toy", "circle", "blue", 5.0, 5.0)
    world.toy_velocities[ball] = Vec2D(1.0, 0.0)
    stale = create_toy(entity_id="firefly_mote_1", position=Vec2D(6.0, 7.0),
                       color=ColorType.YELLOW, shape=ShapeType.STAR, name="firefly_mote_1")
    world.entities[stale.id] = stale
    world.ambient_motes[stale.id] = {"vx": 0.2, "vy": 0.0, "time_left": 5.0}
    world.taste_outcome = "tart"
    world.last_chime_pulse = {"entity_id": "x"}
    world.reset()
    assert world.toy_velocities == {}
    assert world.ambient_motes == {}
    assert world.taste_tags == {}
    assert world.taste_outcome is None
    assert world.last_chime_pulse is None
    assert not [e for e in world.entities
                if e.startswith(TerrariumHabitat.AMBIENT_MOTE_ID_PREFIX)]

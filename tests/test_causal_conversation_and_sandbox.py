"""Tests for MVP-0.10 Consequential Sandbox, PUSH Action, Nest Recovery, and Grounded Conversation."""

import pytest
import torch
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionOutcome, ActionStatus, ActionVerb
from mochi.actions.validator import ActionValidator
from mochi.brain.causal import MochiCausalBrain, RollingInteractionContext
from mochi.brain.selection import compute_valid_action_mask
from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState, PhysiologyEngine
from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState
from mochi.sim.world import ToyWorld
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.protocol import SayCommand, parse_player_command
from mochi.terrarium.session import TerrariumSession


class TestPushActionAndAffordances:
    """Test suite verifying PUSH semantics, reach limits, displacement, and mask validation."""

    def test_push_verb_vocabulary(self):
        """Verify ActionVerb contains exactly 6 verbs: LOOK, APPROACH, RETREAT, EAT, PUSH, WAIT."""
        verbs = [v.value for v in ActionVerb]
        assert verbs == ["look", "approach", "retreat", "eat", "push", "wait"]

    def test_push_affordance_reach_validation(self):
        """PUSH requires target in reach distance and target must be movable."""
        creature_pos = Vec2D(0.0, 0.0)

        movable_close = Entity(
            id="toy_1", name="toy_1", shape=ShapeType.STAR, color=ColorType.BLUE,
            entity_type=EntityType.TOY, position=Vec2D(0.3, 0.0),
            affordances=Affordance(is_edible=False, is_movable=True), radius=0.1,
        )
        movable_far = Entity(
            id="toy_2", name="toy_2", shape=ShapeType.STAR, color=ColorType.BLUE,
            entity_type=EntityType.TOY, position=Vec2D(1.5, 0.0),
            affordances=Affordance(is_edible=False, is_movable=True), radius=0.1,
        )
        immovable_close = Entity(
            id="rock_1", name="rock_1", shape=ShapeType.SQUARE, color=ColorType.YELLOW,
            entity_type=EntityType.OBSTACLE, position=Vec2D(0.3, 0.0),
            affordances=Affordance(is_edible=False, is_movable=False), radius=0.1,
        )

        entities = {
            "toy_1": movable_close,
            "toy_2": movable_far,
            "rock_1": immovable_close,
        }

        # 1. Movable within reach -> valid
        act1 = Action(verb=ActionVerb.PUSH, target_id="toy_1")
        val1, stat1, _ = ActionValidator.validate_and_clamp(
            act1, creature_pos, entities, reach_distance=0.6, view_distance=15.0
        )
        assert stat1 == ActionStatus.SUCCESS
        assert val1.verb == ActionVerb.PUSH

        # 2. Movable out of reach -> rejected out of range, clamped to WAIT
        act2 = Action(verb=ActionVerb.PUSH, target_id="toy_2")
        val2, stat2, _ = ActionValidator.validate_and_clamp(
            act2, creature_pos, entities, reach_distance=0.6, view_distance=15.0
        )
        assert stat2 == ActionStatus.REJECTED_OUT_OF_RANGE
        assert val2.verb == ActionVerb.WAIT

        # 3. Immovable within reach -> rejected not movable, clamped to WAIT
        act3 = Action(verb=ActionVerb.PUSH, target_id="rock_1")
        val3, stat3, _ = ActionValidator.validate_and_clamp(
            act3, creature_pos, entities, reach_distance=0.6, view_distance=15.0
        )
        assert stat3 == ActionStatus.REJECTED_NOT_MOVABLE
        assert val3.verb == ActionVerb.WAIT

    def test_compute_valid_action_mask_push(self):
        """Action mask should enable PUSH only when a movable entity is within reach distance."""
        close_toy = PerceivedEntity(
            id="toy_1", shape=ShapeType.STAR, color=ColorType.BLUE,
            entity_type=EntityType.TOY, rel_x=0.4, rel_y=0.0, distance=0.4,
            is_edible=False, is_movable=True, is_inspectable=True,
        )
        obs_close = Observation(
            body_state=BodyState(),
            perceived_entities=[close_toy],
        )
        verbs = list(ActionVerb)
        mask_close = compute_valid_action_mask(obs_close, verbs, reach_distance=0.6)
        push_idx = verbs.index(ActionVerb.PUSH)
        assert mask_close[push_idx].item() is True

        obs_empty = Observation(
            body_state=BodyState(),
            perceived_entities=[],
        )
        mask_empty = compute_valid_action_mask(obs_empty, verbs, reach_distance=0.6)
        assert mask_empty[push_idx].item() is False

    def test_push_physical_displacement_in_habitat(self):
        """Executing PUSH in habitat displaces movable target and records displacement."""
        hab = TerrariumHabitat(seed=42)
        hab.creature_pos = Vec2D(5.0, 5.0)

        # Place movable toy at (5.3, 5.0)
        toy = Entity(
            id="test_toy",
            name="test_toy",
            shape=ShapeType.STAR,
            color=ColorType.BLUE,
            entity_type=EntityType.TOY,
            position=Vec2D(5.3, 5.0),
            affordances=Affordance(is_edible=False, is_movable=True),
        )
        hab.entities["test_toy"] = toy

        initial_toy_x = toy.position.x
        outcome, deltas = hab.apply_cognitive_action(Action(verb=ActionVerb.PUSH, target_id="test_toy"))

        assert outcome.status == ActionStatus.SUCCESS
        assert outcome.displacement > 0.5
        assert toy.position.x > initial_toy_x
        assert deltas.get("displacement", 0.0) > 0.5


class TestNestPhysiologyAndResting:
    """Test suite verifying nest homeostatic consequences (3x fatigue recovery)."""

    def test_wait_in_nest_fatigue_recovery(self):
        """Waiting inside nest provides substantially stronger fatigue recovery than outside nest."""
        phys = PhysiologyEngine()

        # 1. Wait outside nest
        state_outside = BodyState(energy=0.8, hunger=0.2, fatigue=0.8, curiosity=0.5)
        new_state_out, deltas_out = phys.step(
            current=state_outside,
            action_verb="wait",
            in_nest=False,
        )
        recovery_out = state_outside.fatigue - new_state_out.fatigue

        # 2. Wait inside nest
        state_inside = BodyState(energy=0.8, hunger=0.2, fatigue=0.8, curiosity=0.5)
        new_state_in, deltas_in = phys.step(
            current=state_inside,
            action_verb="wait",
            in_nest=True,
        )
        recovery_in = state_inside.fatigue - new_state_in.fatigue

        assert recovery_in >= 2.5 * recovery_out
        assert deltas_in["delta_fatigue"] < deltas_out["delta_fatigue"]

    def test_habitat_in_nest_detection(self):
        """TerrariumHabitat detects whether creature is inside nest boundaries."""
        hab = TerrariumHabitat(seed=42)
        # Nest center is (2.5, 2.5), radius 1.8
        hab.creature_pos = Vec2D(2.5, 2.5)
        assert hab.is_in_nest() is True

        hab.creature_pos = Vec2D(8.0, 8.0)
        assert hab.is_in_nest() is False


class TestWanderingMoteAndCuriosityNovelty:
    """Test suite verifying wandering mote dynamics and event-based curiosity."""

    def test_wandering_mote_trajectory_and_speed(self):
        """Wandering mote moves smoothly at ~0.2-0.4 m/s and bounces at boundaries."""
        hab = TerrariumHabitat(seed=42)
        assert "wandering_mote" in hab.entities
        mote = hab.entities["wandering_mote"]

        pos_start = Vec2D(mote.position.x, mote.position.y)
        # Step physics for 1.0 second (20 steps of 0.05s)
        for _ in range(20):
            hab.step_physics(0.05)

        pos_end = mote.position
        dist_moved = pos_start.distance_to(pos_end)
        speed = dist_moved / 1.0
        assert 0.15 <= speed <= 0.50
        assert 0.5 <= mote.position.x <= hab.width - 0.5
        assert 0.5 <= mote.position.y <= hab.height - 0.5

    def test_curiosity_does_not_continuously_saturate(self):
        """Repeatedly looking at unchanged familiar entities decays curiosity rather than saturating at 1.0."""
        hab = TerrariumHabitat(seed=42)
        hab.creature_pos = Vec2D(8.0, 6.0)

        # First observation registers entities into seen_entity_ids
        n1 = hab.count_novel_stimuli()
        assert n1 > 0  # Initial discovery

        # Consecutive ticks without new entities -> novelty count is 0
        n2 = hab.count_novel_stimuli()
        assert n2 == 0
        n3 = hab.count_novel_stimuli()
        assert n3 == 0

        # Step physiology across 15 ticks with novelty=0 -> curiosity should decay, not saturate
        hab.body_state = BodyState(energy=0.8, hunger=0.2, fatigue=0.1, curiosity=0.8)
        for _ in range(15):
            novel_count = hab.count_novel_stimuli()
            hab.body_state, _ = hab.physiology.step(
                current=hab.body_state,
                action_verb="wait",
                novel_stimuli_count=novel_count,
            )
        assert hab.body_state.curiosity < 0.65  # Decayed naturally


class TestConversationAndGroundedSpeech:
    """Dialogue commands, bounded context, and experimental prefix-conditioned generation."""

    def test_say_command_parsing(self):
        """parse_player_command parses valid 'say' commands and bounds length."""
        cmd = parse_player_command({"command": "say", "text": "look at red berry"})
        assert isinstance(cmd, SayCommand)
        assert cmd.text == "look at red berry"

        long_text = "x" * 200
        cmd_bounded = parse_player_command({"command": "say", "text": long_text})
        assert len(cmd_bounded.text) <= 128

    def test_rolling_interaction_context_bounded(self):
        """RollingInteractionContext strictly enforces token bound."""
        ctx = RollingInteractionContext(max_tokens=20)
        ctx.append_tokens(list(range(15)))
        assert len(ctx) == 15

        ctx.append_tokens(list(range(100, 115)))
        assert len(ctx) == 20
        # Check oldest were dropped and only the last 20 tokens remain
        expected = list(range(15))[-5:] + list(range(100, 115))
        assert ctx.token_ids == expected
        assert len(ctx.token_ids) == 20

    def test_grounded_speech_conditions_on_embodied_state(self):
        """generate_grounded_speech receives multimodal prefix and produces bounded non-empty utterance."""
        with torch.random.fork_rng(devices=[]):
            brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", seed=0)
            red_ent = PerceivedEntity(
                id="red_c", shape=ShapeType.CIRCLE, color=ColorType.RED,
                entity_type=EntityType.FOOD, rel_x=1.0, rel_y=0.0, distance=1.0,
                is_edible=True, is_movable=True, is_inspectable=True,
            )
            obs = Observation(
                body_state=BodyState(energy=0.7, hunger=0.2, fatigue=0.1, curiosity=0.8),
                perceived_entities=[red_ent],
                caretaker=CaretakerPercept(present=True, distance=1.5),
            )

            brain.context.clear()
            brain.context.append_text("Caretaker: red\nMochi:", brain.tokenizer)
            speech = brain.generate_grounded_speech(obs, max_new_tokens=12, temperature=0.7)
            assert isinstance(speech, str)
            assert len(speech) > 0
            # Must not crash and should produce bounded text
            assert len(speech.split()) <= 20

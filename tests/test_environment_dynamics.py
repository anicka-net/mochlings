"""Tests for MVP-0.11 environment dynamics profiles in ToyWorld.

The legacy profile must remain bit-identical to the pre-0.11 dynamics (flat
EAT reward, LOOK-based novelty counting, fixed default layout). The
mvp-0.11 profile introduces event-based novelty, need-modulated EAT reward,
and seeded per-seed entity layouts.
"""

from __future__ import annotations

import pytest

from mochi.actions.schema import Action, ActionVerb
from mochi.core.entities import ColorType, ShapeType, create_food
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.sim.world import ToyWorld, WORLD_DYNAMICS_PROFILES


def _eat_action(target_id: str) -> Action:
    return Action(verb=ActionVerb.EAT, target_id=target_id)


def _wait_action() -> Action:
    return Action(verb=ActionVerb.WAIT)


class TestProfileSelection:
    def test_known_profiles_exposed(self):
        assert WORLD_DYNAMICS_PROFILES == ("legacy", "mvp-0.11")

    def test_default_profile_is_legacy(self):
        world = ToyWorld(seed=42)
        assert world.dynamics_profile == "legacy"

    def test_unknown_profile_rejected(self):
        with pytest.raises(ValueError, match="Unknown dynamics profile"):
            ToyWorld(seed=42, dynamics="mvp-0.12")


class TestLegacyProfileUnchanged:
    def test_default_layout_entities_present(self):
        world = ToyWorld(seed=42)
        assert set(world.entities) == {"food_1", "food_2", "toy_1", "obs_1"}
        assert world.entities["food_1"].position == Vec2D(13.0, 11.0)
        assert world.entities["food_2"].position == Vec2D(6.0, 12.5)
        assert world.entities["toy_1"].position == Vec2D(11.5, 7.0)
        assert world.entities["obs_1"].position == Vec2D(8.0, 8.0)

    def test_flat_eat_reward_ignores_hunger(self):
        """Legacy EAT reward stays flat regardless of need state."""
        for hunger in (0.0, 0.5, 1.0):
            world = ToyWorld(seed=42)
            world.body_state = BodyState(energy=0.5, hunger=hunger, fatigue=0.1, curiosity=0.5)
            world.creature_pos = Vec2D(10.0, 10.0)
            world.entities["food_near"] = create_food(
                entity_id="food_near",
                position=Vec2D(10.5, 10.0),
                nutrition=0.45,
                name="food_near",
            )
            _, outcome, _ = world.step(_eat_action("food_near"))
            assert outcome.status.value == "success"
            assert outcome.reward == pytest.approx(1.9)

    def test_legacy_novelty_is_inspection_based(self):
        """Legacy novelty counts uninspected visible entities on every tick."""
        world = ToyWorld(seed=42)
        assert world.inspected_entity_ids == set()
        visible_uninspected = sum(
            1
            for e in world.entities.values()
            if world.creature_pos.distance_to(e.position) <= world.view_distance
        )
        assert visible_uninspected == 4

        # Two consecutive WAIT steps: legacy novelty stays at 4 every tick,
        # driving repeated positive curiosity deltas.
        _, _, deltas1 = world.step(_wait_action())
        _, _, deltas2 = world.step(_wait_action())
        assert deltas1["delta_curiosity"] > 0.0
        assert deltas2["delta_curiosity"] > 0.0


class TestNeedModulatedReward:
    def _eat_reward_at_hunger(self, hunger: float) -> float:
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        world.body_state = BodyState(energy=0.5, hunger=hunger, fatigue=0.1, curiosity=0.5)
        world.creature_pos = Vec2D(10.0, 10.0)
        world.entities.clear()
        world.entities["food_near"] = create_food(
            entity_id="food_near",
            position=Vec2D(10.5, 10.0),
            nutrition=0.45,
            name="food_near",
        )
        _, outcome, _ = world.step(_eat_action("food_near"))
        assert outcome.status.value == "success"
        return outcome.reward

    def test_hungry_creature_receives_full_legacy_reward(self):
        assert self._eat_reward_at_hunger(1.0) == pytest.approx(1.9)

    def test_satiated_creature_receives_quarter_reward(self):
        assert self._eat_reward_at_hunger(0.0) == pytest.approx(1.9 * 0.25)

    def test_reward_scales_linearly_with_hunger(self):
        r_low = self._eat_reward_at_hunger(0.2)
        r_high = self._eat_reward_at_hunger(0.8)
        expected_low = 1.9 * (0.25 + 0.75 * 0.2)
        expected_high = 1.9 * (0.25 + 0.75 * 0.8)
        assert r_low == pytest.approx(expected_low)
        assert r_high == pytest.approx(expected_high)
        assert r_high > r_low

    def test_look_and_push_rewards_unchanged(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        world.creature_pos = Vec2D(10.0, 10.0)
        _, outcome, _ = world.step(Action(verb=ActionVerb.LOOK, target_id="food_1"))
        assert outcome.reward == pytest.approx(0.05)


class TestEventBasedNovelty:
    def test_all_visible_entities_novel_exactly_once(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        visible = sum(
            1
            for e in world.entities.values()
            if world.creature_pos.distance_to(e.position) <= world.view_distance
        )
        assert visible == len(world.entities)
        assert world.count_novel_stimuli() == visible
        assert world.count_novel_stimuli() == 0
        assert world.count_novel_stimuli() == 0

    def test_entities_outside_view_are_not_novel(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        world.entities.clear()
        world.seen_entity_ids.clear()
        world.entities["far_food"] = create_food(
            entity_id="far_food",
            position=Vec2D(10.0, 24.0),
            nutrition=0.4,
            name="far_food",
        )
        assert world.count_novel_stimuli() == 0
        # Perceiving it later counts it exactly once.
        world.creature_pos = Vec2D(10.0, 15.0)
        assert world.count_novel_stimuli() == 1
        assert world.count_novel_stimuli() == 0

    def test_physiology_receives_event_novelty(self):
        """Curiosity rises on the first perceived tick, then decays without new events."""
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        _, _, deltas1 = world.step(_wait_action())
        assert world.count_novel_stimuli() == 0  # first step consumed all events
        assert deltas1["delta_curiosity"] > 0.0
        _, _, deltas2 = world.step(_wait_action())
        assert deltas2["delta_curiosity"] <= 0.0

    def test_seen_ids_reset_with_world(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        world.step(_wait_action())
        assert world.seen_entity_ids
        world.reset(seed=42)
        assert world.seen_entity_ids == set()
        assert world.count_novel_stimuli() == len(world.entities)


class TestSeededLayouts:
    def test_same_seed_same_layout(self):
        def layout_of(seed: int):
            world = ToyWorld(seed=seed, dynamics="mvp-0.11")
            return {
                eid: (
                    round(e.position.x, 6),
                    round(e.position.y, 6),
                    e.color,
                    e.shape,
                    getattr(e.affordances, "nutrition", None),
                )
                for eid, e in world.entities.items()
            }

        assert layout_of(7) == layout_of(7)
        assert layout_of(7) != layout_of(8)
        assert layout_of(100) != layout_of(101)

    def test_layout_after_reset_is_stable(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        before = {eid: e.position for eid, e in world.entities.items()}
        world.step(_wait_action())
        world.reset(seed=42)
        after = {eid: e.position for eid, e in world.entities.items()}
        assert before == after

    def test_layout_types_follow_cue_mapping(self):
        for seed in range(20):
            world = ToyWorld(seed=seed, dynamics="mvp-0.11")
            foods = [e for e in world.entities.values() if e.entity_type.value == "food"]
            toys = [e for e in world.entities.values() if e.entity_type.value == "toy"]
            obstacles = [e for e in world.entities.values() if e.entity_type.value == "obstacle"]
            assert 2 <= len(foods) <= 4
            assert 1 <= len(toys) <= 3
            assert 1 <= len(obstacles) <= 2
            for f in foods:
                assert f.color in (ColorType.RED, ColorType.GREEN)
                assert f.shape in (ShapeType.CIRCLE, ShapeType.TRIANGLE)
                assert 0.25 <= f.affordances.nutrition <= 0.6
            for t in toys:
                assert t.color in (ColorType.BLUE, ColorType.YELLOW)
                assert t.shape in (ShapeType.STAR, ShapeType.SQUARE)
            for o in obstacles:
                assert o.color == ColorType.YELLOW
                assert o.shape == ShapeType.SQUARE

    def test_no_entity_spawns_on_top_of_creature(self):
        for seed in range(20):
            world = ToyWorld(seed=seed, dynamics="mvp-0.11")
            for e in world.entities.values():
                assert world.creature_pos.distance_to(e.position) >= 1.5

    def test_cramped_world_raises_instead_of_violating_distances(self):
        """Placement exhaustion must fail loudly, not return an invalid position.

        Regression for the review finding that a 6x6 world silently produced
        a 0.19m creature distance and 0.36m entity-pair distance after the
        50-attempt search gave up.
        """
        with pytest.raises(ValueError, match="Cannot place 'food_"):
            ToyWorld(seed=42, width=6, height=6, dynamics="mvp-0.11")

    def test_placement_invariants_hold_across_many_default_worlds(self):
        """No default-size world may ever violate the declared minimums."""
        for seed in range(50):
            world = ToyWorld(seed=seed, dynamics="mvp-0.11")
            positions = [e.position for e in world.entities.values()]
            for pos in positions:
                assert world.creature_pos.distance_to(pos) >= 1.5
            for i, a in enumerate(positions):
                for b in positions[i + 1 :]:
                    assert a.distance_to(b) >= 1.0


class TestSerialization:
    def test_to_dict_records_profile_and_seen_ids(self):
        world = ToyWorld(seed=42, dynamics="mvp-0.11")
        world.step(_wait_action())
        state = world.to_dict()
        assert state["dynamics_profile"] == "mvp-0.11"
        assert state["seen_entity_ids"] == sorted(world.seen_entity_ids)
        assert set(state["seen_entity_ids"]) == set(world.entities)

    def test_legacy_to_dict_records_profile(self):
        world = ToyWorld(seed=42)
        assert world.to_dict()["dynamics_profile"] == "legacy"

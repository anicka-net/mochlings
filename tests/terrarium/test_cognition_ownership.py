"""Ownership-extraction tests: per-creature cognition in CognitionState, shared runtime in the session.

Covers the October 28 demo cognition slice: TerrariumSession keeps one
primary cognition owner (`primary_cognition`, a CognitionState holding the
brain with its attached memory bank, appearance, cadence, utterance state,
action-event sequencing and learning-plane buffers) while shared runtime
control (pause/speed, simulation time, command-ack bookkeeping, timeline
epoch) stays on the session. All historical attribute names keep working
through explicit forwarding properties. No fake second actor and no
shared-world multi-creature runtime is claimed here: the two-container test
below proves ownership isolation only.
"""

import random

import pytest

from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, EngramContent, EngramMetadata
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cognition import CognitionState
from mochi.terrarium.session import TerrariumSession

CKPT = "checkpoints/grounding/childes_mvp07b_bridge.pt"
ANCESTOR = "qyxu1994/instanton-childes-heavy"

FORWARDED_FIELDS = (
    "brain", "memory_bank", "appearance", "cognition_interval",
    "time_since_last_cognition", "latest_written_engram_id",
    "last_decision_latency_ms", "last_caretaker_utterance",
    "last_mochi_utterance", "last_mochi_utterance_seq",
    "last_paired_prob_deltas", "action_event_seq",
    "sleep_consolidation_count", "last_sleep_consolidation_audit",
    "decision_history", "last_engram_write", "consolidation_events",
)


class _StubBrain:
    """Minimal brain stand-in recording resets; no model required."""

    def __init__(self) -> None:
        self.reset_calls = []

    def reset(self, seed=None) -> None:
        self.reset_calls.append(seed)


def _make_engram(bank: EngramMemoryBank, tick: int = 0) -> Engram:
    content = EngramContent(
        perceptual_features=[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5, 1.0],
        body_state_before={"energy": 0.5, "hunger": 0.7, "fatigue": 0.1, "curiosity": 0.6},
        action_verb="eat",
        outcome_delta={"delta_energy": 0.1, "delta_hunger": -0.2, "reward": 1.0},
        target_id="red_berry",
    )
    engram = Engram.create(
        key=[1.0] * 15,
        content=content,
        metadata=EngramMetadata(timestamp=tick, salience=0.5),
    )
    bank.insert(engram)
    return engram


def _stub_cognition() -> CognitionState:
    return CognitionState(
        brain=_StubBrain(),
        memory_bank=EngramMemoryBank(capacity=8),
        appearance=MochlingAppearance(pattern_seed=42),
    )


# --- Container-level ownership (no model, no session) ------------------


def test_cognition_state_owns_exact_instances():
    """The container stores the exact brain/bank/appearance objects passed in."""
    brain = _StubBrain()
    bank = EngramMemoryBank(capacity=8)
    appearance = MochlingAppearance(pattern_seed=7)
    cog = CognitionState(brain=brain, memory_bank=bank, appearance=appearance)
    assert cog.brain is brain
    assert cog.memory_bank is bank
    assert cog.appearance is appearance
    assert cog.cognition_interval == pytest.approx(0.4)
    assert cog.time_since_last_cognition == 0.0
    assert cog.decision_history == []
    assert cog.consolidation_events == []
    assert cog.last_engram_write is None


def test_cognition_state_reset_retains_instances_and_clears_buffers():
    """reset() clears engrams, buffers and utterances while keeping instances."""
    cog = _stub_cognition()
    engram = _make_engram(cog.memory_bank)
    assert len(cog.memory_bank) == 1

    cog.latest_written_engram_id = engram.id
    cog.time_since_last_cognition = 0.31
    cog.last_caretaker_utterance = "hello there"
    cog.last_mochi_utterance = "hello!"
    cog.last_mochi_utterance_seq = 3
    cog.last_paired_prob_deltas = {"delta_p_look": 0.01}
    cog.action_event_seq = 12
    cog.sleep_consolidation_count = 2
    cog.last_sleep_consolidation_audit = {"merged_count": 1}
    cog.decision_history.append({"tick": 1})
    cog.last_engram_write = {"tick": 1, "id": engram.id}
    cog.consolidation_events.append({"tick": 1})
    cog.last_decision_latency_ms = 5.5

    brain_before = cog.brain
    bank_before = cog.memory_bank
    appearance_before = cog.appearance
    cog.reset(seed=123)

    # Exact instances retained (brain re-seeds internally, bank clears in place)
    assert cog.brain is brain_before
    assert cog.memory_bank is bank_before
    assert cog.appearance is appearance_before
    assert cog.brain.reset_calls == [123]
    assert len(cog.memory_bank) == 0

    # Per-creature state fully cleared
    assert cog.latest_written_engram_id is None
    assert cog.time_since_last_cognition == 0.0
    assert cog.last_caretaker_utterance is None
    assert cog.last_mochi_utterance is None
    assert cog.last_mochi_utterance_seq == 0
    assert cog.last_paired_prob_deltas is None
    assert cog.action_event_seq == 0
    assert cog.sleep_consolidation_count == 0
    assert cog.last_sleep_consolidation_audit is None
    assert cog.decision_history == []
    assert cog.last_engram_write is None
    assert cog.consolidation_events == []
    assert cog.last_decision_latency_ms == 0.0


def test_two_cognition_states_are_independent():
    """Buffer/instance isolation across containers only — NOT a shared-world
    two-creature runtime claim (that requires actor-explicit shared habitat
    stepping, owned by the coordinator's slice)."""
    cog_a = _stub_cognition()
    cog_b = _stub_cognition()
    _make_engram(cog_a.memory_bank)
    cog_a.decision_history.append({"tick": 1})
    cog_a.last_mochi_utterance = "a"

    assert cog_a.brain is not cog_b.brain
    assert cog_a.memory_bank is not cog_b.memory_bank
    assert cog_a.appearance is not cog_b.appearance
    assert len(cog_a.memory_bank) == 1
    assert len(cog_b.memory_bank) == 0
    assert cog_b.decision_history == []
    assert cog_b.last_mochi_utterance is None


# --- Session-level ownership (real brain, real checkpoint) --------------

@pytest.fixture(scope="module")
def session():
    """One shared test terrarium session; mutating tests reset it first."""
    return TerrariumSession(
        checkpoint_path=CKPT,
        ancestor_name=ANCESTOR,
        seed=42,
        device="cpu",
    )


def test_legacy_names_are_forwarding_properties_not_storage(session):
    """Legacy session attributes are views on the CognitionState container."""
    assert isinstance(session.primary_cognition, CognitionState)
    for field in FORWARDED_FIELDS:
        assert field not in vars(session)
        assert hasattr(session, field)


def test_shared_runtime_fields_remain_session_owned(session):
    """Session-level runtime control is not stored on the creature's container."""
    for field in ("seed", "device", "ancestor_name", "checkpoint_path", "habitat",
                  "is_paused", "speed_multiplier", "simulation_time",
                  "last_applied_player_seq", "_last_say_ack", "timeline_epoch",
                  "_pending_presentation_sync"):
        assert field in vars(session)
        assert field not in vars(session.primary_cognition)


def test_forwarding_is_bidirectionally_consistent(session):
    """Writes through legacy names reach the container and vice versa."""
    session.reset_world(seed=42)
    cog = session.primary_cognition

    # Legacy -> container
    session.time_since_last_cognition = 0.2
    session.last_caretaker_utterance = "who's a good mochi"
    session.last_mochi_utterance = "me!"
    session.last_mochi_utterance_seq = 4
    session.last_paired_prob_deltas = {"delta_p_wait": 0.02}
    session.action_event_seq = 9
    session.latest_written_engram_id = "eng-xyz"
    session.sleep_consolidation_count = 1
    session.last_decision_latency_ms = 3.25
    assert cog.time_since_last_cognition == pytest.approx(0.2)
    assert cog.last_caretaker_utterance == "who's a good mochi"
    assert cog.last_mochi_utterance == "me!"
    assert cog.last_mochi_utterance_seq == 4
    assert cog.last_paired_prob_deltas == {"delta_p_wait": 0.02}
    assert cog.action_event_seq == 9
    assert cog.latest_written_engram_id == "eng-xyz"
    assert cog.sleep_consolidation_count == 1
    assert cog.last_decision_latency_ms == pytest.approx(3.25)

    # Container -> legacy
    cog.time_since_last_cognition = 0.35
    cog.last_mochi_utterance_seq = 5
    cog.decision_history.append({"tick": 2})
    assert session.time_since_last_cognition == pytest.approx(0.35)
    assert session.last_mochi_utterance_seq == 5
    # Mutable buffers are the live container objects (no copies, no duplication)
    assert session.decision_history is cog.decision_history
    assert session.decision_history == [{"tick": 2}]
    session.decision_history.pop()
    assert cog.decision_history == []

    # Appearance reassignment (used by load_world) rebinds on the container
    new_look = MochlingAppearance(pattern_seed=99)
    session.appearance = new_look
    assert session.primary_cognition.appearance is new_look
    assert session.appearance is new_look


def test_brain_bank_context_and_rng_instances_retained_across_reset(session):
    """reset_world keeps the exact brain/bank/appearance/context/selector and
    re-seeds the action-selector RNG deterministically."""
    cog = session.primary_cognition
    brain = session.brain
    bank = session.memory_bank
    appearance = session.appearance
    context = session.brain.context
    selector = session.brain.action_selector

    session.reset_world(seed=777)

    assert session.primary_cognition is cog
    assert session.brain is brain
    assert session.memory_bank is bank
    assert session.appearance is appearance
    assert session.brain.context is context
    assert session.brain.action_selector is selector
    # Selector RNG was re-seeded, not merely left over from prior draws
    assert session.brain.action_selector.rng.random() == random.Random(777).random()
    assert len(session.memory_bank) == 0
    assert len(session.brain.context) == 0


def test_reset_clears_per_creature_cognition_and_keeps_shared_runtime(session):
    """A reset wipes per-creature cognition but advances the session epoch."""
    session.reset_world(seed=42)
    state = session.step()
    assert state.tick == 1
    assert session.action_event_seq == 1
    assert len(session.decision_history) == 1

    epoch_before = session.timeline_epoch
    session.last_caretaker_utterance = "hello"
    session.last_mochi_utterance = "hi"
    session.last_mochi_utterance_seq = 1
    session.last_applied_player_seq = 5
    session.simulation_time = 12.5
    session.set_speed(2.0)
    session.set_paused(True)

    session.reset_world(seed=43)

    cog = session.primary_cognition
    assert cog.action_event_seq == 0
    assert cog.decision_history == []
    assert cog.consolidation_events == []
    assert cog.last_engram_write is None
    assert cog.latest_written_engram_id is None
    assert cog.time_since_last_cognition == 0.0
    assert cog.last_caretaker_utterance is None
    assert cog.last_mochi_utterance is None
    assert cog.last_mochi_utterance_seq == 0
    assert cog.sleep_consolidation_count == 0
    assert cog.last_sleep_consolidation_audit is None
    assert cog.last_paired_prob_deltas is None
    assert cog.last_decision_latency_ms == 0.0
    # Session-owned shared runtime bookkeeping
    assert session.simulation_time == 0.0
    assert session.timeline_epoch == epoch_before + 1
    assert session.last_applied_player_seq == 0
    assert session._last_say_ack is None
    assert session.is_paused is True  # pause is runtime control, not world state
    assert session.speed_multiplier == 2.0
    assert session.seed == 43
    # Leave the shared fixture in default runtime state for subsequent tests
    session.set_paused(False)
    session.set_speed(1.0)


def test_stepping_and_dialogue_flow_through_the_container(session):
    """Legacy runtime behaviour: stepping and saying update container state."""
    session.reset_world(seed=42)
    state = session.step()
    assert state.tick == 1
    assert session.primary_cognition.action_event_seq == 1
    assert len(session.primary_cognition.decision_history) == 1
    assert state.mochling.last_utterance is None
    assert state.mochling.action_event_seq == 1

    response = session.handle_say("hello little one")
    assert isinstance(response, str) and response
    assert session.primary_cognition.last_caretaker_utterance == "hello little one"
    assert session.primary_cognition.last_mochi_utterance == response
    assert session.primary_cognition.last_mochi_utterance_seq == 1

    fresh = session.get_world_state()
    assert fresh.mochling.last_utterance == response
    assert fresh.mochling.last_utterance_seq == 1
    assert fresh.learning_plane.decision_history == session.primary_cognition.decision_history


def test_save_load_roundtrip_restores_cognition_state(session, tmp_path):
    """Save 1.4 roundtrip restores per-creature cognition into the container
    without replacing the brain instance."""
    session.reset_world(seed=42)
    session.step()
    session.handle_say("good morning")
    if len(session.memory_bank) == 0:
        # Guarantee non-trivial bank content for the restore check
        _make_engram(session.memory_bank)
    assert len(session.memory_bank) > 0

    save_file = tmp_path / "cognition_save.json"
    ack = session.dispatch_command({"command": "save_world", "filepath": str(save_file)})
    assert ack["status"] == "ok"

    brain = session.brain
    bank = session.memory_bank
    bank_len = len(session.memory_bank)
    utterance = session.last_mochi_utterance
    appearance_dict = session.appearance.to_dict()

    load_ack = session.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    assert load_ack["status"] == "ok"

    assert session.brain is brain  # restored in place, never re-instantiated
    assert session.memory_bank is bank
    assert len(session.primary_cognition.memory_bank) == bank_len
    assert session.primary_cognition.last_caretaker_utterance == "good morning"
    assert session.primary_cognition.last_mochi_utterance == utterance
    assert session.primary_cognition.last_mochi_utterance_seq == 1
    assert session.primary_cognition.action_event_seq == 1
    assert session.appearance.to_dict() == appearance_dict
    # Loading starts a fresh presentation history on the container's buffers
    assert session.primary_cognition.decision_history == []
    assert session.primary_cognition.consolidation_events == []
    assert session.primary_cognition.last_engram_write is None

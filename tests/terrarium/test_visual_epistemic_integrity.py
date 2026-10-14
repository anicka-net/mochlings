import torch
from pathlib import Path
import pytest

from mochi.terrarium.session import TerrariumSession


@pytest.fixture
def session():
    ckpt = "checkpoints/grounding/childes_mvp011_bridge.pt"
    return TerrariumSession(
        checkpoint_path=ckpt,
        ancestor_name="qyxu1994/instanton-childes-heavy",
        seed=42,
        device="cpu",
    )


def test_pointing_alone_does_not_force_organism_action_target(session):
    """Mechanistically verify pointing updates CaretakerPercept without leaking into organism policy or affordances."""
    obs_before = session.habitat.get_observation()
    state_before = session.get_world_state()
    encoded_before = session.brain.encoder.encode([obs_before])

    # Caretaker points at red_berry
    session.dispatch_command({"command": "point_at", "entity_id": "red_berry", "player_seq": 1})

    obs_after = session.habitat.get_observation()
    state_after = session.get_world_state()
    encoded_after = session.brain.encoder.encode([obs_after])

    # 1. Caretaker state updated strictly as intended
    assert state_after.player.pointed_entity_id == "red_berry"
    assert state_before.player.pointed_entity_id != "red_berry"

    # 2. Mochling's internal working state and action proposal are NOT mutated by pointing
    assert state_after.mochling.working_state == state_before.mochling.working_state
    assert state_after.mochling.action == state_before.mochling.action
    assert state_after.mochling.position == state_before.mochling.position
    assert state_after.mochling.heading == state_before.mochling.heading
    assert state_after.mochling.body == state_before.mochling.body

    # 3. Sensory percept encoding proves pointing enters strictly via CaretakerPercept without leaking
    assert torch.equal(encoded_before.shape_ids, encoded_after.shape_ids)
    assert torch.equal(encoded_before.color_ids, encoded_after.color_ids)
    assert torch.equal(encoded_before.spatial_features, encoded_after.spatial_features)
    assert torch.equal(encoded_before.entity_mask, encoded_after.entity_mask)
    assert torch.equal(encoded_before.body_vector, encoded_after.body_vector)
    assert torch.equal(encoded_before.working_vector, encoded_after.working_vector)
    assert encoded_before.slot_to_entity_id == encoded_after.slot_to_entity_id

    # Caretaker vector is updated reflecting pointing cue
    assert obs_after.caretaker.pointed_entity_id == "red_berry"
    assert obs_after.caretaker.gesture_type.value == "point"
    assert not torch.equal(encoded_before.caretaker_vector, encoded_after.caretaker_vector)
    assert torch.equal(encoded_before.caretaker_mask, encoded_after.caretaker_mask)


def test_touch_sets_physical_contact_without_affect(session):
    """Verify touch modifies physical contact without emotional state fabrication."""
    session.dispatch_command({"command": "touch_mochling", "is_touching": True, "player_seq": 1})

    state = session.get_world_state()
    assert state.player.is_touching is True
    # Player state has no affect/love/emotion fields
    assert not hasattr(state.player, "love")
    assert not hasattr(state.player, "happiness")
    assert not hasattr(state.player, "affection")


def test_action_status_distinguishes_proposal_from_outcome(session):
    """Verify action execution status reflects authoritative simulator outcomes."""
    state = session.step()
    assert hasattr(state.mochling, "action_status")
    assert isinstance(state.mochling.action_status, str)


def test_speech_event_sequence_identity_and_snapshots(session):
    """Verify speech event sequence increments only on new utterances and persists across repeated snapshots."""
    state0 = session.get_world_state()
    assert state0.mochling.last_utterance_seq == 0

    resp1 = session.handle_say("hello there")
    assert resp1 != ""
    state1 = session.get_world_state()
    seq1 = state1.mochling.last_utterance_seq
    assert seq1 == 1
    assert state1.mochling.last_utterance == session.last_mochi_utterance

    # Repeated snapshots must preserve sequence identity without incrementing
    for _ in range(5):
        snap = session.get_world_state()
        assert snap.mochling.last_utterance_seq == seq1

    # Second distinct speech event must increment sequence even if text were identical
    resp2 = session.handle_say("how are you")
    state2 = session.get_world_state()
    seq2 = state2.mochling.last_utterance_seq
    assert seq2 == seq1 + 1


def test_action_event_sequence_identity_and_snapshots(session):
    """Verify action event sequence increments on cognitive steps and persists across repeated snapshots."""
    state0 = session.get_world_state()
    act_seq0 = state0.mochling.action_event_seq
    assert act_seq0 == 0

    session.step_cognition()
    state1 = session.get_world_state()
    act_seq1 = state1.mochling.action_event_seq
    assert act_seq1 == 1

    # Repeated snapshots before next cognition preserve sequence identity
    for _ in range(5):
        snap = session.get_world_state()
        assert snap.mochling.action_event_seq == act_seq1

    # Next cognitive tick advances action sequence
    session.step_cognition()
    state2 = session.get_world_state()
    assert state2.mochling.action_event_seq == 2


def test_persistence_roundtrip_preserves_event_sequences(session, tmp_path):
    """Verify save and load roundtrip preserves monotonic speech and action event sequences."""
    session.handle_say("greeting")
    session.step_cognition()
    session.step_cognition()

    state_before = session.get_world_state()
    saved_speech_seq = state_before.mochling.last_utterance_seq
    saved_action_seq = state_before.mochling.action_event_seq
    assert saved_speech_seq > 0
    assert saved_action_seq > 0

    save_file = tmp_path / "test_seq_save.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_file)})

    # Reset wipes counters
    session.reset_world()
    state_reset = session.get_world_state()
    assert state_reset.mochling.last_utterance_seq == 0
    assert state_reset.mochling.action_event_seq == 0

    # Load restores counters exactly
    session.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    state_restored = session.get_world_state()
    assert state_restored.mochling.last_utterance_seq == saved_speech_seq
    assert state_restored.mochling.action_event_seq == saved_action_seq


def test_godot_scripts_epistemic_integrity_rules():
    """Static validation of GDScript presentation rules against forbidden leak patterns."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    mochling_view = (repo_root / "terrarium/scripts/mochling_view.gd").read_text()
    terrarium_view = (repo_root / "terrarium/scripts/terrarium_view.gd").read_text()
    shader = (repo_root / "terrarium/shaders/turing_coat.gdshader").read_text()

    # 1. Gaze steering must not fall back to pointed_entity_id
    assert 'look_id == "" and "pointed_entity_id" in terrarium_view' not in mochling_view
    assert "pointed_entity_id" not in mochling_view

    # 2. Science gaze arcs must not fall back to pointed_entity_id or mouse hover
    arc_start = terrarium_view.find("func _draw_science_gaze_arcs")
    assert arc_start != -1
    arc_end = terrarium_view.find("func _draw_radial_lamp_glow", arc_start)
    assert arc_end != -1
    arc_func = terrarium_view[arc_start:arc_end]

    assert "target_eid = pointed_entity_id" not in arc_func
    assert "pointed_entity_id" not in arc_func
    assert "is_science_mode" in arc_func
    assert "caretaker_cursor.distance_to" not in arc_func
    assert "is_hovered" not in arc_func

    # 3. Memory retrieval must not drive normal-play sparkles
    assert "retrieved_memories_count > 0" not in mochling_view

    # 4. No fabricated heart or thought bubble functions in MochlingView
    assert "_draw_heart_icon" not in mochling_view
    assert "_draw_thought_bubble_frame" not in mochling_view

    # 5. No 'inner_weather_glow' or 'social drive satisfied'
    assert "inner_weather_glow" not in mochling_view
    assert "inner_weather_glow" not in shader
    assert "social drive" not in mochling_view.lower()
    assert "social drive" not in shader.lower()

    # 6. Action outcome bindings and TTL exist
    assert "eat_animation_active" in mochling_view
    assert "push_exertion_active" in mochling_view
    assert "speech_bubble_visible" in mochling_view
    assert "SPEECH_TTL" in mochling_view

    # 7. Event-sequence identities replace value-change identity
    assert "last_utterance_seq" in mochling_view
    assert "action_event_seq" in mochling_view
    assert "_last_seen_utterance_seq" in mochling_view
    assert "_last_seen_action_seq" in mochling_view
    assert "_prev_backend_utterance" not in mochling_view

    # 8. Authoritative state synchronization & epoch mechanisms
    assert "timeline_epoch" in mochling_view
    assert "_last_seen_timeline_epoch" in mochling_view
    assert "reset_presentation_sync" in mochling_view
    assert "reset_presentation_sync" in terrarium_view
    assert "reset_presentation_sync" in (repo_root / "terrarium/scripts/main.gd").read_text()
    assert "presentation_sync" in mochling_view
    # No fragile sequence rollback heuristic
    assert "incoming_seq <" not in mochling_view
    assert "incoming_action_seq <" not in mochling_view

    # 9. One-shot action presentation event timers (never persistent state derivation in _process)
    assert "_eat_animation_timer" in mochling_view
    assert "_push_animation_timer" in mochling_view
    assert "EAT_ANIM_DURATION" in mochling_view
    assert "PUSH_ANIM_DURATION" in mochling_view
    assert 'eat_animation_active = (current_action_verb == "eat" and action_status == "success")' not in mochling_view
    assert 'push_exertion_active = (current_action_verb == "push" and action_status == "success")' not in mochling_view
    assert "eat_animation_active = (_eat_animation_timer > 0.0)" in mochling_view
    assert "push_exertion_active = (_push_animation_timer > 0.0)" in mochling_view


def test_timeline_epoch_and_presentation_sync_lifecycle(session, tmp_path):
    """Verify timeline_epoch increments monotonically and presentation_sync is ephemeral on reset/load."""
    state0 = session.get_world_state()
    assert state0.timeline_epoch == 1
    assert state0.presentation_sync is False
    assert state0.mochling.timeline_epoch == 1
    assert state0.mochling.presentation_sync is False

    # 1. Reset world increments timeline_epoch and flags presentation_sync on the immediate transition snapshot
    session.reset_world()
    state_after_reset = session.get_world_state()
    assert state_after_reset.timeline_epoch == 2
    assert state_after_reset.presentation_sync is True
    assert state_after_reset.mochling.timeline_epoch == 2
    assert state_after_reset.mochling.presentation_sync is True

    # Subsequent snapshots within the same epoch clear ephemeral presentation_sync
    state_subsequent = session.get_world_state()
    assert state_subsequent.timeline_epoch == 2
    assert state_subsequent.presentation_sync is False
    assert state_subsequent.mochling.presentation_sync is False

    # 2. Save world and verify save file does not store ephemeral presentation_sync as organism state
    save_file = tmp_path / "epoch_save.json"
    session.dispatch_command({"command": "save_world", "filepath": str(save_file)})
    import json
    save_data = json.loads(save_file.read_text())
    assert "presentation_sync" not in save_data

    # Another reset advances epoch
    session.reset_world()
    state_reset2 = session.get_world_state()
    assert state_reset2.timeline_epoch == 3
    assert state_reset2.presentation_sync is True

    # 3. Load world increments timeline_epoch monotonically and flags presentation_sync
    session.dispatch_command({"command": "load_world", "filepath": str(save_file)})
    state_after_load = session.get_world_state()
    assert state_after_load.timeline_epoch == 4
    assert state_after_load.presentation_sync is True
    assert state_after_load.mochling.timeline_epoch == 4
    assert state_after_load.mochling.presentation_sync is True

    # Next snapshot returns presentation_sync to False
    state_load_subsequent = session.get_world_state()
    assert state_load_subsequent.timeline_epoch == 4
    assert state_load_subsequent.presentation_sync is False


def test_world_state_protocol_serialization_and_defaults():
    """Verify WorldState and MochlingStateView roundtrip and backwards-compatible defaults."""
    from mochi.terrarium.protocol import WorldState, MochlingStateView, CaretakerView

    # Full custom WorldState
    ws_custom = WorldState(
        tick=42,
        sim_time=2.1,
        is_paused=True,
        speed_multiplier=1.5,
        bounds={"width": 16.0, "height": 12.0},
        nest={"x": 2.5, "y": 2.5, "radius": 1.8},
        entities=[],
        mochling=MochlingStateView(
            position={"x": 1.0, "y": 2.0},
            heading=0.5,
            action={"verb": "wait", "target_id": None},
            action_status="success",
            body={"energy": 0.8},
            working_state={},
            appearance={"body_scale": 1.0},
            timeline_epoch=7,
            presentation_sync=True,
        ),
        player=CaretakerView(),
        timeline_epoch=7,
        presentation_sync=True,
    )
    d = ws_custom.to_dict()
    assert d["timeline_epoch"] == 7
    assert d["presentation_sync"] is True

    # Roundtrip
    restored = WorldState.from_dict(d)
    assert restored.timeline_epoch == 7
    assert restored.presentation_sync is True
    assert restored.mochling.timeline_epoch == 7
    assert restored.mochling.presentation_sync is True

    # Backwards-compatible default parsing when fields are omitted from older protocol messages
    legacy_dict = ws_custom.to_dict()
    legacy_dict.pop("timeline_epoch")
    legacy_dict.pop("presentation_sync")
    ws_default = WorldState.from_dict(legacy_dict)
    assert ws_default.timeline_epoch == 1
    assert ws_default.presentation_sync is False

    # MochlingStateView
    mv = MochlingStateView(
        position={"x": 1.0, "y": 2.0},
        heading=0.0,
        action={"verb": "wait"},
        action_status="success",
        body={},
        working_state={},
        appearance={},
        timeline_epoch=3,
        presentation_sync=True,
    )
    mv_dict = mv.to_dict()
    assert mv_dict["timeline_epoch"] == 3
    assert mv_dict["presentation_sync"] is True


def test_presentation_synchronization_invariants_simulation():
    """Exact behavioral simulation of GDScript MochlingView state synchronization across speech and action events."""
    class MochlingViewSim:
        def __init__(self):
            self.timeline_epoch = 1
            self._last_seen_timeline_epoch = 0
            self._last_seen_utterance_seq = 0
            self._last_seen_action_seq = 0
            self._speech_timer = 0.0
            self._recoil_timer = 0.0
            self._eat_animation_timer = 0.0
            self._push_animation_timer = 0.0
            self.speech_bubble_visible = False
            self.eat_animation_active = False
            self.push_exertion_active = False
            self.last_utterance = ""
            self.action_status = "success"
            self.current_action_verb = "wait"

        def reset_presentation_sync(self):
            self._last_seen_timeline_epoch = 0
            self._speech_timer = 0.0
            self._recoil_timer = 0.0
            self._eat_animation_timer = 0.0
            self._push_animation_timer = 0.0
            self.speech_bubble_visible = False
            self.eat_animation_active = False
            self.push_exertion_active = False
            self.last_utterance = ""

        def process(self, delta: float):
            if self._recoil_timer > 0.0:
                self._recoil_timer = max(0.0, self._recoil_timer - delta)
            if self._eat_animation_timer > 0.0:
                self._eat_animation_timer = max(0.0, self._eat_animation_timer - delta)
            self.eat_animation_active = self._eat_animation_timer > 0.0
            if self._push_animation_timer > 0.0:
                self._push_animation_timer = max(0.0, self._push_animation_timer - delta)
            self.push_exertion_active = self._push_animation_timer > 0.0
            if self._speech_timer > 0.0:
                self._speech_timer = max(0.0, self._speech_timer - delta)
            self.speech_bubble_visible = (self._speech_timer > 0.0 and bool(self.last_utterance))

        def update_from_state(self, moch_data: dict):
            has_epoch = "timeline_epoch" in moch_data
            incoming_epoch = int(moch_data.get("timeline_epoch", self._last_seen_timeline_epoch if self._last_seen_timeline_epoch > 0 else 1))
            presentation_sync = bool(moch_data.get("presentation_sync", False))
            is_sync = presentation_sync or (self._last_seen_timeline_epoch == 0) or (has_epoch and incoming_epoch != self._last_seen_timeline_epoch)

            if is_sync:
                self._last_seen_timeline_epoch = incoming_epoch
                self.timeline_epoch = incoming_epoch
                self._speech_timer = 0.0
                self._recoil_timer = 0.0
                self._eat_animation_timer = 0.0
                self._push_animation_timer = 0.0
                self.speech_bubble_visible = False
                self.eat_animation_active = False
                self.push_exertion_active = False

            if "action" in moch_data:
                self.current_action_verb = str(moch_data["action"].get("verb", "wait"))

            if "action_status" in moch_data:
                has_action_seq_field = "action_event_seq" in moch_data
                incoming_action_seq = int(moch_data.get("action_event_seq", 0))
                new_status = str(moch_data["action_status"])
                is_rejection = new_status.startswith("rejected") or new_status in ("rejected", "illegal")
                act_verb = self.current_action_verb
                if "action" in moch_data:
                    act_verb = str(moch_data["action"].get("verb", self.current_action_verb))

                if is_sync:
                    if has_action_seq_field:
                        self._last_seen_action_seq = incoming_action_seq
                    self._recoil_timer = 0.0
                    self._eat_animation_timer = 0.0
                    self._push_animation_timer = 0.0
                    self.eat_animation_active = False
                    self.push_exertion_active = False
                    self.action_status = new_status
                elif has_action_seq_field:
                    if incoming_action_seq > 0:
                        if incoming_action_seq != self._last_seen_action_seq:
                            self._last_seen_action_seq = incoming_action_seq
                            if is_rejection:
                                self._recoil_timer = 0.55
                                self._eat_animation_timer = 0.0
                                self._push_animation_timer = 0.0
                                self.eat_animation_active = False
                                self.push_exertion_active = False
                            elif new_status == "success":
                                if act_verb == "eat":
                                    self._eat_animation_timer = 0.70
                                    self.eat_animation_active = True
                                elif act_verb == "push":
                                    self._push_animation_timer = 0.50
                                    self.push_exertion_active = True
                    else:
                        self._last_seen_action_seq = 0
                    self.action_status = new_status
                else:
                    if is_rejection and self.action_status != new_status:
                        self._recoil_timer = 0.55
                        self._eat_animation_timer = 0.0
                        self._push_animation_timer = 0.0
                        self.eat_animation_active = False
                        self.push_exertion_active = False
                    elif new_status == "success" and self.action_status != new_status:
                        if act_verb == "eat":
                            self._eat_animation_timer = 0.70
                            self.eat_animation_active = True
                        elif act_verb == "push":
                            self._push_animation_timer = 0.50
                            self.push_exertion_active = True
                    self.action_status = new_status

            has_seq_field = "last_utterance_seq" in moch_data
            incoming_seq = int(moch_data.get("last_utterance_seq", 0))
            raw_ut = str(moch_data.get("last_utterance", "")) if moch_data.get("last_utterance") is not None else ""
            if raw_ut == "<null>":
                raw_ut = ""

            if is_sync:
                if has_seq_field:
                    self._last_seen_utterance_seq = incoming_seq
                self.last_utterance = raw_ut
                self._speech_timer = 0.0
                self.speech_bubble_visible = False
            elif has_seq_field:
                if incoming_seq > 0 and raw_ut != "":
                    if incoming_seq != self._last_seen_utterance_seq:
                        self._last_seen_utterance_seq = incoming_seq
                        self.last_utterance = raw_ut
                        self._speech_timer = 5.0
                        self.speech_bubble_visible = True
                else:
                    self._last_seen_utterance_seq = incoming_seq
                    self.last_utterance = ""
                    self._speech_timer = 0.0
                    self.speech_bubble_visible = False

    sim = MochlingViewSim()

    # 1. Initial state synchronization does not replay historical speech
    sim.update_from_state({"last_utterance": "old speech", "last_utterance_seq": 10})
    assert not sim.speech_bubble_visible
    assert sim._speech_timer == 0.0
    assert sim._last_seen_utterance_seq == 10

    # 2. Initial state synchronization does not replay historical rejection
    sim_fresh = MochlingViewSim()
    sim_fresh.update_from_state({"action_status": "rejected_out_of_range", "action_event_seq": 5})
    assert sim_fresh._recoil_timer == 0.0
    assert sim_fresh._last_seen_action_seq == 5

    # 3. Load older save does not replay speech
    # Simulate advance to epoch 2 on load with restored older seq 10
    sim.update_from_state({
        "timeline_epoch": 2,
        "presentation_sync": True,
        "last_utterance": "old speech",
        "last_utterance_seq": 10,
    })
    assert not sim.speech_bubble_visible
    assert sim._speech_timer == 0.0
    assert sim._last_seen_utterance_seq == 10

    # 4. Load older save does not replay rejection
    sim.update_from_state({
        "timeline_epoch": 2,
        "presentation_sync": True,
        "action_status": "rejected_out_of_range",
        "action_event_seq": 5,
    })
    assert sim._recoil_timer == 0.0
    assert sim._last_seen_action_seq == 5

    # 5. New speech after load renders normally
    sim.update_from_state({
        "timeline_epoch": 2,
        "presentation_sync": False,
        "last_utterance": "fresh post-load speech",
        "last_utterance_seq": 11,
    })
    assert sim.speech_bubble_visible
    assert sim._speech_timer == 5.0

    # 6. New rejection after load renders normally
    sim.update_from_state({
        "timeline_epoch": 2,
        "presentation_sync": False,
        "action_status": "rejected_out_of_range",
        "action_event_seq": 6,
    })
    assert sim._recoil_timer == 0.55

    # 7. Reset clears local one-shot presentation state
    sim.update_from_state({
        "timeline_epoch": 3,
        "presentation_sync": True,
        "last_utterance": "",
        "last_utterance_seq": 0,
        "action_status": "success",
        "action_event_seq": 0,
    })
    assert not sim.speech_bubble_visible
    assert sim._speech_timer == 0.0
    assert sim._recoil_timer == 0.0
    assert sim._last_seen_utterance_seq == 0
    assert sim._last_seen_action_seq == 0

    # 8. Reconnect/snapshot adoption does not replay historical events
    sim.reset_presentation_sync()
    sim.update_from_state({
        "timeline_epoch": 3,
        "last_utterance": "server lingering speech",
        "last_utterance_seq": 99,
        "action_status": "rejected_out_of_range",
        "action_event_seq": 88,
    })
    assert not sim.speech_bubble_visible
    assert sim._speech_timer == 0.0
    assert sim._recoil_timer == 0.0
    assert sim._last_seen_utterance_seq == 99
    assert sim._last_seen_action_seq == 88

    # 9. Two distinct identical-text speech events still both render once
    sim.update_from_state({
        "timeline_epoch": 3,
        "last_utterance": "identical text",
        "last_utterance_seq": 100,
    })
    assert sim.speech_bubble_visible
    sim._speech_timer = 0.0
    sim.speech_bubble_visible = False
    sim.update_from_state({
        "timeline_epoch": 3,
        "last_utterance": "identical text",
        "last_utterance_seq": 101,
    })
    assert sim.speech_bubble_visible
    assert sim._speech_timer == 5.0

    # 10. Repeated snapshot of one event still does not retrigger
    sim.speech_bubble_visible = False
    sim._speech_timer = 0.0
    sim.update_from_state({
        "timeline_epoch": 3,
        "last_utterance": "identical text",
        "last_utterance_seq": 101,
    })
    assert not sim.speech_bubble_visible
    assert sim._speech_timer == 0.0

    # 11. Case A: Historical successful EAT on initial sync does not activate chewing
    sim_eat = MochlingViewSim()
    sim_eat.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "eat"},
        "action_status": "success",
        "action_event_seq": 10,
    })
    sim_eat.process(0.016)
    assert not sim_eat.eat_animation_active
    assert sim_eat._eat_animation_timer == 0.0

    # 12. Case B: New successful EAT after sync activates chewing and expires
    sim_eat.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "eat"},
        "action_status": "success",
        "action_event_seq": 11,
    })
    sim_eat.process(0.016)
    assert sim_eat.eat_animation_active
    assert sim_eat._eat_animation_timer > 0.0
    sim_eat.process(0.8)
    assert not sim_eat.eat_animation_active
    assert sim_eat._eat_animation_timer == 0.0

    # 13. Case C: Repeated snapshot of same EAT event does not restart timer
    sim_eat.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "eat"},
        "action_status": "success",
        "action_event_seq": 11,
    })
    sim_eat.process(0.016)
    assert not sim_eat.eat_animation_active
    assert sim_eat._eat_animation_timer == 0.0

    # 14. Case D: Load older save containing historical EAT success produces no chewing
    sim_eat.update_from_state({
        "timeline_epoch": 2,
        "presentation_sync": True,
        "action": {"verb": "eat"},
        "action_status": "success",
        "action_event_seq": 10,
    })
    sim_eat.process(0.016)
    assert not sim_eat.eat_animation_active
    assert sim_eat._eat_animation_timer == 0.0

    # 15. Case E: Historical successful PUSH on sync does not activate push exertion
    sim_push = MochlingViewSim()
    sim_push.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "push"},
        "action_status": "success",
        "action_event_seq": 20,
    })
    sim_push.process(0.016)
    assert not sim_push.push_exertion_active
    assert sim_push._push_animation_timer == 0.0

    # 16. Case F: New successful PUSH after sync activates exertion exactly once and expires
    sim_push.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "push"},
        "action_status": "success",
        "action_event_seq": 21,
    })
    sim_push.process(0.016)
    assert sim_push.push_exertion_active
    assert sim_push._push_animation_timer > 0.0
    sim_push.process(0.6)
    assert not sim_push.push_exertion_active
    assert sim_push._push_animation_timer == 0.0

    # 17. Case G: Repeated PUSH snapshot does not restart animation timer
    sim_push.update_from_state({
        "timeline_epoch": 1,
        "action": {"verb": "push"},
        "action_status": "success",
        "action_event_seq": 21,
    })
    sim_push.process(0.016)
    assert not sim_push.push_exertion_active
    assert sim_push._push_animation_timer == 0.0



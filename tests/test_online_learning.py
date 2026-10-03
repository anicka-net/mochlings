"""Tests for online learning from experience and canonical demonstration."""

from __future__ import annotations

from mochi.experiments.online_learning import (
    CanonicalOnlineLearningExperiment,
    format_human_readable_trace,
)


def test_canonical_online_learning_from_experience():
    """Verify that an organism starting with zero memories learns to avoid obstacles and seek food."""
    exp = CanonicalOnlineLearningExperiment(seed=42)
    res = exp.run_cold_start_experiment()

    events = res["events"]
    assert len(events) == 13

    # Check that in Phase 1, yellow square was sampled, rejected, and formed eng_00000000
    e3 = events[2]
    assert e3["proposed_action"]["verb"] == "eat"
    assert e3["status"] == "rejected_not_edible"
    assert e3["memory_written"] == "eng_00000000"

    # Check that in Tick 4, yellow square was bypassed and red berry was targeted
    e4 = events[3]
    assert "eng_00000000" in e4["memories_retrieved"]
    assert e4["proposed_action"]["target_id"] == "red_circle_berry"

    # Check that in Tick 6, red berry was inspected at contact
    e6 = events[5]
    assert e6["proposed_action"]["verb"] == "look"
    assert e6["proposed_action"]["target_id"] == "red_circle_berry"

    # Check that in Tick 7, red berry was sampled and formed eng_00000001 with massive hunger reduction
    e7 = events[6]
    assert e7["proposed_action"]["verb"] == "eat"
    assert e7["status"] == "success"
    assert e7["memory_written"] == "eng_00000001"
    assert e7["hunger_after"] < 0.10

    # Check Phase 2: with memories present, creature immediately seeks and eats red berry
    e9 = events[8]
    assert e9["proposed_action"]["verb"] == "approach"
    assert e9["proposed_action"]["target_id"] == "red_circle_berry_2"

    e10 = events[9]
    assert e10["proposed_action"]["verb"] == "eat"
    assert e10["status"] == "success"
    assert e10["hunger_after"] < 0.10

    # Ensure trace rendering works cleanly
    trace_text = format_human_readable_trace(events)
    assert "Canonical Telemetry Trace" in trace_text
    assert "🧠 Engram Formed" in trace_text

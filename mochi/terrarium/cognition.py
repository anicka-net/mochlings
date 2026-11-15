"""Per-creature cognitive state for the terrarium.

A `CognitionState` owns exactly one creature's cognitive runtime: its brain
controller (with the attached memory bank), phenotype appearance, cognitive
cadence, dialogue/utterance state, action-event sequencing and the
presentation-only learning-plane buffers (decision history, engram-write view,
consolidation events). The brain instance itself keeps owning its rolling
interaction context and action-selector RNG; this container stores that exact
instance and never replaces or duplicates it.

This is the cognition half of the ownership seam for the October 28
two-creature demo. It deliberately holds no world state: shared entities,
topology, the day clock, replenishment ecology and caretaker coordinates stay
world-level in `TerrariumHabitat`, while session-level runtime control (pause,
speed, simulation time, command acknowledgements, timeline epoch) stays in
`TerrariumSession`. There is exactly one primary cognition owner per session;
no global "current actor" swap exists or may be added here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from mochi.brain.causal import MochiCausalBrain
from mochi.memory.bank import EngramMemoryBank
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.control_lab import default_control_lab_state

# ~2.5 Hz cognitive cadence (seconds between cognitive decisions).
DEFAULT_COGNITION_INTERVAL = 0.4


@dataclass
class CognitionState:
    """Mutable cognitive state of a single creature (one actor's controller state).

    The brain, memory bank and appearance instances are constructed once by
    the session and stored here; every reset reuses the exact same objects
    (the brain re-seeds its selector RNG and clears its context in place, the
    memory bank clears its engrams in place). All fields are per-creature.
    """

    brain: MochiCausalBrain
    memory_bank: EngramMemoryBank
    appearance: MochlingAppearance
    cognition_interval: float = DEFAULT_COGNITION_INTERVAL

    # Cognition timer (per-creature; wall/simulation clock stays session-level)
    time_since_last_cognition: float = 0.0

    # Dialogue / utterance state for this creature
    last_caretaker_utterance: Optional[str] = None
    last_mochi_utterance: Optional[str] = None
    last_mochi_utterance_seq: int = 0
    last_paired_prob_deltas: Optional[Dict[str, float]] = None

    # Action event sequencing for this creature
    action_event_seq: int = 0

    # Memory-write / consolidation bookkeeping
    latest_written_engram_id: Optional[str] = None
    sleep_consolidation_count: int = 0
    last_sleep_consolidation_audit: Optional[Dict[str, Any]] = None

    # MVP-0.14 learning plane buffers: presentation-only views of real
    # telemetry. They are never fed back into cognition, physiology, or RNG.
    decision_history: List[Dict[str, Any]] = field(default_factory=list)
    last_engram_write: Optional[Dict[str, Any]] = None
    consolidation_events: List[Dict[str, Any]] = field(default_factory=list)

    # L1a pinned explanation event (living-lab-explain/1.1): the one event
    # assembled on this creature's latest NOTABLE cognitive tick, or a care
    # hand-feed receipt. Presentation-only like the buffers above; None on
    # quiet ticks. Assembled read-side from captured telemetry, never an
    # input to cognition, physiology or reward.
    last_explanation: Optional[Dict[str, Any]] = None

    # Per-creature decision telemetry
    last_decision_latency_ms: float = 0.0

    # Playable Control Lab state for this actor: validated steering selection,
    # physiology experiment overrides (with auto-captured baseline), the last
    # non-mutating counterfactual preview and the last pre/post-decision
    # execution diff. Presentation/audit state only; never a neural input.
    control_lab: Dict[str, Any] = field(default_factory=default_control_lab_state)

    def reset(self, seed: int) -> None:
        """Reset this creature's cognition deterministically, in place.

        Retains the exact brain and memory-bank instances: the bank drops all
        engrams, the brain re-seeds its selector RNG and clears its rolling
        context. Utterance state, timers, sequencing and learning-plane
        buffers return to their fresh values; the configured cadence is retained. Appearance intentionally
        survives the reset (phenotype is stable across world resets).
        """
        self.memory_bank.clear()
        # Brain reset also seeds global Torch state. Preserve that ambient
        # stream when resetting just one actor; legacy reset_world explicitly
        # seeds it afterwards, retaining the original session behavior.
        with torch.random.fork_rng(devices=[]):
            self.brain.reset(seed=seed)
        # A reset timeline starts at baseline: no leftover steering config.
        if hasattr(self.brain, "clear_steering"):
            self.brain.clear_steering()
        self.control_lab = default_control_lab_state()
        self.time_since_last_cognition = 0.0
        self.latest_written_engram_id = None
        self.last_decision_latency_ms = 0.0
        self.last_caretaker_utterance = None
        self.last_mochi_utterance = None
        self.last_mochi_utterance_seq = 0
        self.last_paired_prob_deltas = None
        self.action_event_seq = 0
        self.sleep_consolidation_count = 0
        self.last_sleep_consolidation_audit = None
        self.decision_history = []
        self.last_engram_write = None
        self.consolidation_events = []
        self.last_explanation = None

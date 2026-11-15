"""Playable Control Lab backend: validated steering directions, non-mutating
counterfactual previews, physiology experiment overrides and view snapshots.

Safety invariants enforced here:

- Steering directions resolve ONLY from the frozen `CONTROL_LAB_DIRECTIONS`
  catalog below; IPC commands can name a ``direction_id`` but never a
  filesystem path. Artifacts load on CPU with SHA-256 verification and are
  cached only after the digest matches the catalog.
- `compute_counterfactual_preview` never mutates the brain: every touched
  attribute (steering config, telemetry slots, selector RNG, pending forward
  trace) is saved and restored in a ``finally`` block, and memory
  reconsolidation is forced off for the duration so `memory_bank.retrieve`
  can never refresh engram keys during a preview.
- Body overrides are physiology EXPERIMENT interventions: they replace the
  `BodyState` snapshot and reconcile the honest body-gate flags, but they
  NEVER write an engram into `memory_bank` (no fake episodic memory for an
  artificial override).
- Nothing here fabricates `happiness` or any affect state; the view reports
  `affect_status.supported == False`.

Everything is CPU-only and deterministic under the existing seeds.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch

from mochi.brain.steering import (
    MAX_ABS_ALPHA,
    SteeringConfig,
    SteeringVector,
    load_steering_artifact,
)
from mochi.core.physiology import BodyState
from mochi.terrarium.day_cycle import (
    EXHAUSTION_ENTER_ENERGY,
    EXHAUSTION_EXIT_ENERGY,
    REST_ENTER_FATIGUE,
    REST_EXIT_FATIGUE,
    profile_has_energy_exhaustion,
    profile_has_fatigue_rest,
)

#: Frozen, validated catalog of Control Lab steering directions. IPC commands
#: may reference a `direction_id` from this catalog only; the artifact path is
#: resolved relative to the repo root and is never taken from a command.
CONTROL_LAB_DIRECTIONS: Dict[str, Dict[str, Any]] = {
    "satiety_action_query": {
        "direction_id": "satiety_action_query",
        # Honest label: this is the empirical satiated-minus-hungry residual
        # direction, NOT a happiness or general-exploration direction.
        "label": "Satiety-related neural direction (experimental)",
        "artifact_relpath": "experiments/steering_exp1/artifacts/d_explore.pt",
        "expected_sha256": "899915fec7722ef2330e1f855529a0427caecc17eb9d540fc6686b98171596d0",
        "locus": "action_query_final",
        "max_abs_alpha": MAX_ABS_ALPHA,
        "expected_effects": (
            "Steers the [ACTION_QUERY] residual along the empirical "
            "satiated-minus-hungry direction. Positive alpha shifts weight away "
            "from EAT toward WAIT/PUSH/LOOK; negative alpha shifts opposite. "
            "Experimental only; does not encode happiness."
        ),
    }
}

DEFAULT_DIRECTION_ID = "satiety_action_query"

#: Bounded per-actor intervention history.
CONTROL_LAB_HISTORY_LIMIT = 32

#: Affect honesty: no validated happiness/valence mechanism exists in the
#: current organism runtime.
AFFECT_STATUS: Dict[str, Any] = {
    "supported": False,
    "label": "Functional affect (research paused)",
    "note": (
        "No validated happiness/valence mechanism exists in the current "
        "organism runtime; exploratory PR #52 showed baseline degradation and "
        "stays separate."
    ),
}

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Verified steering vectors, cached per direction_id. A vector enters the
#: cache only after the artifact digest matches the catalog expectation.
_STEERING_VECTOR_CACHE: Dict[str, SteeringVector] = {}


def default_control_lab_state() -> Dict[str, Any]:
    """Fresh per-actor Control Lab state (see `CognitionState.control_lab`)."""
    return {
        "steering_direction_id": DEFAULT_DIRECTION_ID,
        "steering_mode": "continuous",
        "steering_enabled": False,
        "steering_alpha": 0.0,
        "one_shot_armed": False,
        "one_shot_consumed_tick": None,
        "body_baseline": None,
        "last_body_intervention": None,
        "last_preview": None,
        "last_execution_diff": None,
        "history": [],
    }


def _artifact_path(artifact_relpath: str) -> Path:
    """Resolve a catalog artifact path against the repo root (never from IPC)."""
    path = (_REPO_ROOT / artifact_relpath).resolve()
    if _REPO_ROOT not in path.parents and path != _REPO_ROOT:
        raise ValueError(f"Steering artifact escapes the repo root: {artifact_relpath!r}")
    return path


def resolve_steering_vector(direction_id: str) -> SteeringVector:
    """Load and verify a catalog steering vector (CPU-only, SHA-256 checked).

    Raises ValueError for any direction_id outside the frozen catalog or any
    artifact that fails schema/SHA-256 verification. Verified vectors are
    cached safely.
    """
    spec = CONTROL_LAB_DIRECTIONS.get(direction_id)
    if spec is None:
        raise ValueError(
            f"Unknown Control Lab direction_id {direction_id!r}; "
            f"validated directions: {sorted(CONTROL_LAB_DIRECTIONS)}"
        )
    cached = _STEERING_VECTOR_CACHE.get(direction_id)
    if cached is not None:
        return cached
    path = _artifact_path(spec["artifact_relpath"])
    if not path.is_file():
        raise ValueError(f"Steering artifact missing: {spec['artifact_relpath']}")
    sv = load_steering_artifact(path, verify_sha256=True)
    if sv.sha256 != spec["expected_sha256"]:
        raise ValueError(
            f"Steering artifact SHA-256 mismatch for {direction_id!r}: expected "
            f"{spec['expected_sha256']}, got {sv.sha256}"
        )
    if sv.locus != spec["locus"]:
        raise ValueError(
            f"Steering artifact locus mismatch for {direction_id!r}: expected "
            f"{spec['locus']!r}, got {sv.locus!r}"
        )
    _STEERING_VECTOR_CACHE[direction_id] = sv
    return sv


def describe_steering_availability(brain: Any, direction_id: str = DEFAULT_DIRECTION_ID) -> Dict[str, Any]:
    """Report whether a catalog direction is usable with ``brain``.

    Never crashes on a missing artifact or provenance mismatch: returns
    ``{available: False, reason: str, ...}`` instead.
    """
    spec = CONTROL_LAB_DIRECTIONS.get(direction_id)
    if spec is None:
        raise ValueError(
            f"Unknown Control Lab direction_id {direction_id!r}; "
            f"validated directions: {sorted(CONTROL_LAB_DIRECTIONS)}"
        )
    base = {
        "direction_id": spec["direction_id"],
        "label": spec["label"],
        "locus": spec["locus"],
        "max_abs_alpha": spec["max_abs_alpha"],
        "expected_effects": spec["expected_effects"],
        "expected_sha256": spec["expected_sha256"],
    }
    path = _artifact_path(spec["artifact_relpath"])
    if not path.is_file():
        return {**base, "available": False,
                "reason": f"steering artifact missing: {spec['artifact_relpath']}"}
    try:
        sv = resolve_steering_vector(direction_id)
    except ValueError as exc:
        return {**base, "available": False, "reason": str(exc)}
    try:
        SteeringConfig(steering_vector=sv, alpha=0.0, enabled=False).validate_for_brain(brain)
    except ValueError as exc:
        return {**base, "available": False, "sha256": sv.sha256,
                "reason": f"provenance mismatch: {exc}"}
    return {**base, "available": True, "sha256": sv.sha256, "reason": "ok"}


def _extract_pass(telemetry: Optional[Dict[str, Any]], action: Any) -> Dict[str, Any]:
    tel = telemetry or {}
    return {
        "raw_verb_probs": {k: float(v) for k, v in tel.get("raw_verb_probs", {}).items()},
        "post_mask_verb_probs": {k: float(v) for k, v in tel.get("post_mask_verb_probs", {}).items()},
        "target_probabilities": [float(p) for p in tel.get("target_probabilities", [])],
        "exploration_fired": bool(tel.get("exploration_fired", False)),
        "proposed_action": {"verb": action.verb.value, "target_id": action.target_id},
    }


def compute_counterfactual_preview(
    brain: Any,
    observation: Any,
    steering_config: Optional[SteeringConfig] = None,
    direction_id: str = DEFAULT_DIRECTION_ID,
) -> Dict[str, Any]:
    """Strictly non-mutating baseline-vs-steered counterfactual preview.

    Runs two `brain.decide` passes over the SAME pre-decision observation with
    the selector RNG reset to its exact pre-pass state before the steered
    pass, so both passes face identical RNG and context. Every brain attribute
    the passes touch is restored in a ``finally`` block; memory
    reconsolidation is forced off so retrieval can never mutate the bank.
    """
    spec = CONTROL_LAB_DIRECTIONS.get(direction_id)
    if spec is None:
        raise ValueError(
            f"Unknown Control Lab direction_id {direction_id!r}; "
            f"validated directions: {sorted(CONTROL_LAB_DIRECTIONS)}"
        )
    selector = brain.action_selector
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        saved_steering = brain.steering_config
        saved_record = brain.record_pipeline_telemetry
        saved_reconsolidation = brain.memory_reconsolidation_enabled
        saved_sel_tel = brain.last_selection_telemetry
        saved_mem_state = brain.last_memory_state
        saved_pipe_tel = brain.last_pipeline_telemetry
        saved_pending = brain._pending_forward_trace
        selector_rng_state = selector.rng.getstate()
        try:
            brain.steering_config = None
            brain.record_pipeline_telemetry = False
            # Never let a preview refresh engram retrieval keys.
            brain.memory_reconsolidation_enabled = False

            base_action = brain.decide(observation)
            baseline = _extract_pass(brain.get_last_selection_telemetry(), base_action)

            is_sham = steering_config is None or steering_config.is_sham
            is_active = bool(steering_config is not None and steering_config.is_active)
            if is_sham:
                steered = copy.deepcopy(baseline)
            else:
                # Identical RNG + state for the steered pass.
                selector.rng.setstate(selector_rng_state)
                brain.steering_config = steering_config
                steered_action = brain.decide(observation)
                steered = _extract_pass(brain.get_last_selection_telemetry(), steered_action)
        finally:
            brain.steering_config = saved_steering
            brain.record_pipeline_telemetry = saved_record
            brain.memory_reconsolidation_enabled = saved_reconsolidation
            brain.last_selection_telemetry = saved_sel_tel
            brain.last_memory_state = saved_mem_state
            brain.last_pipeline_telemetry = saved_pipe_tel
            brain._pending_forward_trace = saved_pending
            selector.rng.setstate(selector_rng_state)

    base_probs = baseline["post_mask_verb_probs"]
    steered_probs = steered["post_mask_verb_probs"]
    prob_deltas = {
        verb: round(steered_probs.get(verb, 0.0) - base_probs.get(verb, 0.0), 4)
        for verb in sorted(set(base_probs) | set(steered_probs))
    }
    base_raw = baseline["raw_verb_probs"]
    steered_raw = steered["raw_verb_probs"]
    raw_prob_deltas = {
        verb: round(steered_raw.get(verb, 0.0) - base_raw.get(verb, 0.0), 4)
        for verb in sorted(set(base_raw) | set(steered_raw))
    }
    base_action = baseline["proposed_action"]
    steered_action = steered["proposed_action"]
    action_changed = bool(
        steered_action["verb"] != base_action["verb"]
        or steered_action["target_id"] != base_action["target_id"]
    )
    if is_sham:
        prob_deltas = {verb: 0.0 for verb in prob_deltas}
        raw_prob_deltas = {verb: 0.0 for verb in raw_prob_deltas}
        action_changed = False
    return {
        "tick": int(getattr(observation, "tick", 0)),
        "direction_id": spec["direction_id"],
        "label": spec["label"],
        "locus": spec["locus"],
        "enabled": bool(steering_config is not None and steering_config.enabled),
        "alpha": float(steering_config.alpha) if steering_config is not None else 0.0,
        "is_active": is_active,
        "is_sham": is_sham,
        "baseline": baseline,
        "steered": steered,
        "prob_deltas": prob_deltas,
        "raw_prob_deltas": raw_prob_deltas,
        "action_changed": action_changed,
    }


def _validate_drive_override(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number in [0.0, 1.0], got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return v


def reconcile_body_gate_flags(creature_state: Any, care_profile: str) -> None:
    """Reconcile `is_exhausted` / `is_resting` honestly after a body edit.

    Uses the authored constants of `mochi.terrarium.day_cycle` and the care
    profile's feature switches; never invents new state.
    """
    body = creature_state.body_state
    if profile_has_energy_exhaustion(care_profile):
        if body.energy <= EXHAUSTION_ENTER_ENERGY:
            creature_state.is_exhausted = True
            creature_state.exhausted_ticks = 0
            # Exhaustion supersedes an in-progress fatigue-rest episode.
            creature_state.is_resting = False
            creature_state.rest_ticks = 0
        elif creature_state.is_exhausted and body.energy >= EXHAUSTION_EXIT_ENERGY:
            creature_state.is_exhausted = False
            creature_state.exhausted_ticks = 0
    else:
        creature_state.is_exhausted = False
        creature_state.exhausted_ticks = 0
    if profile_has_fatigue_rest(care_profile) and not creature_state.is_exhausted:
        if creature_state.is_resting and body.fatigue <= REST_EXIT_FATIGUE:
            creature_state.is_resting = False
            creature_state.rest_ticks = 0
        elif not creature_state.is_resting and body.fatigue >= REST_ENTER_FATIGUE:
            creature_state.is_resting = True
            creature_state.rest_ticks = 0
    else:
        creature_state.is_resting = False
        creature_state.rest_ticks = 0


def _record_body_intervention(
    cognition: Any,
    *,
    habitat_tick: int,
    source: str,
    before: Dict[str, float],
    after: Dict[str, float],
) -> Dict[str, Any]:
    deltas = {
        f"delta_{key}": round(float(after.get(key, 0.0)) - float(before.get(key, 0.0)), 6)
        for key in ("energy", "hunger", "fatigue", "curiosity")
    }
    intervention = {
        "tick": int(habitat_tick),
        "source": source,
        "before": copy.deepcopy(before),
        "after": copy.deepcopy(after),
        "deltas": deltas,
    }
    cognition.control_lab["last_body_intervention"] = intervention
    history = cognition.control_lab["history"]
    history.append(copy.deepcopy(intervention))
    del history[:-CONTROL_LAB_HISTORY_LIMIT]
    return intervention


def _refresh_last_preview(cognition: Any, brain: Any, make_observation: Optional[Callable[[], Any]]) -> None:
    """Refresh `last_preview` for the current body state, if a brain is available.

    Uses the actor's active steering config (or a pure baseline when none).
    """
    if brain is None or make_observation is None:
        return
    observation = make_observation()
    steering_config = getattr(brain, "steering_config", None)
    cognition.control_lab["last_preview"] = compute_counterfactual_preview(
        brain, observation, steering_config,
        direction_id=cognition.control_lab.get("steering_direction_id", DEFAULT_DIRECTION_ID),
    )


def apply_body_override(
    creature_state: Any,
    cognition: Any,
    *,
    habitat_tick: int,
    care_profile: str,
    brain: Any = None,
    make_observation: Optional[Callable[[], Any]] = None,
    hunger: Optional[float] = None,
    energy: Optional[float] = None,
    fatigue: Optional[float] = None,
    curiosity: Optional[float] = None,
) -> Dict[str, Any]:
    """Physiology experiment override: replace the BodyState snapshot honestly.

    Validates the provided drives (finite floats in [0, 1], not bools, at
    least one), auto-captures the pre-override baseline once, reconciles the
    exhaustion/rest flags under the care profile, records the intervention,
    and NEVER writes to `cognition.memory_bank`.
    """
    overrides = {
        name: value
        for name, value in (("hunger", hunger), ("energy", energy),
                            ("fatigue", fatigue), ("curiosity", curiosity))
        if value is not None
    }
    if not overrides:
        raise ValueError("set_body_state requires at least one of hunger/energy/fatigue/curiosity")
    normalized = {name: _validate_drive_override(name, value) for name, value in overrides.items()}

    before_dict = creature_state.body_state.to_dict()
    if cognition.control_lab.get("body_baseline") is None:
        cognition.control_lab["body_baseline"] = copy.deepcopy(before_dict)

    current = creature_state.body_state
    creature_state.body_state = BodyState(
        energy=normalized.get("energy", current.energy),
        hunger=normalized.get("hunger", current.hunger),
        fatigue=normalized.get("fatigue", current.fatigue),
        curiosity=normalized.get("curiosity", current.curiosity),
    )
    reconcile_body_gate_flags(creature_state, care_profile)
    after_dict = creature_state.body_state.to_dict()
    intervention = _record_body_intervention(
        cognition, habitat_tick=habitat_tick, source="experiment_body_override",
        before=before_dict, after=after_dict)
    _refresh_last_preview(cognition, brain, make_observation)
    return intervention


def restore_body_baseline_for_actor(
    creature_state: Any,
    cognition: Any,
    *,
    habitat_tick: int,
    care_profile: str,
    brain: Any = None,
    make_observation: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Restore the auto-captured body baseline recorded by the first override."""
    baseline = cognition.control_lab.get("body_baseline")
    if baseline is None:
        raise ValueError("no body baseline captured for this actor; nothing to restore")
    before_dict = creature_state.body_state.to_dict()
    creature_state.body_state = BodyState(
        energy=float(baseline.get("energy", 0.8)),
        hunger=float(baseline.get("hunger", 0.2)),
        fatigue=float(baseline.get("fatigue", 0.1)),
        curiosity=float(baseline.get("curiosity", 0.5)),
    )
    reconcile_body_gate_flags(creature_state, care_profile)
    after_dict = creature_state.body_state.to_dict()
    intervention = _record_body_intervention(
        cognition, habitat_tick=habitat_tick, source="restore_body_baseline",
        before=before_dict, after=after_dict)
    # The restored state IS the baseline now.
    cognition.control_lab["body_baseline"] = None
    _refresh_last_preview(cognition, brain, make_observation)
    return intervention


def apply_set_steering(
    brain: Any,
    cognition: Any,
    *,
    direction_id: str,
    enabled: bool,
    alpha: float,
    mode: str,
    preview: bool,
    make_observation: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Validate and apply a `set_steering` request; raises ValueError on rejection.

    Rejection leaves all state untouched: an active request against an
    unavailable direction (missing artifact or provenance mismatch) is
    refused before any mutation.
    """
    if mode not in ("continuous", "one_shot"):
        raise ValueError(f"steering mode must be 'continuous' or 'one_shot', got {mode!r}")
    if not isinstance(enabled, bool):
        raise ValueError("steering 'enabled' must be a boolean")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not math.isfinite(alpha) or abs(float(alpha)) > MAX_ABS_ALPHA:
        raise ValueError(f"steering alpha must be finite with |alpha| <= {MAX_ABS_ALPHA}, got {alpha!r}")
    alpha = float(alpha)
    availability = describe_steering_availability(brain, direction_id)
    wants_active = bool(enabled) and alpha != 0.0
    if wants_active and not availability["available"]:
        raise ValueError(
            f"steering direction {direction_id!r} is not available for this brain: "
            f"{availability['reason']}"
        )
    if wants_active:
        sv = resolve_steering_vector(direction_id)
        config = SteeringConfig(steering_vector=sv, alpha=alpha, enabled=True)
        brain.set_steering(config)  # validates provenance against the brain
    else:
        # Sham/disabled request: clear to the exact unmodified forward pass.
        if hasattr(brain, "clear_steering"):
            brain.clear_steering()
        else:
            brain.steering_config = None
    clab = cognition.control_lab
    clab["steering_direction_id"] = direction_id
    clab["steering_enabled"] = bool(enabled)
    clab["steering_alpha"] = alpha
    clab["steering_mode"] = mode
    clab["one_shot_armed"] = bool(wants_active and mode == "one_shot")
    result: Dict[str, Any] = {
        "direction_id": direction_id,
        "enabled": bool(enabled),
        "alpha": alpha,
        "mode": mode,
        "one_shot_armed": clab["one_shot_armed"],
        "available": availability["available"],
        "is_active": bool(wants_active),
        "is_sham": not wants_active,
    }
    if preview and make_observation is not None:
        observation = make_observation()
        clab["last_preview"] = compute_counterfactual_preview(
            brain, observation, getattr(brain, "steering_config", None), direction_id)
        result["preview"] = clab["last_preview"]
    return result


def apply_preview_command(
    brain: Any,
    cognition: Any,
    *,
    make_observation: Callable[[], Any],
    direction_id: Optional[str] = None,
    alpha: Optional[float] = None,
    enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute a counterfactual preview with optional field overrides.

    Unspecified fields fall back to the actor's current Control Lab state; the
    brain's live steering config is never mutated.
    """
    clab = cognition.control_lab
    direction_id = direction_id or clab.get("steering_direction_id", DEFAULT_DIRECTION_ID)
    if direction_id not in CONTROL_LAB_DIRECTIONS:
        raise ValueError(
            f"Unknown Control Lab direction_id {direction_id!r}; "
            f"validated directions: {sorted(CONTROL_LAB_DIRECTIONS)}"
        )
    effective_enabled = clab.get("steering_enabled", False) if enabled is None else bool(enabled)
    effective_alpha = clab.get("steering_alpha", 0.0) if alpha is None else float(alpha)
    if isinstance(effective_alpha, bool) or not math.isfinite(effective_alpha) \
            or abs(effective_alpha) > MAX_ABS_ALPHA:
        raise ValueError(f"preview alpha must be finite with |alpha| <= {MAX_ABS_ALPHA}")
    effective_config: Optional[SteeringConfig] = getattr(brain, "steering_config", None)
    if enabled is not None or alpha is not None:
        # Ad-hoc preview config: only active when explicitly requested against
        # an available direction; otherwise the pure baseline/sham path.
        if effective_enabled and effective_alpha != 0.0:
            availability = describe_steering_availability(brain, direction_id)
            if not availability["available"]:
                raise ValueError(
                    f"steering direction {direction_id!r} is not available for this brain: "
                    f"{availability['reason']}"
                )
            sv = resolve_steering_vector(direction_id)
            effective_config = SteeringConfig(steering_vector=sv, alpha=effective_alpha, enabled=True)
        else:
            effective_config = None
    observation = make_observation()
    preview = compute_counterfactual_preview(brain, observation, effective_config, direction_id)
    clab["last_preview"] = preview
    return preview


def build_execution_diff(
    *,
    decision_tick: int,
    direction_id: str,
    mode: str,
    steering_was_active: bool,
    steering_alpha: float,
    preview: Optional[Dict[str, Any]],
    telemetry: Optional[Dict[str, Any]],
    proposed_action: Any,
    executed_action: Any,
    action_status: str,
    execution_source: str,
    body_before: Dict[str, float],
    body_after: Dict[str, float],
) -> Dict[str, Any]:
    """Assemble the per-decision Control Lab execution diff.

    When steering was off, no extra forward pass happened: baseline and
    steered probabilities both read the recorded post-mask telemetry and the
    deltas are empty.
    """
    tel = telemetry or {}
    post_probs = {k: float(v) for k, v in tel.get("post_mask_verb_probs", {}).items()}
    if steering_was_active and preview is not None:
        baseline_probs = preview["baseline"]["post_mask_verb_probs"]
        steered_probs = preview["steered"]["post_mask_verb_probs"]
        prob_deltas = preview["prob_deltas"]
        baseline_action = preview["baseline"]["proposed_action"]
        action_changed = bool(preview["action_changed"])
    else:
        baseline_probs = post_probs
        steered_probs = post_probs
        prob_deltas = {}
        baseline_action = {"verb": proposed_action.verb.value, "target_id": proposed_action.target_id}
        action_changed = False
    body_deltas = {
        f"delta_{key}": round(float(body_after.get(key, 0.0)) - float(body_before.get(key, 0.0)), 6)
        for key in ("energy", "hunger", "fatigue", "curiosity")
    }
    return {
        "decision_tick": int(decision_tick),
        "steering_was_active": bool(steering_was_active),
        "steering_alpha": float(steering_alpha),
        "direction_id": direction_id,
        "mode": mode,
        "baseline_probs": baseline_probs,
        "steered_probs": steered_probs,
        "prob_deltas": prob_deltas,
        "baseline_proposed_action": baseline_action,
        "proposed_action": {"verb": proposed_action.verb.value, "target_id": proposed_action.target_id},
        "executed_action": {
            "verb": executed_action.verb.value,
            "target_id": executed_action.target_id,
        },
        "action_status": action_status,
        "execution_source": execution_source,
        "action_changed_vs_baseline": action_changed,
        "body_before": copy.deepcopy(body_before),
        "body_after": copy.deepcopy(body_after),
        "body_deltas": body_deltas,
    }


def maybe_consume_one_shot(cognition: Any, tick: int, *, steering_was_active: bool) -> bool:
    """Auto-clear a one-shot steering intervention after its single decision.

    Returns True when the one-shot was consumed (steering cleared, flags
    reset, consumption tick recorded), so the next tick is strictly baseline.
    """
    clab = cognition.control_lab
    if steering_was_active and clab.get("steering_mode") == "one_shot":
        brain = cognition.brain
        if hasattr(brain, "clear_steering"):
            brain.clear_steering()
        else:
            brain.steering_config = None
        clab["steering_enabled"] = False
        clab["one_shot_armed"] = False
        clab["one_shot_consumed_tick"] = int(tick)
        return True
    return False


def clear_actor_steering(cognition: Any) -> None:
    """Clear any active steering on one actor (restored timelines start clean)."""
    brain = cognition.brain
    if hasattr(brain, "clear_steering"):
        brain.clear_steering()
    else:
        brain.steering_config = None
    cognition.control_lab = default_control_lab_state()


def build_control_lab_view(
    creature_state: Any,
    cognition: Any,
    brain: Any = None,
    direction_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Deep-copied, JSON-safe Control Lab view for envelope/world serialization."""
    clab = cognition.control_lab
    direction_id = direction_id or clab.get("steering_direction_id", DEFAULT_DIRECTION_ID)
    spec = CONTROL_LAB_DIRECTIONS.get(direction_id)
    if spec is None:
        spec = CONTROL_LAB_DIRECTIONS[DEFAULT_DIRECTION_ID]
        direction_id = DEFAULT_DIRECTION_ID
    if brain is not None:
        availability = describe_steering_availability(brain, direction_id)
    else:
        availability = {"available": False, "reason": "no brain attached"}
    steering_config = getattr(brain, "steering_config", None) if brain is not None else None
    body_baseline = clab.get("body_baseline")
    return {
        "steering": {
            "available": bool(availability.get("available", False)),
            "reason": availability.get("reason", ""),
            "direction_id": direction_id,
            "label": spec["label"],
            "locus": spec["locus"],
            "max_abs_alpha": spec["max_abs_alpha"],
            "expected_effects": spec["expected_effects"],
            "sha256": availability.get("sha256", spec["expected_sha256"]),
            "enabled": bool(clab.get("steering_enabled", False)),
            "alpha": float(clab.get("steering_alpha", 0.0)),
            "is_active": bool(steering_config is not None and steering_config.is_active),
            "is_sham": bool(steering_config is None or steering_config.is_sham),
            "mode": clab.get("steering_mode", "continuous"),
            "one_shot_armed": bool(clab.get("one_shot_armed", False)),
            "one_shot_consumed_tick": clab.get("one_shot_consumed_tick"),
        },
        "body": creature_state.body_state.to_dict(),
        "body_baseline": copy.deepcopy(body_baseline),
        "has_body_baseline": body_baseline is not None,
        "last_body_intervention": copy.deepcopy(clab.get("last_body_intervention")),
        "last_preview": copy.deepcopy(clab.get("last_preview")),
        "last_execution_diff": copy.deepcopy(clab.get("last_execution_diff")),
        "affect_status": copy.deepcopy(AFFECT_STATUS),
    }


def log_control_lab_event(log_file: Optional[Path], event: Dict[str, Any]) -> None:
    """Append one JSONL `control_lab_intervention` audit line when logging."""
    if log_file is None:
        return
    entry = {"event_type": "control_lab_intervention", **event}
    with open(log_file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")

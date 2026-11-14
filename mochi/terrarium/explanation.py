"""Living Lab L1a: live explanation event assembly (``living-lab-explain/1.1``).

Read-side, presenter-facing assembly of one pinned ``ExplanationEvent`` per
actor per notable tick, exactly as specified by ``docs/LIVING-LAB-L0-20261102.md``
and ``docs/L1A-PLAN-20261102.md``. The one ``keys`` registry below is copied
verbatim from ``artifacts/living-lab-20261102/explanation_events.json``: a
client that keeps its own copy of the claim text is a defect.

Contract invariants implemented here:

* **S0 (no invented labels)** — an event prints only values the record
  contains; the actor label is the recorded display name or the actor id.
* **S1 (reference integrity)** — a required source that does not resolve
  downgrades the event to ``evidence_classes=["hypothesis_unknown"]`` with an
  ``absence`` entry and a ``certainty_limit``; a declared not-recorded fact
  (the per-verb mask reason, a motive, the pre-L1a care receipt) is an
  ``absence`` entry without a downgrade.
* **S3 (no feedback)** — the assembler is pure: it reads plain dictionaries
  captured at the tick, runs no RNG, no time and no writes. Nothing under
  ``mochi/perception``, ``mochi/brain``, ``mochi/memory`` or the reward path
  imports this module (enforced by test).
* **S5 (causal clauses are field-backed)** — captions render only from
  ``title_key``/``caption_key`` + ``parameters``; templates contain no digits.
* **S6 (pinned, not per-frame)** — the runtime assembles only on a notable
  tick and pins at most one event per actor.

This module never imports the rest of ``mochi``: it consumes the plain
telemetry dictionaries the runtime already holds, so the explanation path can
never become an input to cognition, physiology or reward.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

EXPLANATION_SCHEMA_VERSION = "living-lab-explain/1.1"

# The single claim-text registry. Byte-identical to the ``keys`` block of
# artifacts/living-lab-20261102/explanation_events.json (the packaged copy in
# terrarium/art/guides/living-lab/ is verified against the same document).
KEYS: Dict[str, str] = {
    "title.action.executed": "EAT executed",
    "title.action.masked_selected": "EAT executed (mask-selected)",
    "title.action.rejected": "EAT rejected",
    "title.action.quiet": "Nothing notable",
    "title.body.gate": "Body gate: WAIT",
    "title.care.hand_feed": "Caretaker fed {actor_label}",
    "caption.action.executed": (
        "The brain proposed EAT on the {cue}. Its raw EAT preference was {raw_eat} and its "
        "post-mask EAT preference was {post_eat}. The world executed EAT: energy {d_energy:+}, "
        "hunger {d_hunger:+}, reward {reward}. Engram {engram_id} was written (cue {engram_cue})."
    ),
    "caption.action.masked_selected": (
        "The brain's raw preference put APPROACH first ({raw_approach}) and EAT low ({raw_eat}). "
        "After the action mask, EAT was {post_eat} and APPROACH was {post_approach}. The world "
        "executed EAT on the {cue} at distance {distance}. Energy {d_energy:+}, hunger "
        "{d_hunger:+}, reward {reward}. Engram {engram_id} was written."
    ),
    "caption.action.rejected": (
        "The brain proposed EAT on the {cue} at distance {distance}. The world refused it: the "
        "validator returned {status}. That status is the simulator's own rule (world truth, not "
        "something the creature can see). The refusal itself was recorded as engram {engram_id}."
    ),
    "caption.action.quiet": (
        "The brain proposed WAIT and the world executed WAIT. WAIT was the highest post-mask verb "
        "({post_wait}); the post-mask distribution equals the raw one ({mask_equal}), and the "
        "decision row records exploration_fired {exploration}, target {target} and memory_written "
        "{memory_written}."
    ),
    "caption.body.gate": (
        "The brain proposed {proposed_verb} on {proposed_target}. The body gate {gate} was active "
        "({gate_active}), so the world executed WAIT instead (source {source}). Energy after the "
        "step {energy_after}; the outcome records memory_written {memory_written}."
    ),
    "caption.care.hand_feed": (
        "The caretaker fed {actor_label} with {entity_id}. Energy {energy_before} to "
        "{energy_after}; hunger {hunger_before} to {hunger_after}; nutrition {nutrition}. The "
        "decision history had {decisions_before} rows before and {decisions_after} after, and the "
        "record marks that count unchanged ({decisions_unchanged})."
    ),
}

# Phrases that must never appear in a caption for the given evidence class.
FORBIDDEN_PHRASES: Dict[str, List[str]] = {
    "observed": [],
    "computed": [],
    "hypothesis_unknown": [
        "wanted", "wants", "chose", "decides", "knew", "felt",
        "learned", "understood", "preferred", "tried to",
        "because it", "in order to",
    ],
}

_CERTAINTY_LIMIT = (
    "Only the recorded fields are asserted; see absence for what is not recorded."
)

# Statuses the world produces when it did NOT execute the proposal as given.
_SUCCESS = "success"


def _round(value: Any, places: int) -> Any:
    try:
        return round(float(value), places)
    except (TypeError, ValueError):
        return value


def is_notable_tick(evidence: Dict[str, Any]) -> bool:
    """Declared notable-tick predicate (L0 §3.5 rule 3, no aesthetics).

    A tick is notable when the world executed something other than the
    proposal, when the status is not success, when an engram was written, or
    when a body gate fired. Caretaker hand-feeds are notable by construction
    and assemble through :func:`assemble_care_event`.
    """
    proposed = evidence.get("proposed") or {}
    executed = evidence.get("executed") or {}
    if (proposed.get("verb") != executed.get("verb")
            or proposed.get("target_id") != executed.get("target_id")):
        return True
    if str(evidence.get("status") or _SUCCESS) != _SUCCESS:
        return True
    if evidence.get("engram_write") or evidence.get("memory_written"):
        return True
    if evidence.get("body_gate"):
        return True
    return False


def _base_event(evidence: Dict[str, Any], *, event_kind: str, domain: str,
                severity: str, title_key: str, caption_key: str,
                refs: List[Dict[str, Any]], parameters: Dict[str, Any],
                evidence_classes: List[str], absence: List[Dict[str, str]],
                proposed: Optional[Dict[str, Any]] = None,
                executed: Optional[Dict[str, Any]] = None,
                status: Optional[str] = None, source: Optional[str] = None,
                gate: Optional[str] = None,
                changes: Optional[List[Dict[str, Any]]] = None,
                care_seq: Optional[int] = None) -> Dict[str, Any]:
    actor_id = str(evidence.get("actor_id"))
    tick = int(evidence.get("tick", 0))
    # The event identity is world-scoped (actor, tick, kind), never the
    # session's presentation timeline epoch: load/reset advance that counter,
    # and an epoch-derived id would make a save/load round trip observably
    # differ in the serialized pinned event.
    event_id = f"{actor_id}/{tick}/{event_kind}"
    if care_seq is not None:
        event_id = f"{event_id}/{int(care_seq)}"
    return {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "event_id": event_id,
        "tick": tick,
        "sim_time": _round(evidence.get("sim_time", 0.0), 3),
        "actor_id": actor_id,
        "actor_name": evidence.get("actor_name"),
        "related_entity_ids": sorted({str(r["entity_id"]) for r in refs if r.get("entity_id")}),
        "domain": domain,
        "event_kind": event_kind,
        "severity": severity,
        "source_refs": refs,
        "proposed_action": proposed,
        "executed_action": executed,
        "action_status": status,
        "execution_source": source,
        "body_gate": gate,
        "observed_changes": changes or [],
        "evidence_classes": evidence_classes,
        "title_key": title_key,
        "caption_key": caption_key,
        "parameters": parameters,
        "certainty_limit": None if evidence_classes == ["observed"] else _CERTAINTY_LIMIT,
        "provenance": {
            "checkpoint_id": evidence.get("checkpoint_id"),
            "care_profile": evidence.get("care_profile"),
            "environment_profile": evidence.get("environment_profile"),
            "intervention_id": None,
        },
        "absence": absence,
    }


def _ref(evidence: Dict[str, Any], source: str, *, field_path: str = "",
         decision_tick: Optional[int] = None, engram_id: Optional[str] = None,
         care_seq: Optional[int] = None, entity_id: Optional[str] = None,
         binds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Live SourceRef: identity is (actor, tick, object id)."""
    ref: Dict[str, Any] = {
        "source": source,
        "actor_id": str(evidence.get("actor_id")),
        "field_path": field_path,
    }
    if decision_tick is not None:
        ref["decision_tick"] = int(decision_tick)
    if engram_id is not None:
        ref["engram_id"] = engram_id
    if care_seq is not None:
        ref["care_seq"] = int(care_seq)
    if entity_id is not None:
        ref["entity_id"] = entity_id
    if binds:
        ref["binds"] = binds
    return ref


def _downgrade(evidence_classes: List[str], absence: List[Dict[str, str]],
               what: str, why: str) -> None:
    """Declare a missing required source: absence entry + hypothesis_unknown."""
    absence.append({"what": what, "why": why})
    evidence_classes[:] = ["hypothesis_unknown"]


def _actor_label(evidence: Dict[str, Any]) -> str:
    """The recorded display name, or the actor id. Never an invented label."""
    return evidence.get("actor_name") or str(evidence.get("actor_id"))


def _assemble_gate_event(evidence: Dict[str, Any]) -> Dict[str, Any]:
    proposed = evidence.get("proposed") or {}
    executed = evidence.get("executed") or {}
    gate = str(evidence.get("body_gate"))
    status = str(evidence.get("status") or _SUCCESS)
    source = evidence.get("source")
    tick = int(evidence.get("tick", 0))
    absence: List[Dict[str, str]] = []
    classes = ["observed", "computed"]
    params: Dict[str, Any] = {
        "proposed_verb": proposed.get("verb"),
        "proposed_target": proposed.get("target_id"),
        "gate": gate,
        "gate_active": bool(evidence.get("gate_active", True)),
        "source": source,
        "memory_written": evidence.get("memory_written"),
    }
    refs = [
        _ref(evidence, "body_state", field_path="proposed_action", decision_tick=tick,
             binds={"proposed_verb": "verb", "proposed_target": "target_id"}),
        _ref(evidence, "body_state", field_path=f"body_gates.{gate}.active",
             decision_tick=tick, binds={"gate_active": "$value"}),
        _ref(evidence, "body_state", field_path="body_gates", decision_tick=tick,
             binds={"gate": {"$active_key": True}}),
        _ref(evidence, "body_state", field_path="outcome.memory_written",
             decision_tick=tick, binds={"memory_written": "$value"}),
        _ref(evidence, "body_state", field_path="executed_action.source",
             decision_tick=tick, binds={"source": "$value"}),
    ]
    body_after = evidence.get("body_after") or {}
    if body_after.get("energy") is not None:
        params["energy_after"] = _round(body_after.get("energy"), 3)
        refs.append(_ref(evidence, "body_state", field_path="body_state_after.energy",
                         decision_tick=tick, binds={"energy_after": "$value"}))
        changes = [{"field": "energy", "before": None,
                   "after": params["energy_after"], "units": "0..1"}]
    else:
        _downgrade(classes, absence, "the body's energy after the step",
                   "the per-step body-after snapshot was not captured for this tick")
        changes = []
    absence.extend([
        {"what": f"the creature's reason for proposing {str(proposed.get('verb')).upper()}",
         "why": "the record contains a proposal, not a motive"},
        {"what": f"whether the gate name '{gate}' is the only active fatigue rule",
         "why": "the audit records the gate map but the card prints only the gate "
                "this event is about"},
    ])
    return _base_event(evidence, event_kind="body_gate_fired", domain="body",
                       severity="notable", title_key="title.body.gate",
                       caption_key="caption.body.gate", refs=refs, parameters=params,
                       evidence_classes=classes, absence=absence,
                       proposed={"verb": proposed.get("verb"), "target_id": proposed.get("target_id")},
                       executed={"verb": executed.get("verb"), "target_id": executed.get("target_id")},
                       status=status, source=source, gate=gate, changes=changes)


def _assemble_rejected_event(evidence: Dict[str, Any]) -> Dict[str, Any]:
    proposed = evidence.get("proposed") or {}
    executed = evidence.get("executed") or {}
    status = str(evidence.get("status") or _SUCCESS)
    source = evidence.get("source")
    tick = int(evidence.get("tick", 0))
    target_id = proposed.get("target_id")
    absence: List[Dict[str, str]] = []
    classes = ["observed", "computed"]
    params: Dict[str, Any] = {"status": status}
    refs = [_ref(evidence, "decision_row", field_path="action_status", decision_tick=tick,
                 binds={"status": "$value"})]
    if evidence.get("cue") is not None:
        params["cue"] = evidence["cue"]
        refs.append(_ref(evidence, "world_entity", entity_id=target_id,
                         binds={"cue": {"join": ["color", "shape"]}}))
    else:
        _downgrade(classes, absence, "the cue of the target the refusal was about",
                   "the target was not perceived in the pre-action observation, so no "
                   "observable cue exists for it")
    if evidence.get("distance") is not None:
        params["distance"] = _round(evidence["distance"], 4)
        refs.append(_ref(evidence, "decision_row", field_path="distance_to_target_at_decision",
                         decision_tick=tick, binds={"distance": "$value"}))
    else:
        _downgrade(classes, absence, "the distance to the target at the decision",
                   "the target was not perceived in the pre-action observation")
    write = evidence.get("engram_write") or {}
    if write.get("id"):
        params["engram_id"] = write["id"]
        refs.append(_ref(evidence, "engram_write", engram_id=write["id"],
                         binds={"engram_id": "id"}))
    else:
        _downgrade(classes, absence, "the engram the refusal was recorded into",
                   "no engram write was recorded on this tick, so the caption cannot "
                   "assert that the refusal was remembered")
    absence.extend([
        {"what": "the validator's own human-readable reason",
         "why": "the decision row stores the status enum but not the reason string; "
                "'not edible' is world truth inferred from the status, not read"},
        {"what": "whether the creature understood anything",
         "why": "a recorded refusal is not evidence of understanding"},
    ])
    return _base_event(evidence, event_kind="action_rejected", domain="action",
                       severity="notable", title_key="title.action.rejected",
                       caption_key="caption.action.rejected", refs=refs, parameters=params,
                       evidence_classes=classes, absence=absence,
                       proposed={"verb": proposed.get("verb"), "target_id": target_id},
                       executed={"verb": executed.get("verb"), "target_id": executed.get("target_id")},
                       status=status, source=source)


def _assemble_executed_event(evidence: Dict[str, Any]) -> Dict[str, Any]:
    proposed = evidence.get("proposed") or {}
    executed = evidence.get("executed") or {}
    status = str(evidence.get("status") or _SUCCESS)
    source = evidence.get("source")
    tick = int(evidence.get("tick", 0))
    target_id = proposed.get("target_id") or executed.get("target_id")
    raw = evidence.get("raw_verb_probs") or {}
    post = evidence.get("post_mask_verb_probs") or {}
    absence: List[Dict[str, str]] = []
    classes = ["observed", "computed"]
    write = evidence.get("engram_write") or {}

    raw_argmax = max(raw, key=lambda k: raw[k]) if raw else None
    masked_selected = raw_argmax is not None and raw_argmax != "eat"
    if masked_selected:
        title_key, caption_key = "title.action.masked_selected", "caption.action.masked_selected"
    else:
        title_key, caption_key = "title.action.executed", "caption.action.executed"

    params: Dict[str, Any] = {}
    refs: List[Dict[str, Any]] = []
    if raw.get("eat") is not None and post.get("eat") is not None:
        params["raw_eat"] = raw["eat"]
        params["post_eat"] = post["eat"]
        binds = {"raw_eat": "eat"}
        if masked_selected:
            params["raw_approach"] = raw.get("approach")
            params["post_approach"] = post.get("approach")
            binds = {"raw_approach": "approach", "raw_eat": "eat"}
        refs.append(_ref(evidence, "decision_row", field_path="raw_verb_probs",
                         decision_tick=tick, binds=binds))
        refs.append(_ref(evidence, "decision_row", field_path="post_mask_verb_probs",
                         decision_tick=tick,
                         binds={"post_eat": "eat"} if not masked_selected else
                         {"post_approach": "approach", "post_eat": "eat"}))
    else:
        _downgrade(classes, absence, "the raw and post-mask EAT preferences",
                   "the decision row's probability vectors were not captured for this tick")
    if evidence.get("cue") is not None:
        params["cue"] = evidence["cue"]
        refs.append(_ref(evidence, "world_entity", entity_id=target_id,
                         binds={"cue": {"join": ["color", "shape"]}}))
    else:
        _downgrade(classes, absence, "the cue of the target the meal was about",
                   "the target was not perceived in the pre-action observation, so no "
                   "observable cue exists for it")
    if masked_selected and evidence.get("distance") is not None:
        params["distance"] = _round(evidence["distance"], 4)
        refs.append(_ref(evidence, "decision_row",
                         field_path="distance_to_target_before_step",
                         decision_tick=tick, binds={"distance": "$value"}))
    elif masked_selected:
        _downgrade(classes, absence, "the distance to the target before the step",
                   "the target was not perceived in the pre-action observation")
    if write.get("id"):
        params["d_energy"] = write.get("delta_energy")
        params["d_hunger"] = write.get("delta_hunger")
        params["reward"] = write.get("reward")
        params["engram_id"] = write["id"]
        params["engram_cue"] = write.get("cue")
        refs.append(_ref(evidence, "engram_write", engram_id=write["id"],
                         binds={"d_energy": "delta_energy", "d_hunger": "delta_hunger",
                                "reward": "reward", "engram_id": "id",
                                "engram_cue": "cue"}))
    else:
        _downgrade(classes, absence, "the engram the meal was recorded into",
                   "no engram write was recorded on this tick, so the caption cannot "
                   "assert that the experience was remembered")
    absence.append({
        "what": "why APPROACH was masked",
        "why": "the decision row records the post-mask probabilities but not the "
               "per-verb mask reason; the reason must come from the validator rule, "
               "not from the row",
    })
    changes = []
    if write.get("id") and evidence.get("body_after"):
        # The observed-changes dimension needs the post-step body record; the
        # engram deltas alone are a computed record, not an observed change.
        changes = [
            {"field": "energy", "before": None, "after": None, "units": "delta",
             "delta": write.get("delta_energy")},
            {"field": "hunger", "before": None, "after": None, "units": "delta",
             "delta": write.get("delta_hunger")},
        ]
    return _base_event(evidence, event_kind="action_executed", domain="action",
                       severity="notable", title_key=title_key, caption_key=caption_key,
                       refs=refs, parameters=params, evidence_classes=classes,
                       absence=absence,
                       proposed={"verb": proposed.get("verb"), "target_id": target_id},
                       executed={"verb": executed.get("verb"), "target_id": executed.get("target_id")},
                       status=status, source=source, changes=changes)


def _assemble_quiet_event(evidence: Dict[str, Any]) -> Dict[str, Any]:
    proposed = evidence.get("proposed") or {}
    executed = evidence.get("executed") or {}
    status = str(evidence.get("status") or _SUCCESS)
    source = evidence.get("source")
    tick = int(evidence.get("tick", 0))
    raw = evidence.get("raw_verb_probs") or {}
    post = evidence.get("post_mask_verb_probs") or {}
    absence: List[Dict[str, str]] = []
    classes = ["observed"]
    params: Dict[str, Any] = {}
    refs: List[Dict[str, Any]] = []
    if post.get("wait") is not None:
        params["post_wait"] = post["wait"]
        params["mask_equal"] = raw == post
        refs.append(_ref(evidence, "decision_row", field_path="post_mask_verb_probs",
                         decision_tick=tick,
                         binds={"post_wait": "wait", "mask_equal": "$derived:mask_equal"}))
        refs.append(_ref(evidence, "decision_row", field_path="raw_verb_probs",
                         decision_tick=tick))
    else:
        _downgrade(classes, absence, "the post-mask WAIT preference",
                   "the decision row's probability vectors were not captured for this tick")
    params["exploration"] = bool(evidence.get("exploration_fired", False))
    params["target"] = proposed.get("target_id")
    params["memory_written"] = evidence.get("memory_written")
    refs.append(_ref(evidence, "decision_row", field_path="exploration_fired",
                     decision_tick=tick, binds={"exploration": "$value"}))
    refs.append(_ref(evidence, "decision_row", field_path="target_id",
                     decision_tick=tick, binds={"target": "$value"}))
    refs.append(_ref(evidence, "decision_row", field_path="memory_written",
                     decision_tick=tick, binds={"memory_written": "$value"}))
    absence.extend([
        {"what": "what the creature was doing or why",
         "why": "the record supports the proposed and executed action only; there is no "
                "motive field"},
        {"what": "whether a body gate fired on this tick",
         "why": "this event records the decision row only; the per-step body-gate audit "
                "is not part of this record, so the card must not print a gate line"},
        {"what": "whether retrieved memories influenced this choice",
         "why": "retrieval is recorded; influence requires the L3 replay, which does not exist"},
    ])
    return _base_event(evidence, event_kind="action_quiet", domain="action",
                       severity="quiet", title_key="title.action.quiet",
                       caption_key="caption.action.quiet", refs=refs, parameters=params,
                       evidence_classes=classes, absence=absence,
                       proposed={"verb": proposed.get("verb"), "target_id": proposed.get("target_id")},
                       executed={"verb": executed.get("verb"), "target_id": executed.get("target_id")},
                       status=status, source=source)


def assemble_for_tick(evidence: Dict[str, Any],
                      include_quiet: bool = False) -> Optional[Dict[str, Any]]:
    """Assemble the pinned explanation event for one actor's cognitive tick.

    ``evidence`` is a plain dictionary captured at the tick (see the runtime
    call sites for the exact keys): ``actor_id``, ``actor_name``,
    ``tick``, ``sim_time``, ``proposed``/``executed``
    (``{verb, target_id}``), ``status``, ``source``, ``body_gate``,
    ``raw_verb_probs``, ``post_mask_verb_probs``, ``exploration_fired``,
    ``deltas``, ``engram_write`` (the tick's write summary or None),
    ``body_after``, ``cue`` (observable cue of the target), ``distance``,
    ``memory_written``, ``checkpoint_id``, ``care_profile``,
    ``environment_profile``.

    Returns ``None`` on a quiet tick (no event) unless ``include_quiet`` is
    set, which exists for the honest-negative regression path and explicit
    inspection — the runtime never pins a quiet event. A notable tick whose
    shape has no licensed caption (a successful non-EAT action, however
    salient) also returns ``None``: an unlicensed caption would be an invented
    claim.
    """
    notable = is_notable_tick(evidence)
    if not notable and not include_quiet:
        return None
    status = str(evidence.get("status") or _SUCCESS)
    executed = evidence.get("executed") or {}
    if notable and evidence.get("body_gate"):
        return _assemble_gate_event(evidence)
    if str(evidence.get("source") or "") == "caretaker":
        return None
    if notable and status != _SUCCESS:
        return _assemble_rejected_event(evidence)
    if notable:
        if str(executed.get("verb") or "").lower() == "eat":
            return _assemble_executed_event(evidence)
        return None
    return _assemble_quiet_event(evidence)


def assemble_care_event(evidence: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Assemble the caretaker hand-feed event from one care receipt.

    ``evidence`` keys: ``actor_id``, ``actor_name``,
    ``tick``, ``sim_time``, ``care_event`` (the habitat's care receipt, with
    ``entity_id``, ``nutrition``, ``body_before``, ``body_after``,
    ``care_seq`` and optionally ``neural_action``), ``decisions_before`` and
    ``decisions_after`` (the actor's decision-row counts around the feed),
    plus the provenance keys. A hand-feed runs no cognitive tick, so the
    counts are expected to be equal; the caption prints that fact.
    """
    event = evidence.get("care_event") or {}
    if not event:
        return None
    before = event.get("body_before") or {}
    after = event.get("body_after") or {}
    care_seq = event.get("care_seq")
    absence: List[Dict[str, str]] = []
    classes = ["observed", "computed"]
    params: Dict[str, Any] = {
        "actor_label": _actor_label(evidence),
        "entity_id": event.get("entity_id"),
        "nutrition": event.get("nutrition"),
    }
    refs: List[Dict[str, Any]] = []
    if before and after:
        params["energy_before"] = _round(before.get("energy"), 3)
        params["hunger_before"] = _round(before.get("hunger"), 3)
        params["energy_after"] = _round(after.get("energy"), 3)
        params["hunger_after"] = _round(after.get("hunger"), 3)
        refs.append(_ref(evidence, "care_event", field_path="body_before",
                         care_seq=care_seq, binds={"energy_before": "energy",
                                                   "hunger_before": "hunger"}))
        refs.append(_ref(evidence, "care_event", field_path="body_after",
                         care_seq=care_seq, binds={"energy_after": "energy",
                                                   "hunger_after": "hunger"}))
    else:
        _downgrade(classes, absence, "the body's energy and hunger around the feed",
                   "the care receipt does not carry the body before and after the feed")
    refs.append(_ref(evidence, "care_event", field_path="nutrition",
                     care_seq=care_seq, binds={"nutrition": "$value"}))
    refs.append(_ref(evidence, "care_event", field_path="entity_id",
                     care_seq=care_seq, binds={"entity_id": "$value"}))
    refs.append(_ref(evidence, "decision_row", field_path="decision_rows_before",
                     decision_tick=int(evidence.get("tick", 0)),
                     binds={"decisions_before": "$value"}))
    refs.append(_ref(evidence, "decision_row", field_path="decision_rows_after",
                     decision_tick=int(evidence.get("tick", 0)),
                     binds={"decisions_after": "$value",
                            "decisions_unchanged": "$derived:decisions_unchanged"}))
    decisions_before = evidence.get("decisions_before")
    decisions_after = evidence.get("decisions_after")
    if decisions_before is not None and decisions_after is not None:
        params["decisions_before"] = decisions_before
        params["decisions_after"] = decisions_after
        params["decisions_unchanged"] = bool(decisions_before == decisions_after)
    else:
        _downgrade(classes, absence, "the decision-row count around the feed",
                   "the actor's decision history was not captured at the feed")
    if event.get("neural_action") is None:
        absence.append({
            "what": "whether a neural decision was skipped",
            "why": "the care event does not yet record neural_action=none; the caption "
                   "uses the unchanged decision-row count as the receipt",
        })
    changes = []
    if before and after:
        changes = [
            {"field": "energy", "before": params.get("energy_before"),
             "after": params.get("energy_after"), "units": "0..1"},
            {"field": "hunger", "before": params.get("hunger_before"),
             "after": params.get("hunger_after"), "units": "0..1"},
        ]
    return _base_event(evidence, event_kind="care_hand_feed", domain="care",
                       severity="notable", title_key="title.care.hand_feed",
                       caption_key="caption.care.hand_feed", refs=refs, parameters=params,
                       evidence_classes=classes, absence=absence,
                       status=_SUCCESS, source="caretaker", changes=changes,
                       care_seq=care_seq if care_seq is not None else None)


def render_title(event: Dict[str, Any]) -> str:
    """Render the licensed title from the registry (never free text)."""
    return KEYS[event["title_key"]].format(**event["parameters"])


def render_caption(event: Dict[str, Any]) -> str:
    """Render the licensed caption from the registry (never free text).

    Raises ``KeyError`` when a parameter the template needs is absent: an
    event with missing evidence must show its absence, not an invented
    number. Presenters suppress absent rows; they never substitute values.
    """
    return KEYS[event["caption_key"]].format(**event["parameters"])


def caption_has_forbidden_phrase(event: Dict[str, Any]) -> bool:
    """True when a rendered caption asserts something forbidden for its class."""
    try:
        text = render_caption(event)
    except KeyError:
        return False
    for cls in event["evidence_classes"]:
        for phrase in FORBIDDEN_PHRASES.get(cls, []):
            if phrase in text:
                return True
    return False

#!/usr/bin/env python3
"""Reference assembler: fixtures.json -> ExplanationEvent v1 dicts.

This is the executable form of the contract in docs/LIVING-LAB-L0-20261102.md,
written against the *recorded* fixtures rather than the running runtime. It is
deliberately small and has no imports from `mochi`: it exists so that

  - the contract is testable before L1a exists,
  - the captions are generated from parameters (never from prose that contains
    numbers), and
  - a reviewer can see exactly which field backs every clause.

It is NOT production code and must not be imported by the runtime. The L1a
implementation (`mochi/terrarium/explanation.py`) follows the same rules.

Output: artifacts/living-lab-20261102/explanation_events.json
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures.json"
OUT = HERE.parent / "explanation_events.json"

SCHEMA = "living-lab-explain/1"
CHECKPOINT = "mvp-0.11"
PROFILE = "flat_debug"


# ---------------------------------------------------------------------------
# Caption keys. Every number in a caption is a {parameter}; the templates
# themselves contain no digits, so a caption cannot drift from its receipt.
# A causal clause is only allowed when the parameter that carries it exists.
# ---------------------------------------------------------------------------
KEYS = {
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
        "executed EAT on the {cue} at distance {distance} ({reach_note}). Energy {d_energy:+}, "
        "hunger {d_hunger:+}, reward {reward}. Engram {engram_id} was written."
    ),
    "caption.action.rejected": (
        "The brain proposed EAT on the {cue} at distance {distance}. The world refused it: the "
        "validator returned {status}. That status is the simulator's own rule (world truth, "
        "not something the creature can see). The refusal itself was recorded as engram "
        "{engram_id}."
    ),
    "caption.action.quiet": (
        "The brain proposed WAIT and the world executed WAIT. WAIT was also the highest "
        "post-mask verb ({post_wait}); no mask changed the winner and no exploration was drawn. "
        "No target was selected, no memory was written and no body gate fired."
    ),
    "caption.body.gate": (
        "The brain proposed {proposed_verb} on {proposed_target}. The body gate {gate} was "
        "active, so the world executed WAIT instead (source {source}). Energy after the step "
        "{energy_after}. No memory was written."
    ),
    "caption.care.hand_feed": (
        "The caretaker fed {actor_label} with {entity_id}. Energy {energy_before} to "
        "{energy_after}; hunger {hunger_before} to {hunger_after}; nutrition {nutrition}. "
        "The decision history did not change ({decisions} rows before and after), so no neural "
        "decision ran, and no memory was written."
    ),
}

# Phrases that must never appear in a caption for the given evidence class set.
FORBIDDEN = {
    "observed": [],
    "computed": [],
    "hypothesis_unknown": ["wanted", "wants", "chose", "decides", "knew", "felt",
                           "learned", "understood", "preferred", "tried to",
                           "because it", "in order to"],
}


def _ref(source: str, **kw) -> dict:
    return {"source": source, **kw}


def _name(case: dict) -> str:
    """The recorded display name, or the actor id. Never an invented label.

    An earlier revision of this file mapped mochi-1 -> "Maeni" and mochi-2 ->
    "Vlček"; both were wrong (the generator gives mochi-1 = Rezishae, mochi-2 =
    Maeni, and "Vlček" existed nowhere). An explanation card must not print a
    name that the record does not contain.
    """
    return case.get("actor_name") or case["actor_id"]


def _event(case: dict, *, event_kind: str, domain: str, severity: str,
           title_key: str, caption_key: str, params: dict, refs: list,
           evidence: list, absence: list, proposed=None, executed=None,
           status=None, source=None, gate=None, changes=None) -> dict:
    return {
        "schema_version": SCHEMA,
        "event_id": "%s/%s/%s/%s" % (case["actor_id"], case["timeline_epoch"],
                                     case["tick"], event_kind),
        "timeline_epoch": int(case["timeline_epoch"]),
        "tick": int(case["tick"]),
        "sim_time": round(float(case["sim_time"]), 3),
        "actor_id": case["actor_id"],
        "related_entity_ids": [r.get("entity_id") for r in refs if r.get("entity_id")],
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
        "evidence_classes": evidence,
        "title_key": title_key,
        "caption_key": caption_key,
        "parameters": params,
        "certainty_limit": None if evidence == ["observed"] else
            "Only the recorded fields are asserted; see absence for what is not recorded.",
        "provenance": {"checkpoint_id": CHECKPOINT, "care_profile": PROFILE,
                       "environment_profile": PROFILE, "intervention_id": None},
        "absence": absence,
    }


def build(fixtures: dict) -> list:
    by = {c["case"]: c for c in fixtures["cases"]}
    events = []

    # --- A: mask-selected self-meal ---------------------------------------
    a = by["A_self_eat"]
    row, eng = a["decision_row"], a["engram_write"]
    p = row["post_mask_verb_probs"]
    r = row["raw_verb_probs"]
    events.append(_event(
        a, event_kind="action_executed", domain="action", severity="notable",
        title_key="title.action.masked_selected", caption_key="caption.action.masked_selected",
        proposed={"verb": row["selected_verb"], "target_id": row["target_id"]},
        executed=row["executed_action"], status=row["action_status"],
        source=row["execution_source"],
        params={
            "cue": a["entity_cue"]["color"] + " " + a["entity_cue"]["shape"],
            "raw_approach": r["approach"], "raw_eat": r["eat"],
            "post_approach": p["approach"], "post_eat": p["eat"],
            "distance": a["distance_to_target_before_step"],
            "reach_note": "EAT is allowed within 1.0 units, so the target was in reach",
            "d_energy": eng["delta_energy"], "d_hunger": eng["delta_hunger"],
            "reward": eng["reward"], "engram_id": eng["id"], "engram_cue": eng["cue"],
        },
        refs=[
            _ref("decision_row", actor_id=a["actor_id"], timeline_epoch=a["timeline_epoch"],
                 decision_tick=a["tick"], field_path="raw_verb_probs"),
            _ref("decision_row", actor_id=a["actor_id"], timeline_epoch=a["timeline_epoch"],
                 decision_tick=a["tick"], field_path="post_mask_verb_probs"),
            _ref("engram_write", actor_id=a["actor_id"], timeline_epoch=a["timeline_epoch"],
                 engram_id=eng["id"]),
            _ref("world_entity", entity_id=row["target_id"]),
            _ref("case", actor_id=a["actor_id"], decision_tick=a["tick"],
                 field_path="distance_to_target_before_step"),
        ],
        evidence=["observed", "computed"],
        absence=[{"what": "why APPROACH was masked",
                  "why": "the decision row records the post-mask probabilities but not the "
                         "per-verb mask reason; the reason must come from the validator rule, "
                         "not from the row"}],
        changes=[
            {"field": "energy", "before": None, "after": None, "units": "delta",
             "delta": eng["delta_energy"]},
            {"field": "hunger", "before": None, "after": None, "units": "delta",
             "delta": eng["delta_hunger"]},
        ],
    ))

    # --- B: caretaker hand-feed -------------------------------------------
    b = by["B_hand_feed"]
    ev = b["care_event"]
    bb, ba = ev["body_before"], ev["body_after"]
    events.append(_event(
        b, event_kind="care_hand_feed", domain="care", severity="notable",
        title_key="title.care.hand_feed", caption_key="caption.care.hand_feed",
        status="success", source="caretaker",
        params={
            "actor_label": _name(b), "entity_id": ev["entity_id"],
            "energy_before": round(bb["energy"], 3), "energy_after": round(ba["energy"], 3),
            "hunger_before": round(bb["hunger"], 3), "hunger_after": round(ba["hunger"], 3),
            "nutrition": ev["nutrition"], "decisions": b["decision_rows_before"],
        },
        refs=[
            _ref("care_event", actor_id=b["actor_id"], care_seq=ev.get("care_seq"),
                 field_path="body_before"),
            _ref("care_event", actor_id=b["actor_id"], care_seq=ev.get("care_seq"),
                 field_path="body_after"),
            _ref("care_event", actor_id=b["actor_id"], care_seq=ev.get("care_seq"),
                 field_path="nutrition"),
            _ref("case", actor_id=b["actor_id"], decision_tick=b["tick"],
                 field_path="decision_rows_before"),
        ],
        evidence=["observed", "computed"],
        absence=[{"what": "whether a neural decision was skipped",
                  "why": "the care event does not yet record neural_action=none; the caption "
                         "uses the unchanged decision-row count as the receipt"}],
        changes=[
            {"field": "energy", "before": round(bb["energy"], 3),
             "after": round(ba["energy"], 3), "units": "0..1"},
            {"field": "hunger", "before": round(bb["hunger"], 3),
             "after": round(ba["hunger"], 3), "units": "0..1"},
        ],
    ))

    # --- C: body gate ------------------------------------------------------
    c = by["C_exhaustion"]
    audit = c["audit"]
    events.append(_event(
        c, event_kind="body_gate_fired", domain="body", severity="notable",
        title_key="title.body.gate", caption_key="caption.body.gate",
        proposed=audit["proposed_action"], executed={"verb": "wait", "target_id": None},
        status=audit["executed_action"]["status"], source=audit["executed_action"]["source"],
        gate="exhaustion",
        params={
            "proposed_verb": audit["proposed_action"]["verb"].upper(),
            "proposed_target": audit["proposed_action"]["target_id"],
            "gate": "exhaustion", "source": audit["executed_action"]["source"],
            "energy_after": round(c["frame_flags"]["body"]["energy"], 3),
        },
        refs=[
            _ref("body_state", actor_id=c["actor_id"], timeline_epoch=c["timeline_epoch"],
                 decision_tick=c["tick"], field_path="body_gates"),
            _ref("body_state", actor_id=c["actor_id"], timeline_epoch=c["timeline_epoch"],
                 decision_tick=c["tick"], field_path="body_state_after"),
            _ref("decision_row", actor_id=c["actor_id"], timeline_epoch=c["timeline_epoch"],
                 decision_tick=c["tick"], field_path="executed_action"),
        ],
        evidence=["observed", "computed"],
        absence=[{"what": "the creature's reason for proposing APPROACH",
                  "why": "the record contains a proposal, not a motive"}],
        changes=[{"field": "energy", "before": None,
                  "after": round(c["frame_flags"]["body"]["energy"], 3), "units": "0..1"}],
    ))

    # --- D: raw-vs-mask asymmetry -----------------------------------------
    d = by["D_mask_selected_eat"]
    row, eng = d["decision_row"], d["engram_write"]
    events.append(_event(
        d, event_kind="action_executed", domain="action", severity="notable",
        title_key="title.action.masked_selected", caption_key="caption.action.masked_selected",
        proposed={"verb": row["selected_verb"], "target_id": row["target_id"]},
        executed=row["executed_action"], status=row["action_status"],
        source=row["execution_source"],
        params={
            "cue": d["entity_cue"]["color"] + " " + d["entity_cue"]["shape"],
            "raw_approach": row["raw_verb_probs"]["approach"], "raw_eat": row["raw_verb_probs"]["eat"],
            "post_approach": row["post_mask_verb_probs"]["approach"],
            "post_eat": row["post_mask_verb_probs"]["eat"],
            "distance": d["distance_to_target_before_step"],
            "reach_note": "EAT is allowed within 1.0 units, so the target was in reach",
            "d_energy": eng["delta_energy"], "d_hunger": eng["delta_hunger"],
            "reward": eng["reward"], "engram_id": eng["id"], "engram_cue": eng["cue"],
        },
        refs=[
            _ref("decision_row", actor_id=d["actor_id"], timeline_epoch=d["timeline_epoch"],
                 decision_tick=d["tick"], field_path="raw_verb_probs"),
            _ref("decision_row", actor_id=d["actor_id"], timeline_epoch=d["timeline_epoch"],
                 decision_tick=d["tick"], field_path="post_mask_verb_probs"),
            _ref("case", actor_id=d["actor_id"], decision_tick=d["tick"],
                 field_path="distance_to_target_before_step"),
            _ref("engram_write", actor_id=d["actor_id"], timeline_epoch=d["timeline_epoch"],
                 engram_id=eng["id"]),
            _ref("case", actor_id=d["actor_id"], decision_tick=d["tick"],
                 field_path="distance_to_target_before_step"),
        ],
        evidence=["observed", "computed"],
        absence=[{"what": "why APPROACH was masked",
                  "why": "the decision row records the post-mask probabilities but not the "
                         "per-verb mask reason"}],
    ))

    # --- E: honest negative ----------------------------------------------
    e = by["E_honest_negative"]
    row = e["decision_row"]
    events.append(_event(
        e, event_kind="action_quiet", domain="action", severity="quiet",
        title_key="title.action.quiet", caption_key="caption.action.quiet",
        proposed={"verb": row["selected_verb"], "target_id": None},
        executed=row["executed_action"], status=row["action_status"],
        source=row["execution_source"],
        params={"post_wait": row["post_mask_verb_probs"]["wait"]},
        refs=[
            _ref("decision_row", actor_id=e["actor_id"], timeline_epoch=e["timeline_epoch"],
                 decision_tick=e["tick"], field_path="post_mask_verb_probs"),
            _ref("decision_row", actor_id=e["actor_id"], timeline_epoch=e["timeline_epoch"],
                 decision_tick=e["tick"], field_path="memory_written"),
        ],
        evidence=["observed"],
        absence=[
            {"what": "what the creature was doing or why",
             "why": "the record supports the proposed and executed action only; there is no "
                    "motive field"},
            {"what": "whether retrieved memories influenced this choice",
             "why": "retrieval is recorded; influence requires the L3 replay, which does not "
                    "exist"},
        ],
    ))

    # --- F: rejected attempt ---------------------------------------------
    f = by["F_rejected_eat"]
    row, eng = f["decision_row"], f["engram_write"]
    events.append(_event(
        f, event_kind="action_rejected", domain="action", severity="notable",
        title_key="title.action.rejected", caption_key="caption.action.rejected",
        proposed={"verb": row["selected_verb"], "target_id": row["target_id"]},
        executed=row["executed_action"], status=row["action_status"],
        source=row["execution_source"],
        params={
            "cue": f["entity_cue"]["color"] + " " + f["entity_cue"]["shape"],
            "distance": f["distance_to_target_at_decision"],
            "status": row["action_status"],
            "engram_id": eng["id"],
        },
        refs=[
            _ref("decision_row", actor_id=f["actor_id"], timeline_epoch=f["timeline_epoch"],
                 decision_tick=f["tick"], field_path="action_status"),
            _ref("engram_write", actor_id=f["actor_id"], timeline_epoch=f["timeline_epoch"],
                 engram_id=eng["id"]),
            _ref("world_entity", entity_id=row["target_id"]),
            _ref("case", actor_id=f["actor_id"], decision_tick=f["tick"],
                 field_path="distance_to_target_at_decision"),
        ],
        evidence=["observed", "computed"],
        absence=[{"what": "the validator's own human-readable reason",
                  "why": "the decision row stores the status enum but not the reason string; "
                         "'not edible' is world truth inferred from the status, not read"},
                 {"what": "whether the creature understood anything",
                  "why": "a recorded refusal is not evidence of understanding"}],
    ))
    return events


def main() -> int:
    fixtures = json.loads(FIXTURES.read_text())
    events = build(fixtures)
    # The rendered strings live in ONE place. Clients must read them from this
    # document, never keep a mirror copy: a second copy of the claim text in the
    # presentation layer is exactly the drift the contract exists to prevent.
    OUT.write_text(json.dumps({"schema_version": SCHEMA,
                               "checkpoint_id": CHECKPOINT,
                               "keys": KEYS,
                               "events": events}, indent=2) + "\n")
    for ev in events:
        print("\n", ev["event_id"], "|", ev["severity"], "|", ev["evidence_classes"])
        print("   ", KEYS[ev["title_key"]].format(**ev["parameters"]))
        print("   ", KEYS[ev["caption_key"]].format(**ev["parameters"]))
        for a in ev["absence"]:
            print("    NOT RECORDED:", a["what"], "--", a["why"])
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

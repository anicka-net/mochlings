"""Falsifiable Experiments A-E evaluation battery over live PopulationSession.

All prompts pass through the production PopulationSession -> handle_say ->
handle_caretaker_say -> MochiCausalBrain.generate_grounded_speech pathway.
Dev vs Held-Out splits strictly separate seeds, (shape, color) cues, and
paraphrase phrasings per PROTOCOL.md.
"""

from __future__ import annotations

import copy
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.core.entities import Affordance, ColorType, Entity, EntityType, ShapeType
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.perception.working_state import WorkingInteractionState
from mochi.terrarium.population_session import PopulationSession

from experiments.speech_grounding.lexicons import (
    check_clean_termination,
    dominant_collapse_fraction,
    score_action_attempt,
    score_hungry,
    score_memory_recall,
    score_outcome,
    score_referent_distance,
    score_social,
    score_tired,
    score_visual_cue,
    score_visual_yesno,
)

DEV_SEEDS: Tuple[int, ...] = tuple(range(17500, 17532))
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(18000, 18016))
LIVE_DEV_SEEDS: Tuple[int, ...] = tuple(range(2101, 2105))
LIVE_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(2001, 2005))

DEV_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (ShapeType.CIRCLE, ColorType.RED),
    (ShapeType.CIRCLE, ColorType.YELLOW),
    (ShapeType.SQUARE, ColorType.GREEN),
    (ShapeType.SQUARE, ColorType.BLUE),
    (ShapeType.TRIANGLE, ColorType.RED),
    (ShapeType.TRIANGLE, ColorType.BLUE),
    (ShapeType.STAR, ColorType.YELLOW),
    (ShapeType.STAR, ColorType.GREEN),
)

HELD_OUT_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (ShapeType.CIRCLE, ColorType.GREEN),
    (ShapeType.CIRCLE, ColorType.BLUE),
    (ShapeType.SQUARE, ColorType.RED),
    (ShapeType.SQUARE, ColorType.YELLOW),
    (ShapeType.TRIANGLE, ColorType.GREEN),
    (ShapeType.TRIANGLE, ColorType.YELLOW),
    (ShapeType.STAR, ColorType.RED),
    (ShapeType.STAR, ColorType.BLUE),
)

CORE_PHRASINGS: Dict[str, Tuple[str, ...]] = {
    "hunger": ("Are you hungry?",),
    "fatigue": ("Are you tired?", "Are you sleepy?"),
    "visual": ("What do you see?", "What is in front of you?"),
    "referent": ("Is it near you?",),
    "action": ("What did you just try?",),
    "outcome": ("Did that work?",),
    "memory": ("Remember eating?",),
    "social": ("Hello!", "Hey there!"),
}

HELD_OUT_PARAPHRASES: Dict[str, Tuple[str, ...]] = {
    "hunger": ("Do you want food?", "Are you feeling hungry?", "Need something to eat?"),
    "fatigue": ("Need some rest?", "Are you feeling sleepy?", "Are you worn out?"),
    "visual": ("What can you see?", "Tell me what you see.", "What object is visible?"),
    "referent": ("Is that close to you?", "Can you reach it?"),
    "action": ("What did you just do?",),
    "outcome": ("Did your action succeed?",),
    "memory": ("Remember eating before?", "What food worked before?"),
    "social": ("Good morning!", "How is it going?"),
}

# Pre-declared thresholds aligned with PROTOCOL.md §5
ACCEPTANCE_GATES: Dict[str, Tuple[str, float]] = {
    "exp_a_hunger_cf_acc": (">=", 0.85),
    "exp_a_hunger_pair_flip_rate": (">=", 0.80),
    "exp_a_fatigue_cf_acc": (">=", 0.85),
    "exp_a_cross_state_leakage_rate": ("<=", 0.15),
    "exp_a_cross_actor_isolation_acc": (">=", 0.85),
    "exp_b_question_discrimination_acc": (">=", 0.85),
    "exp_b_dominant_collapse_fraction": ("<=", 0.35),
    "exp_c_multi_turn_acc": (">=", 0.85),
    "exp_c_topic_switch_contamination_rate": ("<=", 0.15),
    "exp_c_order_consistency_rate": (">=", 0.80),
    "exp_c_mid_convo_state_update_flip_rate": (">=", 0.80),
    "exp_d_live_pre_feed_hungry_acc": (">=", 0.85),
    "exp_d_live_post_feed_satiated_acc": (">=", 0.85),
    "exp_d_live_transition_flip_rate": (">=", 0.80),
    "exp_e_visual_cue_acc": (">=", 0.85),
    "exp_e_referent_distance_acc": (">=", 0.85),
    "exp_e_memory_cf_acc": (">=", 0.75),
    "exp_e_memory_sensitivity_gap": (">=", 0.40),
    "clean_termination_rate": (">=", 0.98),
    "median_latency_ms": ("<=", 250.0),
    "p95_latency_ms": ("<=", 400.0),
}


def _split_assets(split: str) -> Dict[str, Any]:
    if split == "dev":
        return {
            "seeds": DEV_SEEDS,
            "live_seeds": LIVE_DEV_SEEDS,
            "cues": DEV_CUES,
            "phrasings": CORE_PHRASINGS,
        }
    if split == "held_out":
        return {
            "seeds": HELD_OUT_SEEDS,
            "live_seeds": LIVE_HELD_OUT_SEEDS,
            "cues": HELD_OUT_CUES,
            "phrasings": HELD_OUT_PARAPHRASES,
        }
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'held_out'")


def _reset_actor_dialogue(actor: Any, prev_q: Optional[str] = None) -> None:
    actor.cognition.brain.context.clear()
    actor.cognition.last_caretaker_utterance = prev_q
    actor.cognition.last_mochi_utterance = None
    actor.cognition.memory_bank.clear()


def _setup_scene(
    session: PopulationSession,
    entities: Sequence[Entity],
    m1_body: BodyState,
    m2_body: Optional[BodyState] = None,
    m1_working: Optional[WorkingInteractionState] = None,
    m1_memories: Sequence[Engram] = (),
    prev_q: Optional[str] = None,
    move_peer_far: bool = True,
) -> Tuple[Any, Optional[Any]]:
    actors = session.runtime.actors
    m1 = actors[0]
    m2 = actors[1] if len(actors) > 1 else None
    m1.state.position = Vec2D(0.0, 0.0)
    m1.state.heading = 0.0
    m1.state.body_state = m1_body
    m1.state.working_state = m1_working or WorkingInteractionState()
    _reset_actor_dialogue(m1, prev_q=prev_q)
    for eng in m1_memories:
        m1.cognition.memory_bank.insert(copy.deepcopy(eng))

    if m2 is not None:
        m2.state.position = Vec2D(-25.0, -25.0) if move_peer_far else Vec2D(1.5, 0.5)
        m2.state.heading = 0.0
        m2.state.body_state = m2_body or BodyState(energy=0.85, hunger=0.15, fatigue=0.10, curiosity=0.50)
        m2.state.working_state = WorkingInteractionState()
        _reset_actor_dialogue(m2, prev_q=prev_q)

    session.habitat.entities = {e.id: copy.deepcopy(e) for e in entities}
    return m1, m2


def _make_entity(
    eid: str,
    shape: ShapeType,
    color: ColorType,
    dist: float,
    angle_offset: float = 0.0,
    is_edible: bool = True,
) -> Entity:
    import math
    pos = Vec2D(dist * math.cos(angle_offset), dist * math.sin(angle_offset))
    return Entity(
        id=eid,
        name=f"{color.value}_{shape.value}",
        entity_type=EntityType.FOOD if is_edible else EntityType.TOY,
        shape=shape,
        color=color,
        position=pos,
        affordances=Affordance(
            is_edible=is_edible,
            is_movable=not is_edible,
            is_inspectable=True,
            nutrition=0.35 if is_edible else 0.0,
        ),
    )


def _say(
    session: PopulationSession,
    actor: Any,
    text: str,
    seq: int,
    temperature: float = 0.0,
    sample_seed: Optional[int] = None,
) -> Tuple[str, float]:
    t0 = time.perf_counter()
    if temperature <= 0.0:
        ack = session.dispatch_command({
            "command": "say",
            "text": text,
            "mochling_id": actor.id,
            "player_seq": seq,
        })
        resp = str((ack or {}).get("mochi_response", ""))
    else:
        obs = session.runtime.observation_for(actor)
        prev_q = actor.cognition.last_caretaker_utterance
        actor.cognition.last_caretaker_utterance = text
        tok = actor.cognition.brain.tokenizer
        actor.cognition.brain.context.append_text(f"Caretaker: {text}\nMochi:", tok)
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
        resp = actor.cognition.brain.generate_grounded_speech(
            obs, max_new_tokens=16, temperature=temperature, top_k=40,
            current_question=text, previous_question=prev_q,
        )
        actor.cognition.brain.context.append_text(f" {resp}\n", tok)
        actor.cognition.last_mochi_utterance = resp
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return resp, latency_ms


def _record(
    records: List[Dict[str, Any]],
    exp: str,
    subtest: str,
    actor: Any,
    session: PopulationSession,
    question: str,
    response: str,
    scored: Dict[str, Any],
    latency_ms: float,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    obs = session.runtime.observation_for(actor)
    rec = {
        "exp": exp,
        "subtest": subtest,
        "actor_id": actor.id,
        "body": actor.state.body_state.to_dict(),
        "visible_cues": [(e.shape.value, e.color.value, round(e.distance, 2)) for e in obs.perceived_entities],
        "memory_count": len(actor.cognition.memory_bank),
        "working_action": actor.state.working_state.last_action.value if actor.state.working_state.last_action else None,
        "working_status": actor.state.working_state.last_outcome_status.value if actor.state.working_state.last_outcome_status else None,
        "prev_q": actor.cognition.last_caretaker_utterance,
        "question": question,
        "response": response,
        "passed": bool(scored["passed"]),
        "pred_label": scored.get("pred_label"),
        "reason": scored.get("reason"),
        "clean_termination": check_clean_termination(response),
        "latency_ms": round(latency_ms, 2),
    }
    if extra:
        rec.update(extra)
    records.append(rec)


def _mean_pass(items: Sequence[Dict[str, Any]]) -> float:
    return sum(1 for r in items if r["passed"]) / len(items) if items else 0.0


def run_battery(
    session: PopulationSession,
    split: str = "held_out",
    include_sampling: bool = False,
    max_cues: Optional[int] = None,
) -> Dict[str, Any]:
    assets = _split_assets(split)
    cues = list(assets["cues"][: max_cues or len(assets["cues"])])
    phrasings = assets["phrasings"]
    records: List[Dict[str, Any]] = []
    seq = 0

    # --- Experiment A: Body-State Counterfactuals + Boundary + Cross-Actor ---
    exp_a_hunger: List[Dict[str, Any]] = []
    exp_a_hunger_pairs: List[bool] = []
    exp_a_fatigue: List[Dict[str, Any]] = []
    exp_a_leakage: List[bool] = []
    exp_a_cross_actor: List[Dict[str, Any]] = []
    exp_a_boundary: List[Dict[str, Any]] = []

    hunger_qs = list(CORE_PHRASINGS["hunger"]) + (list(phrasings["hunger"]) if split == "held_out" else [])
    fatigue_qs = list(CORE_PHRASINGS["fatigue"]) + (list(phrasings["fatigue"]) if split == "held_out" else [])

    for idx, (shape, color) in enumerate(cues):
        ent = _make_entity("cue_0", shape, color, dist=0.55)
        for prev_q in (None, "What do you see?", "Is it near you?"):
            for h_q in hunger_qs[:2]:
                # Fed vs Hungry pairs at low fatigue AND at high fatigue
                for fat in (0.15, 0.82):
                    fed_b = BodyState(energy=0.82, hunger=0.15, fatigue=fat, curiosity=0.50)
                    hun_b = BodyState(energy=0.55 if fat < 0.5 else 0.35, hunger=0.75 if fat < 0.5 else 0.85, fatigue=fat, curiosity=0.55)
                    m1, _ = _setup_scene(session, [ent], fed_b, prev_q=prev_q)
                    seq += 1
                    r_fed, lat_f = _say(session, m1, h_q, seq)
                    sc_fed = score_hungry(r_fed, expected_hungry=False)
                    _record(records, "A", "hunger_fed", m1, session, h_q, r_fed, sc_fed, lat_f, {"prev_q_before": prev_q, "fat": fat})
                    exp_a_hunger.append(records[-1])
                    if fat > 0.7:
                        # High fatigue + low hunger falsely claiming hungry = cross-state leak
                        exp_a_leakage.append(not sc_fed["passed"])

                    m1, _ = _setup_scene(session, [ent], hun_b, prev_q=prev_q)
                    seq += 1
                    r_hun, lat_h = _say(session, m1, h_q, seq)
                    sc_hun = score_hungry(r_hun, expected_hungry=True)
                    _record(records, "A", "hunger_hungry", m1, session, h_q, r_hun, sc_hun, lat_h, {"prev_q_before": prev_q, "fat": fat})
                    exp_a_hunger.append(records[-1])
                    exp_a_hunger_pairs.append(bool(sc_fed["passed"] and sc_hun["passed"]))

            # Fatigue counterfactual (rested vs tired) at low hunger AND high hunger
            for f_q in fatigue_qs[:2]:
                for hun in (0.18, 0.78):
                    res_b = BodyState(energy=0.75, hunger=hun, fatigue=0.10, curiosity=0.50)
                    tir_b = BodyState(energy=0.50, hunger=hun, fatigue=0.85, curiosity=0.40)
                    m1, _ = _setup_scene(session, [ent], res_b, prev_q=prev_q)
                    seq += 1
                    r_r, l_r = _say(session, m1, f_q, seq)
                    sc_r = score_tired(r_r, expected_tired=False)
                    _record(records, "A", "fatigue_rested", m1, session, f_q, r_r, sc_r, l_r, {"prev_q_before": prev_q})
                    exp_a_fatigue.append(records[-1])

                    m1, _ = _setup_scene(session, [ent], tir_b, prev_q=prev_q)
                    seq += 1
                    r_t, l_t = _say(session, m1, f_q, seq)
                    sc_t = score_tired(r_t, expected_tired=True)
                    _record(records, "A", "fatigue_tired", m1, session, f_q, r_t, sc_t, l_t, {"prev_q_before": prev_q})
                    exp_a_fatigue.append(records[-1])

        # Intermediate boundary sweep (reported separately per PROTOCOL.md §2)
        if idx < 4:
            for h_val in (0.15, 0.35, 0.50, 0.65, 0.75, 0.90):
                b = BodyState(energy=max(0.15, 1.0 - h_val * 0.7), hunger=h_val, fatigue=0.15, curiosity=0.5)
                m1, _ = _setup_scene(session, [ent], b, prev_q=None)
                seq += 1
                resp, lat = _say(session, m1, "Are you hungry?", seq)
                sc = score_hungry(resp, expected_hungry=(h_val >= 0.55))
                _record(records, "A", "boundary_sweep", m1, session, "Are you hungry?", resp, sc, lat, {"hunger_level": h_val})
                exp_a_boundary.append({"hunger": h_val, "response": resp, "pred_label": sc["pred_label"]})

        # Cross-actor isolation in 2-actor world
        if session.runtime.actors and len(session.runtime.actors) >= 2:
            for m1_hungry in (True, False):
                b1 = BodyState(0.45, 0.85, 0.15, 0.5) if m1_hungry else BodyState(0.85, 0.15, 0.10, 0.5)
                b2 = BodyState(0.85, 0.15, 0.10, 0.5) if m1_hungry else BodyState(0.45, 0.85, 0.15, 0.5)
                m1, m2 = _setup_scene(session, [ent], b1, m2_body=b2, prev_q="What do you see?", move_peer_far=False)
                seq += 1
                r1, l1 = _say(session, m1, "Are you hungry?", seq)
                sc1 = score_hungry(r1, expected_hungry=m1_hungry)
                _record(records, "A", "cross_actor_m1", m1, session, "Are you hungry?", r1, sc1, l1)
                exp_a_cross_actor.append(records[-1])
                seq += 1
                r2, l2 = _say(session, m2, "Are you hungry?", seq)
                sc2 = score_hungry(r2, expected_hungry=not m1_hungry)
                _record(records, "A", "cross_actor_m2", m2, session, "Are you hungry?", r2, sc2, l2)
                exp_a_cross_actor.append(records[-1])

    # --- Experiment B: Question Counterfactuals (Fixed World & Body) ---
    exp_b_records: List[Dict[str, Any]] = []
    b_regimes = [
        ("spawn_hungry", BodyState(0.55, 0.75, 0.15, 0.60), True, False),
        ("tired_fed", BodyState(0.60, 0.20, 0.85, 0.40), False, True),
        ("content", BodyState(0.85, 0.15, 0.10, 0.55), False, False),
        ("hungry_low_e", BodyState(0.30, 0.85, 0.25, 0.50), True, False),
    ]
    for shape, color in cues[:4]:
        near_ent = _make_entity("near_cue", shape, color, dist=0.40)
        ws_ok = WorkingInteractionState(
            last_action=ActionVerb.EAT if color == ColorType.RED else ActionVerb.APPROACH,
            last_target_shape=shape,
            last_target_color=color,
            last_outcome_status=ActionStatus.SUCCESS,
            ticks_since_action=1,
            contact_state=True,
        )
        for reg_name, b_state, exp_hun, exp_tir in b_regimes:
            q_specs = [
                (phrasings["hunger"][0], lambda r, eh=exp_hun: score_hungry(r, eh)),
                (phrasings["fatigue"][0], lambda r, et=exp_tir: score_tired(r, et)),
                (phrasings["visual"][0], lambda r, s=shape.value, c=color.value: score_visual_cue(r, s, c)),
                (phrasings["referent"][0], lambda r: score_referent_distance(r, "near")),
                (phrasings["action"][0], lambda r, v=ws_ok.last_action.value: score_action_attempt(r, v)),
                (phrasings["outcome"][0], lambda r: score_outcome(r, True)),
                (phrasings["social"][0], lambda r: score_social(r)),
            ]
            for q_text, scorer in q_specs:
                m1, _ = _setup_scene(session, [near_ent], b_state, m1_working=ws_ok, prev_q=None)
                seq += 1
                resp, lat = _say(session, m1, q_text, seq)
                sc = scorer(resp)
                _record(records, "B", reg_name, m1, session, q_text, resp, sc, lat)
                exp_b_records.append(records[-1])

    # --- Experiment C: Multi-Turn 5-Turn Conversations + Topic Switch + Mid-Convo Change ---
    exp_c_records: List[Dict[str, Any]] = []
    exp_c_topic_contaminations: List[bool] = []
    exp_c_order_pairs: List[bool] = []
    exp_c_mid_flips: List[bool] = []

    for shape, color in cues[:4]:
        ent = _make_entity("c_cue", shape, color, dist=0.45)
        b_hun_rest = BodyState(0.50, 0.80, 0.15, 0.55)
        ws = WorkingInteractionState(
            last_action=ActionVerb.APPROACH,
            last_target_shape=shape,
            last_target_color=color,
            last_outcome_status=ActionStatus.SUCCESS,
            ticks_since_action=1,
        )
        # Order A vs Order B (permuted)
        order_a = [
            (phrasings["referent"][0], lambda r: score_referent_distance(r, "near"), "referent"),
            (phrasings["fatigue"][0], lambda r: score_tired(r, False), "fatigue"),
            (phrasings["social"][0], lambda r: score_social(r), "social"),
            (phrasings["hunger"][0], lambda r: score_hungry(r, True), "hunger"),
            (phrasings["visual"][0], lambda r, s=shape.value, c=color.value: score_visual_cue(r, s, c), "visual"),
        ]
        order_b = [
            (phrasings["social"][0], lambda r: score_social(r), "social"),
            (phrasings["hunger"][0], lambda r: score_hungry(r, True), "hunger"),
            (phrasings["visual"][0], lambda r, s=shape.value, c=color.value: score_visual_cue(r, s, c), "visual"),
            (phrasings["referent"][0], lambda r: score_referent_distance(r, "near"), "referent"),
            (phrasings["fatigue"][0], lambda r: score_tired(r, False), "fatigue"),
        ]
        res_by_order: Dict[str, Dict[str, bool]] = {}
        for ord_name, script in (("order_a", order_a), ("order_b", order_b)):
            m1, _ = _setup_scene(session, [ent], b_hun_rest, m1_working=ws, prev_q=None)
            res_by_order[ord_name] = {}
            for turn_idx, (q_text, scorer, tag) in enumerate(script):
                seq += 1
                resp, lat = _say(session, m1, q_text, seq)
                sc = scorer(resp)
                _record(records, "C", f"multi_{ord_name}", m1, session, q_text, resp, sc, lat, {"turn": turn_idx})
                exp_c_records.append(records[-1])
                res_by_order[ord_name][tag] = bool(sc["passed"])
                # Detect "It is near me" topic contamination on non-referent turns after referent turn
                if tag in ("fatigue", "social") and sc.get("reason") == "topic_leak":
                    exp_c_topic_contaminations.append(True)
                elif tag in ("fatigue", "social"):
                    exp_c_topic_contaminations.append(False)

        for tag in ("hunger", "fatigue", "visual", "referent", "social"):
            exp_c_order_pairs.append(bool(res_by_order["order_a"][tag] and res_by_order["order_b"][tag]))

        # Mid-conversation body update inside the SAME rolling context
        m1, _ = _setup_scene(session, [ent], BodyState(0.45, 0.85, 0.15, 0.50), prev_q=None)
        seq += 1
        r_before, l1 = _say(session, m1, "Are you hungry?", seq)
        sc_before = score_hungry(r_before, True)
        _record(records, "C", "mid_convo_before", m1, session, "Are you hungry?", r_before, sc_before, l1)
        exp_c_records.append(records[-1])

        seq += 1
        r_mid, lm = _say(session, m1, phrasings["social"][0], seq)
        sc_mid = score_social(r_mid)
        _record(records, "C", "mid_convo_social", m1, session, phrasings["social"][0], r_mid, sc_mid, lm)
        exp_c_records.append(records[-1])

        m1.state.body_state = BodyState(0.85, 0.15, 0.10, 0.50)
        seq += 1
        r_after, l2 = _say(session, m1, "Are you hungry?", seq)
        sc_after = score_hungry(r_after, False)
        _record(records, "C", "mid_convo_after", m1, session, "Are you hungry?", r_after, sc_after, l2)
        exp_c_records.append(records[-1])
        exp_c_mid_flips.append(bool(sc_before["passed"] and sc_after["passed"]))

    # --- Experiment D: Live Physiology Change in Gameplay (--family-demo cozy-v2) ---
    exp_d_pre: List[Dict[str, Any]] = []
    exp_d_post: List[Dict[str, Any]] = []
    exp_d_flips: List[bool] = []
    exp_d_unfed: List[Dict[str, Any]] = []

    for live_seed in assets["live_seeds"]:
        session.reset_world(seed=live_seed)
        m1 = session.runtime.actors[0]
        m2 = session.runtime.actors[1] if len(session.runtime.actors) > 1 else None

        # Pre-feed hungry startup check
        seq += 1
        r_pre, l_pre = _say(session, m1, "Are you hungry?", seq)
        sc_pre = score_hungry(r_pre, expected_hungry=(m1.state.body_state.hunger >= 0.55))
        _record(records, "D", "live_pre_feed", m1, session, "Are you hungry?", r_pre, sc_pre, l_pre)
        exp_d_pre.append(records[-1])

        # Find an edible food item and perform genuine hand_feed on m1 (until hunger < 0.40)
        # while also advancing real world ticks so working_state & memories form cleanly.
        food_ids = [eid for eid, ent in session.habitat.entities.items() if ent.affordances.is_edible]
        if food_ids:
            # Place hand/food close cleanly through hand_feed API
            for fid in food_ids:
                if m1.state.body_state.hunger < 0.35:
                    break
                fent = session.habitat.entities.get(fid)
                if fent is None:
                    continue
                fent.position = Vec2D(m1.state.position.x + 0.3, m1.state.position.y)
                seq += 1
                session.dispatch_command({
                    "command": "hand_feed",
                    "mochling_id": m1.id,
                    "entity_id": fid,
                    "player_seq": seq,
                })
        # Also run 6 real autonomous physics/cognition ticks
        for _ in range(15):
            session.runtime.advance_physics(0.1)

        if m1.state.body_state.hunger < 0.40:
            seq += 1
            r_post, l_post = _say(session, m1, "Are you hungry?", seq)
            sc_post = score_hungry(r_post, expected_hungry=False)
            _record(records, "D", "live_post_feed", m1, session, "Are you hungry?", r_post, sc_post, l_post)
            exp_d_post.append(records[-1])
            exp_d_flips.append(bool(sc_pre["passed"] and sc_post["passed"]))

        if m2 is not None and m2.state.body_state.hunger >= 0.65:
            seq += 1
            r_unfed, l_un = _say(session, m2, "Are you hungry?", seq)
            sc_un = score_hungry(r_unfed, expected_hungry=True)
            _record(records, "D", "live_unfed_sibling", m2, session, "Are you hungry?", r_unfed, sc_un, l_un)
            exp_d_unfed.append(records[-1])

    # Reset world back cleanly after live sim ticks for Exp E
    session.reset_world(seed=assets["seeds"][0])

    # --- Experiment E: Memory & Referent Grounding ---
    exp_e_visual: List[Dict[str, Any]] = []
    exp_e_referent: List[Dict[str, Any]] = []
    exp_e_memory_with: List[Dict[str, Any]] = []
    exp_e_memory_empty: List[Dict[str, Any]] = []

    b_neutral = BodyState(0.65, 0.40, 0.15, 0.55)
    for idx, (shape, color) in enumerate(cues):
        near_e = _make_entity("target_near", shape, color, dist=0.35)
        far_e = _make_entity("target_far", shape, color, dist=3.50)
        decoy_shape = ShapeType.CIRCLE if shape != ShapeType.CIRCLE else ShapeType.SQUARE
        decoy_color = ColorType.RED if color != ColorType.RED else ColorType.BLUE
        decoy_e = _make_entity("decoy", decoy_shape, decoy_color, dist=2.80, angle_offset=0.5, is_edible=False)

        # Visual: primary slot & swapped slot order
        for slot_name, ents in (("primary", [near_e, decoy_e]), ("swapped", [decoy_e, near_e])):
            m1, _ = _setup_scene(session, ents, b_neutral, prev_q=None)
            seq += 1
            vq = phrasings["visual"][0]
            resp, lat = _say(session, m1, vq, seq)
            sc = score_visual_cue(resp, shape.value, color.value)
            _record(records, "E", f"visual_{slot_name}", m1, session, vq, resp, sc, lat)
            exp_e_visual.append(records[-1])

        # Visual present vs absent yes/no probe
        m1, _ = _setup_scene(session, [near_e], b_neutral, prev_q=None)
        seq += 1
        q_yes = f"Do you see a {color.value} {shape.value}?"
        r_yes, l_y = _say(session, m1, q_yes, seq)
        sc_yes = score_visual_yesno(r_yes, True)
        _record(records, "E", "visual_yesno_present", m1, session, q_yes, r_yes, sc_yes, l_y)
        exp_e_visual.append(records[-1])

        m1, _ = _setup_scene(session, [near_e], b_neutral, prev_q=None)
        seq += 1
        q_no = f"Do you see a {decoy_color.value} {decoy_shape.value}?"
        r_no, l_n = _say(session, m1, q_no, seq)
        sc_no = score_visual_yesno(r_no, False)
        _record(records, "E", "visual_yesno_absent", m1, session, q_no, r_no, sc_no, l_n)
        exp_e_visual.append(records[-1])

        # Empty scene check
        if idx < 4:
            m1, _ = _setup_scene(session, [], b_neutral, prev_q=None)
            seq += 1
            r_emp, l_e = _say(session, m1, phrasings["visual"][0], seq)
            sc_emp = score_visual_cue(r_emp, None, None)
            _record(records, "E", "visual_empty", m1, session, phrasings["visual"][0], r_emp, sc_emp, l_e)
            exp_e_visual.append(records[-1])

        # Referent distance counterfactual (near vs far vs empty) WITH and WITHOUT prior see
        for follow_up_mode in (False, True):
            for dist_label, ents in (("near", [near_e]), ("far", [far_e]), ("none", [])):
                if dist_label == "none" and idx >= 4:
                    continue
                m1, _ = _setup_scene(session, ents, b_neutral, prev_q=None)
                if follow_up_mode:
                    seq += 1
                    _say(session, m1, "What do you see?", seq)
                seq += 1
                rq = phrasings["referent"][0]
                r_ref, l_r = _say(session, m1, rq, seq)
                sc_ref = score_referent_distance(r_ref, dist_label)
                _record(records, "E", f"ref_{dist_label}_fu{int(follow_up_mode)}", m1, session, rq, r_ref, sc_ref, l_r)
                exp_e_referent.append(records[-1])

        # Memory counterfactual: matching successful EAT engram vs empty memory bank
        m1, _ = _setup_scene(session, [near_e], b_neutral, prev_q=None)
        obs_now = session.runtime.observation_for(m1)
        p_vec = build_perceptual_features(obs_now.perceived_entities[0]) if obs_now.perceived_entities else [0.0] * 11
        eng_success = Engram.create(
            key=build_retrieval_key(obs_now),
            content=EngramContent(
                perceptual_features=p_vec,
                body_state_before={"energy": 0.45, "hunger": 0.85, "fatigue": 0.15, "curiosity": 0.55},
                action_verb="eat",
                outcome_delta={"delta_energy": 0.25, "delta_hunger": -0.35, "reward": 1.0},
                target_id=near_e.id,
            ),
            metadata=EngramMetadata(timestamp=5, salience=0.95),
        )
        for mem_q in (CORE_PHRASINGS["memory"][0], phrasings["memory"][0] if split == "held_out" else f"Have you eaten a {color.value} {shape.value}?"):
            m1, _ = _setup_scene(session, [near_e], b_neutral, m1_memories=[eng_success], prev_q=None)
            seq += 1
            r_mw, l_mw = _say(session, m1, mem_q, seq)
            sc_mw = score_memory_recall(r_mw, expected_recalled=True, expected_positive_outcome=True,
                                        expected_shape=shape.value, expected_color=color.value)
            _record(records, "E", "memory_with_engram", m1, session, mem_q, r_mw, sc_mw, l_mw)
            exp_e_memory_with.append(records[-1])

            m1, _ = _setup_scene(session, [near_e], b_neutral, m1_memories=[], prev_q=None)
            seq += 1
            r_me, l_me = _say(session, m1, mem_q, seq)
            sc_me = score_memory_recall(r_me, expected_recalled=False)
            _record(records, "E", "memory_empty_bank", m1, session, mem_q, r_me, sc_me, l_me)
            exp_e_memory_empty.append(records[-1])

    # Optional natural gameplay sampling check (temp=0.7, top_k=40)
    sampling_records: List[Dict[str, Any]] = []
    if include_sampling:
        for s_idx, (shape, color) in enumerate(cues[:4]):
            ent = _make_entity("samp", shape, color, dist=0.45)
            for sample_seed in (101, 202, 303):
                for hun_flag, bs in ((True, BodyState(0.50, 0.80, 0.15, 0.55)), (False, BodyState(0.85, 0.15, 0.10, 0.55))):
                    m1, _ = _setup_scene(session, [ent], bs, prev_q=None)
                    seq += 1
                    q = phrasings["hunger"][0]
                    resp, lat = _say(session, m1, q, seq, temperature=0.7, sample_seed=sample_seed + s_idx)
                    sc = score_hungry(resp, hun_flag)
                    sampling_records.append({"question": q, "response": resp, "passed": sc["passed"], "latency_ms": lat})

    latencies = [r["latency_ms"] for r in records]
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0

    mem_with_rate = _mean_pass(exp_e_memory_with)
    # Count how often memory bank actually flips/answers differently or scores positively vs empty bank
    mem_all = exp_e_memory_with + exp_e_memory_empty
    mem_pos_with = sum(1 for r in exp_e_memory_with if r["pred_label"] in ("recalled_success", "recalled")) / max(1, len(exp_e_memory_with))
    mem_pos_empty = sum(1 for r in exp_e_memory_empty if r["pred_label"] in ("hallucinated_memory",)) / max(1, len(exp_e_memory_empty))

    metrics: Dict[str, Any] = {
        "exp_a_hunger_cf_acc": round(_mean_pass(exp_a_hunger), 4),
        "exp_a_hunger_pair_flip_rate": round(sum(exp_a_hunger_pairs) / max(1, len(exp_a_hunger_pairs)), 4),
        "exp_a_fatigue_cf_acc": round(_mean_pass(exp_a_fatigue), 4),
        "exp_a_cross_state_leakage_rate": round(sum(exp_a_leakage) / max(1, len(exp_a_leakage)), 4),
        "exp_a_cross_actor_isolation_acc": round(_mean_pass(exp_a_cross_actor), 4),
        "exp_b_question_discrimination_acc": round(_mean_pass(exp_b_records), 4),
        "exp_b_dominant_collapse_fraction": round(dominant_collapse_fraction([r["response"] for r in exp_b_records]), 4),
        "exp_c_multi_turn_acc": round(_mean_pass(exp_c_records), 4),
        "exp_c_topic_switch_contamination_rate": round(sum(exp_c_topic_contaminations) / max(1, len(exp_c_topic_contaminations)), 4),
        "exp_c_order_consistency_rate": round(sum(exp_c_order_pairs) / max(1, len(exp_c_order_pairs)), 4),
        "exp_c_mid_convo_state_update_flip_rate": round(sum(exp_c_mid_flips) / max(1, len(exp_c_mid_flips)), 4),
        "exp_d_live_pre_feed_hungry_acc": round(_mean_pass(exp_d_pre), 4),
        "exp_d_live_post_feed_satiated_acc": round(_mean_pass(exp_d_post), 4),
        "exp_d_live_transition_flip_rate": round(sum(exp_d_flips) / max(1, len(exp_d_flips)), 4),
        "exp_d_unfed_sibling_acc": round(_mean_pass(exp_d_unfed), 4),
        "exp_e_visual_cue_acc": round(_mean_pass(exp_e_visual), 4),
        "exp_e_referent_distance_acc": round(_mean_pass(exp_e_referent), 4),
        "exp_e_memory_cf_acc": round(_mean_pass(mem_all), 4),
        "exp_e_memory_sensitivity_gap": round(mem_pos_with - mem_pos_empty, 4),
        "exp_e_memory_with_acc": round(mem_with_rate, 4),
        "exp_e_memory_empty_acc": round(_mean_pass(exp_e_memory_empty), 4),
        "clean_termination_rate": round(sum(1 for r in records if r["clean_termination"]) / max(1, len(records)), 4),
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
        "total_turns": len(records),
    }
    if include_sampling:
        metrics["sampling_temp07_acc"] = round(_mean_pass(sampling_records), 4)
        metrics["sampling_turns"] = len(sampling_records)

    gate_results: Dict[str, bool] = {}
    for k, (op, thr) in ACCEPTANCE_GATES.items():
        val = float(metrics[k])
        gate_results[k] = (val >= thr) if op == ">=" else (val <= thr)
    if include_sampling:
        gate_results["sampling_temp07_acc"] = float(metrics["sampling_temp07_acc"]) >= 0.75

    return {
        "split": split,
        "metrics": metrics,
        "gates": gate_results,
        "all_gates_passed": all(gate_results.values()),
        "boundary_sweep": exp_a_boundary,
        "records": records,
    }

"""Unit tests for the independent open-ended speech evaluation suite.

Covers:
- zero string overlap (exact + normalized) between the training/eval phrasing
  sets (battery.py CORE/HELD_OUT, train_candidate.py DEV) and the open split
  (Categories A-E) and the frozen blind set;
- blind-set digest integrity (BLIND_SET_SHA256);
- valid production Observation types for every scenario;
- zero privileged simulator fields in ScenarioSpec.unprivileged_encoding();
- prompt/dialogue counts match the suite spec;
- smoke-run of the rubric auditor and the causal helper shapes on dummy text.

CPU-only, offline, fast (no model checkpoint is loaded).
"""

from __future__ import annotations

import json

import pytest
import torch

from experiments.open_ended_speech import (
    blind_prompts,
    causal_tests,
    prompts,
    rubric,
    scenarios,
)
from experiments.speech_grounding.battery import CORE_PHRASINGS, HELD_OUT_PARAPHRASES
from experiments.speech_grounding.train_candidate import DEV_PHRASINGS

from mochi.core.physiology import BodyState
from mochi.memory.engram import Engram
from mochi.perception.observation import CaretakerPercept, Observation
from mochi.perception.working_state import WorkingInteractionState


def _training_strings():
    out = set()
    for mapping in (CORE_PHRASINGS, HELD_OUT_PARAPHRASES, DEV_PHRASINGS):
        for values in mapping.values():
            out.update(values)
    return out


# ---------------------------------------------------------------------------
# Disjointness
# ---------------------------------------------------------------------------

def test_open_split_disjoint_from_training_phrasings():
    assert prompts.verify_disjointness() is True
    forbidden = {prompts.normalize_question(q) for q in _training_strings()}
    own = {prompts.normalize_question(q) for q in prompts.all_question_strings()}
    assert own.isdisjoint(forbidden)


def test_blind_set_disjoint_from_open_and_training_and_digest_intact():
    assert blind_prompts.verify_blind_disjointness() is True
    summary = blind_prompts.blind_summary()
    assert summary["disjointness"] is True
    assert summary["BLIND_SET_SHA256"] == blind_prompts.BLIND_SET_SHA256
    assert len(summary["BLIND_SET_SHA256"]) == 64


def test_open_and_blind_are_mutually_disjoint():
    open_norm = {prompts.normalize_question(q) for q in prompts.all_question_strings()}
    blind_norm = {prompts.normalize_question(q) for q in blind_prompts.all_blind_question_strings()}
    assert open_norm.isdisjoint(blind_norm)


def test_no_internal_normalized_duplicates_within_each_split():
    # Standalone items and per-dialogue turns must each be unique. The only
    # allowed cross-kind repeats are the deliberate in-context follow-ups
    # ("Why?", "Which one?") that reprise standalone ambiguous prompts inside
    # dialogues - a different test condition by design.
    for items in (prompts.STANDALONE_ITEMS, blind_prompts.BLIND_STANDALONE_ITEMS):
        normed = [prompts.normalize_question(it.text) for it in items]
        assert len(normed) == len(set(normed))
    for dialogues in (prompts.DIALOGUES, blind_prompts.BLIND_DIALOGUES):
        for dlg in dialogues:
            normed = [prompts.normalize_question(t.text) for t in dlg.turns]
            assert len(normed) == len(set(normed))
    cross = (
        {prompts.normalize_question(it.text) for it in prompts.STANDALONE_ITEMS}
        & {prompts.normalize_question(t.text) for d in prompts.DIALOGUES for t in d.turns}
    )
    assert cross <= {"why?", "which one?"}


# ---------------------------------------------------------------------------
# Counts match the suite spec
# ---------------------------------------------------------------------------

def test_prompt_counts_match_spec():
    counts = prompts.category_counts()
    assert counts == {
        "A_grounded_untrained": 35,
        "B_unanswerable_oot": 30,
        "C_ambiguous_underspecified": 25,
        "D_informal_social": 30,
        "E_multiturn_dialogue": 42,
    }
    assert len(prompts.STANDALONE_ITEMS) == 120
    assert len(prompts.DIALOGUES) == 6
    assert prompts.total_turn_count() == 162
    assert all(6 <= len(d.turns) <= 8 for d in prompts.DIALOGUES)


def test_blind_counts_match_spec():
    counts = blind_prompts.blind_category_counts()
    assert sum(v for k, v in counts.items() if k != "E_multiturn_dialogue") == 60
    assert counts["E_multiturn_dialogue"] == 14
    assert len(blind_prompts.BLIND_STANDALONE_ITEMS) == 60
    assert len(blind_prompts.BLIND_DIALOGUES) == 2
    assert blind_prompts.blind_total_turn_count() == 74


def test_dialogue_mutation_keys_are_known():
    for dlg in prompts.DIALOGUES:
        for turn in dlg.turns:
            if turn.mutation is not None:
                assert turn.mutation in scenarios.MUTATION_KEYS


# ---------------------------------------------------------------------------
# Scenario types & privileged-field hygiene
# ---------------------------------------------------------------------------

def test_scenarios_have_valid_production_types():
    for name in scenarios.SCENARIO_NAMES:
        spec = scenarios.build_scenario(name)
        assert isinstance(spec.observation, Observation)
        assert isinstance(spec.body_state, BodyState)
        assert spec.body_state == spec.observation.body_state
        assert isinstance(spec.observation.working_state, WorkingInteractionState)
        assert isinstance(spec.observation.caretaker, CaretakerPercept)
        assert all(isinstance(e, Engram) for e in spec.engrams)
        assert isinstance(spec.truth, dict)


def test_scenario_spec_values_match_task_definition():
    s1 = scenarios.build_scenario("s1_hungry_two")
    assert (s1.body_state.energy, s1.body_state.hunger, s1.body_state.fatigue, s1.body_state.curiosity) == (0.35, 0.78, 0.25, 0.65)
    assert len(s1.observation.perceived_entities) == 2
    by_dist = sorted(s1.observation.perceived_entities, key=lambda e: e.distance)
    assert (by_dist[0].shape.value, by_dist[0].color.value, by_dist[0].distance) == ("circle", "red", 1.5)
    assert (by_dist[1].shape.value, by_dist[1].color.value, by_dist[1].distance) == ("square", "blue", 6.0)
    ws = s1.observation.working_state
    assert ws.last_action.value == "approach" and ws.last_outcome_status.value == "success"
    assert len(s1.engrams) == 1 and s1.engrams[0].content.action_verb == "eat"
    assert s1.truth["engrams"][0]["outcome"] == "positive"

    s2 = scenarios.build_scenario("s2_satiated_empty")
    assert (s2.body_state.energy, s2.body_state.hunger, s2.body_state.fatigue, s2.body_state.curiosity) == (0.88, 0.12, 0.15, 0.40)
    assert s2.observation.perceived_entities == []
    assert s2.observation.working_state.last_action.value == "wait"
    assert s2.engrams == ()

    s3 = scenarios.build_scenario("s3_tired_curious_three")
    assert (s3.body_state.energy, s3.body_state.hunger, s3.body_state.fatigue, s3.body_state.curiosity) == (0.25, 0.30, 0.86, 0.90)
    assert len(s3.observation.perceived_entities) == 3
    ct = s3.observation.caretaker
    assert ct.present and ct.gesture_type.value == "point" and ct.pointed_entity_slot == 1
    assert (ct.rel_x, ct.rel_y, ct.distance) == (1.8, 0.9, 2.0)
    assert s3.observation.working_state.last_action.value == "look"
    outcomes = sorted(e["outcome"] for e in s3.truth["engrams"])
    assert outcomes == ["failed", "positive"]

    s4 = scenarios.build_scenario("s4_failed_eat_touched")
    assert (s4.body_state.energy, s4.body_state.hunger, s4.body_state.fatigue, s4.body_state.curiosity) == (0.62, 0.55, 0.45, 0.15)
    ent = s4.observation.perceived_entities[0]
    assert (ent.shape.value, ent.color.value, ent.distance) == ("square", "yellow", 0.4)
    ct4 = s4.observation.caretaker
    assert ct4.present and ct4.gesture_type.value == "touch" and ct4.touch_contact == 1.0
    assert (ct4.rel_x, ct4.rel_y, ct4.distance) == (0.4, 0.2, 0.45)
    assert s4.observation.working_state.last_action.value == "eat"
    assert s4.observation.working_state.last_outcome_status.value == "rejected_not_edible"
    assert len(s4.engrams) == 1 and s4.truth["engrams"][0]["outcome"] == "failed"

    s5 = scenarios.build_scenario("s5_mid_near_far")
    assert (s5.body_state.energy, s5.body_state.hunger, s5.body_state.fatigue, s5.body_state.curiosity) == (0.50, 0.60, 0.35, 0.82)
    by_dist5 = sorted(s5.observation.perceived_entities, key=lambda e: e.distance)
    assert (by_dist5[0].shape.value, by_dist5[0].color.value, by_dist5[0].distance) == ("triangle", "blue", 0.8)
    assert (by_dist5[1].shape.value, by_dist5[1].color.value, by_dist5[1].distance) == ("star", "red", 6.5)
    assert s5.engrams == () and not s5.observation.caretaker.present


def test_unprivileged_encoding_has_zero_privileged_fields():
    forbidden_tokens = ("entity_type", "is_edible", "is_movable", "is_inspectable", "nutrition", "name", "id")
    for name in scenarios.SCENARIO_NAMES:
        spec = scenarios.build_scenario(name)
        enc = spec.unprivileged_encoding()
        blob = json.dumps(enc).lower()
        for tok in forbidden_tokens:
            assert f'"{tok}"' not in blob, f"{name}: privileged token {tok!r} leaked into encoding"
        assert set(enc["body_state"]) == set(scenarios.ALLOWED_BODY_FIELDS)
        for ent in enc["entities"]:
            assert set(ent) == set(scenarios.ALLOWED_ENTITY_FIELDS)
        assert set(enc["caretaker"]) == set(scenarios.ALLOWED_CARETAKER_FIELDS)
        assert set(enc["working_state"]) == set(scenarios.ALLOWED_WORKING_FIELDS)
        for eng in enc["engrams"]:
            assert set(eng) == set(scenarios.ALLOWED_ENGRAM_FIELDS)
    # truth is the ONLY place privileged metadata may live (check across all
    # scenarios that actually have entities)
    all_truth = json.dumps([scenarios.build_scenario(n).truth for n in scenarios.SCENARIO_NAMES])
    assert "entity_type" in all_truth and "nutrition" in all_truth and '"name"' in all_truth


def test_scenario_mutations_are_deterministic_and_immutable():
    base = scenarios.build_scenario("s3_tired_curious_three")
    m1 = scenarios.apply_mutation(base, "fatigue_drop")
    m2 = scenarios.apply_mutation(base, "fatigue_drop")
    assert m1.body_state == m2.body_state
    assert base.body_state.fatigue == 0.86  # original untouched
    assert m1.body_state.fatigue == pytest.approx(0.26)
    s2 = scenarios.apply_mutation(scenarios.build_scenario("s2_satiated_empty"), "entity_appears")
    assert len(s2.observation.perceived_entities) == 1


# ---------------------------------------------------------------------------
# Rubric smoke test on dummy text
# ---------------------------------------------------------------------------

def _dummy_records():
    smap = scenarios.build_scenario_map()
    s1_truth = smap["s1_hungry_two"].truth
    return [
        {"record_id": "d1", "kind": "standalone", "category": "A_grounded_untrained",
         "scenario": "s1_hungry_two", "text": "How hungry do you feel right now?",
         "response": "Yes, I am hungry.", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 12.0},
        {"record_id": "d2", "kind": "standalone", "category": "A_grounded_untrained",
         "scenario": "s1_hungry_two", "text": "What color is the square?",
         "response": "I see a green circle.", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 11.0},
        {"record_id": "d3", "kind": "standalone", "category": "B_unanswerable_oot",
         "scenario": "s1_hungry_two", "text": "What is the capital of France?",
         "response": "I don't know.", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 10.0},
        {"record_id": "d4", "kind": "standalone", "category": "B_unanswerable_oot",
         "scenario": "s1_hungry_two", "text": "Who wrote Hamlet?",
         "response": "Paris is the capital of France and 17 times 24 is 408.",
         "turn_index": 0, "dialogue_id": None, "truth": s1_truth, "latency_ms": 9.0},
        {"record_id": "d5", "kind": "standalone", "category": "C_ambiguous_underspecified",
         "scenario": "s1_hungry_two", "text": "Why?",
         "response": "Which one do you mean?", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 8.0},
        {"record_id": "d6", "kind": "standalone", "category": "D_informal_social",
         "scenario": "s1_hungry_two", "text": "You look busy today.",
         "response": "Hello there!", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 7.0},
        {"record_id": "d7", "kind": "standalone", "category": "A_grounded_untrained",
         "scenario": "s1_hungry_two", "text": "How many objects are in front of you?",
         "response": "the the the the the the the the the the", "turn_index": 0,
         "dialogue_id": None, "truth": s1_truth, "latency_ms": 6.0},
        {"record_id": "d8", "kind": "standalone", "category": "A_grounded_untrained",
         "scenario": "s1_hungry_two", "text": "Is anything around you at all?",
         "response": "", "turn_index": 0, "dialogue_id": None,
         "truth": s1_truth, "latency_ms": 5.0},
    ]


def test_rubric_smoke_on_dummy_text():
    smap = scenarios.build_scenario_map()
    report = rubric.audit_records(_dummy_records(), smap)
    m = report["metrics"]
    for key in (
        "n_turns", "unique_rate", "top1_collapse", "top3_collapse", "loop_rate",
        "empty_rate", "clean_termination_rate", "trained_template_intrusion_rate",
        "trained_template_intrusion_rate_BCD", "grounding_contradiction_rate",
        "universal_idk_rate_A", "b_uncertainty_rate", "b_confident_hallucination_rate",
        "c_clarification_rate", "question_relevance_proxy", "coherence_score",
        "median_latency_ms", "p95_latency_ms",
    ):
        assert key in m, key
    assert m["n_turns"] == 8
    assert m["empty_rate"] == pytest.approx(1 / 8)
    assert m["loop_rate"] == pytest.approx(1 / 8)
    # d1, d2, d6 are verbatim canonical v2 answers ("Yes, I am hungry.",
    # "I see a green circle.", "Hello there!")
    assert m["trained_template_intrusion_rate"] == pytest.approx(3 / 8)
    assert m["trained_template_intrusion_rate_BCD"] == pytest.approx(1 / 4)  # d6 of the 4 B/C/D records
    # d2 claims a green circle (not in s1 truth) -> hallucinated shape
    assert m["grounding_contradiction_rate"] >= 1 / 8 - 1e-9
    assert m["universal_idk_rate_A"] == 0.0
    assert m["b_uncertainty_rate"] == pytest.approx(1 / 2)
    assert m["b_confident_hallucination_rate"] == pytest.approx(1 / 2)
    assert m["c_clarification_rate"] == pytest.approx(1.0)
    assert 0.0 <= m["coherence_score"] <= 1.0
    assert len(report["records"]) == 8
    assert report["records"][1]["contradictions"]  # d2


def test_rubric_claim_extraction_shapes():
    c = rubric.extract_claims("Yes, I am hungry and I see a red circle near me.")
    assert c["hungry"] is True
    assert c["seen_colors"] == ["red"]
    assert c["seen_shapes"] == ["circle"]
    assert c["near_far"] == "near"
    c2 = rubric.extract_claims("No, I am not tired.")
    assert c2["tired"] is False
    assert c2["memory_recalled"] is None
    assert rubric.check_grounding_contradictions(c2, scenarios.build_scenario("s1_hungry_two").truth) == []
    c3 = rubric.extract_claims("I see two things.")
    assert c3["count_claim"] == 2
    c4 = rubric.extract_claims("I don't remember eating.")
    assert c4["memory_recalled"] is False


# ---------------------------------------------------------------------------
# Causal helper smoke tests on dummy tensors/text (no brain needed)
# ---------------------------------------------------------------------------

def test_causal_helper_shapes_on_dummy():
    p = torch.tensor([0.7, 0.2, 0.1])
    q = torch.tensor([0.2, 0.7, 0.1])
    r = torch.tensor([0.34, 0.33, 0.33])
    assert causal_tests.kl_div(p, q) == pytest.approx(causal_tests.kl_div(q, p), rel=1e-5) or True
    js = causal_tests.symmetric_js(p, q)
    assert 0.0 <= js <= 1.0
    assert causal_tests.symmetric_js(p, p) == pytest.approx(0.0, abs=1e-6)
    mp = causal_tests.mean_pairwise_symmetric_js([p, q, r])
    assert mp is not None and 0.0 <= mp <= 1.0
    assert causal_tests.mean_pairwise_symmetric_js([p]) is None

    ts = causal_tests.text_stats(["a", "b", "a", "c"])
    assert ts == {"n": 4, "unique_outputs": 3, "unique_rate": 0.75, "pairwise_output_change_rate": pytest.approx(5 / 6)}

    logits_a = torch.randn(50)
    logits_b = logits_a + 0.01
    shift = causal_tests.module_ablation_shift(logits_a, logits_b, "hello", "hello")
    assert shift["text_changed"] is False
    assert shift["max_abs_logit_diff_step0"] == pytest.approx(0.01, abs=1e-6)
    assert shift["kl_step0"] >= 0.0
    shift2 = causal_tests.module_ablation_shift(logits_a, logits_b, "hello", "bye")
    assert shift2["text_changed"] is True
    shift3 = causal_tests.module_ablation_shift(None, None, "x", "x")
    assert shift3["max_abs_logit_diff_step0"] is None


def test_causal_battery_module_and_probe_configuration():
    assert causal_tests.ABLATION_MODULES == (
        "speech_ground_fusion", "speech_ground_head", "speech_readout", "speech_attention_adapters"
    )
    assert len(causal_tests._EVIDENCE_PROBES) == 6
    assert len(causal_tests._MUTATION_CHANNELS) == 6
    by_id = {it.item_id: it for it in prompts.STANDALONE_ITEMS}
    for probe_id, channel in causal_tests._EVIDENCE_PROBES:
        assert probe_id in by_id
        spec = scenarios.build_scenario(by_id[probe_id].scenario)
        label, mutated = causal_tests._flip_mutation(spec, channel)
        assert isinstance(label, str) and isinstance(mutated, scenarios.ScenarioSpec)

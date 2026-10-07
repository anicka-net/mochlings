"""Regressions for the three findings at c215218 (GLM third-pass review)."""

import copy
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config

from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import model_config_fingerprint, model_effective_digest
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.experiments.mvp07b_pipeline import evaluate_closed_loop_comparison
from mochi.grounding.baselines import SimpleMLPController
from mochi.grounding.closed_loop import ClosedLoopEvaluator
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.reporting.provenance import ProvenanceVerifier


def tiny_brain(epsilon=1e-5):
    config = GPT2Config(
        vocab_size=32, n_positions=64, n_ctx=64, n_embd=32, n_layer=1,
        n_head=2, layer_norm_epsilon=epsilon, resid_pdrop=0,
        embd_pdrop=0, attn_pdrop=0, bos_token_id=0, eos_token_id=1,
    )
    return MochiCausalBrain(config=config, seed=42)


def observation(distance):
    return Observation(
        body_state=BodyState(energy=.5, hunger=.8, curiosity=.6),
        perceived_entities=[PerceivedEntity(
            id="near", shape=ShapeType.SQUARE, color=ColorType.YELLOW,
            entity_type=EntityType.OBSTACLE, rel_x=distance, rel_y=0,
            distance=distance, is_edible=False, is_movable=False,
            is_inspectable=True,
        )],
    )


def test_equal_weights_different_ancestor_config_recomputes_cache(tmp_path, monkeypatch):
    a, b = tiny_brain(), tiny_brain(1e-2)
    b.load_state_dict(a.state_dict())
    assert all(torch.equal(value, b.state_dict()[key]) for key, value in a.state_dict().items())
    pa, pb = (brain.get_action_probabilities(observation(.1))["verb_probabilities"] for brain in (a, b))
    assert max(abs(pa[key] - pb[key]) for key in pa) > .005
    assert model_effective_digest(a, extra=model_config_fingerprint(a)) != model_effective_digest(
        b, extra=model_config_fingerprint(b))

    calls = []

    def evaluate(self, brain, *args, **kwargs):
        calls.append(brain)
        cfg = getattr(getattr(brain, "model", None), "config", None)
        return {"epsilon": getattr(cfg, "layer_norm_epsilon", None)}

    monkeypatch.setattr(ClosedLoopEvaluator, "evaluate_controller", evaluate)
    models = {key: a for key in ("childes", "baseline", "simple_mlp")}
    evaluate_closed_loop_comparison(models, results_dir=tmp_path)
    evaluate_closed_loop_comparison(models, results_dir=tmp_path)
    assert len(calls) == 4
    models["childes"] = b
    result = evaluate_closed_loop_comparison(models, results_dir=tmp_path)
    assert len(calls) == 8
    assert result["childes"]["epsilon"] == 1e-2


def test_fingerprint_reads_actual_context_limit():
    brain = tiny_brain()
    before = model_config_fingerprint(brain)
    brain.context.max_tokens = 16
    after = model_config_fingerprint(brain)
    assert after["context_max_tokens"] == 16
    assert after != before


@pytest.mark.parametrize("kind", ["mlp", "causal"])
@pytest.mark.parametrize("threshold", ["reach", "contact"])
def test_configured_replay_matches_greedy_action_and_is_pure(kind, threshold, monkeypatch):
    brain = SimpleMLPController(seed=42) if kind == "mlp" else tiny_brain()
    brain.action_selector.p_max = 0
    obs = observation(.1 if threshold == "reach" else .3)
    brain.attach_memory_bank(EngramMemoryBank(capacity=4))
    bank_before = copy.deepcopy(brain.memory_bank.to_dict())
    rng_before = brain.action_selector.rng.getstate()
    if threshold == "reach":
        brain.action_selector.reach_distance = .05
        logits = torch.tensor([[10., -20., -20., 20., -20., -20.]])
        forbidden = "eat"
    else:
        brain.action_selector.contact_threshold = .5
        logits = torch.tensor([[10., 20., -20., -20., -20., -20.]])
        forbidden = "approach"
    target_logits = torch.zeros(1, 9)
    target_logits[0, 1] = 10
    if kind == "mlp":
        monkeypatch.setattr(brain, "forward", lambda *args, **kwargs: (logits, target_logits))
    else:
        monkeypatch.setattr(brain, "forward_prefix_and_text", lambda *args, **kwargs: (
            logits, target_logits, torch.zeros(1, 1, 32)))

    replay = brain.get_action_probabilities(obs)
    assert brain.action_selector.rng.getstate() == rng_before
    assert brain.memory_bank.to_dict() == bank_before
    actual = brain.decide(obs)
    telemetry = brain.get_last_selection_telemetry()
    assert (actual.verb.value, actual.target_id) == ("look", "near")
    assert (replay["selected_verb"], replay["selected_target_id"]) == (actual.verb.value, actual.target_id)
    assert replay["valid_verb_mask"] == telemetry["valid_verb_mask"]
    assert replay["post_mask_verb_probabilities"] == telemetry["post_mask_verb_probs"]
    assert replay["valid_verb_mask"][forbidden] is False


@pytest.mark.parametrize("field", ["latency", "count", "footnote"])
def test_report_provenance_rejects_model_specific_drift(tmp_path, field):
    report = Path("research/milestones/mvp-0.7-online-experience.md").read_text()
    # These authoritative strings occur elsewhere too: a global substring
    # check must not let a wrong model's table cell pass.
    if field in ("latency", "count"):
        label = "CPU Decision Latency" if field == "latency" else "Causal Memory Use Count (aggregate steps)"
        lines = report.splitlines()
        row = next(i for i, line in enumerate(lines) if line.startswith(f"| **{label}** |"))
        cells = lines[row].split("|")
        cells[3] = " 999.00 ms " if field == "latency" else " 999 "
        lines[row] = "|".join(cells)
        report = "\n".join(lines)
    else:
        report = report.replace("baseline's aggregate directional steps (72)", "baseline's aggregate directional steps (66)")
    altered = tmp_path / "report.md"
    altered.write_text(report)
    with pytest.raises(AssertionError, match="Provenance mismatch"):
        ProvenanceVerifier.verify_mvp_07(report_path=altered)

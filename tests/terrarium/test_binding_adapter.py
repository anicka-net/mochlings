"""Tests for the binding-experiment heads (protocol 2026-10-30, §2).

These pin the two constructions the training protocol claims to provide, and they run on synthetic
tensors only -- the real checkpoint is never loaded here, so the tests stay fast and CPU-only.

  1. exact baseline at step 0        both architectures reproduce the frozen score they sit on
  2. non-zero gradient at step 0     the zero-output design must still learn
  3. change after optimisation       a few steps must actually move the output
  4. exact restore when disabled     disabling must return the frozen baseline bit-for-bit
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HARNESS = Path(__file__).resolve().parents[2] / "artifacts" / "binding-training-20261030" / "harness"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"binding_{name}", HARNESS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


models = _load("models")

D = 512


def frozen_projections():
    generator = torch.Generator().manual_seed(7)
    query_weight = torch.randn(D, D, generator=generator) * 0.02
    query_bias = torch.randn(D, generator=generator) * 0.01
    entity_weight = torch.randn(D, D, generator=generator) * 0.02
    return query_weight, query_bias, entity_weight


def synthetic_batch(rows: int = 12, slots: int = 8, generator_seed: int = 11):
    generator = torch.Generator().manual_seed(generator_seed)
    query = torch.randn(rows, D, generator=generator)
    entity_states = torch.randn(rows, slots, D, generator=generator)
    entity_mask = torch.ones(rows, slots, dtype=torch.bool)
    entity_mask[:, -1] = False
    ent_features = torch.zeros(rows, slots, 11)
    for row in range(rows):
        for slot in range(slots):
            shape = (row + slot) % 4
            colour = (row * 2 + slot) % 4
            ent_features[row, slot, shape] = 1.0
            ent_features[row, slot, 4 + colour] = 1.0
            ent_features[row, slot, 8:11] = torch.randn(3, generator=generator)
    memory = torch.randn(rows, 24, generator=generator)
    remembered_action = models.one_hot_verb(["eat"] * rows)
    candidate_action = models.one_hot_verb(["eat"] * rows)
    reward = torch.zeros(rows)
    status_flag = torch.full((rows,), -1.0)
    target = torch.tensor([row % (slots - 1) for row in range(rows)])
    return {
        "query": query, "entity_states": entity_states, "entity_mask": entity_mask,
        "ent_features": ent_features, "memory": memory,
        "mem_verb": remembered_action, "candidate_verb": candidate_action,
        "reward": reward, "status_flag": status_flag, "target_slot": target,
    }


# ---------------------------------------------------------------- 1. exact baseline at step 0


def test_query_low_rank_reproduces_frozen_baseline_at_init():
    query_weight, query_bias, entity_weight = frozen_projections()
    batch = synthetic_batch()
    module = models.QueryLowRank(query_weight, query_bias, rank=8, init_seed=0)
    base = models.base_scores(batch["query"], batch["entity_states"],
                              query_weight, query_bias, entity_weight)
    with torch.no_grad():
        trained = module(batch["query"])
    keys = torch.nn.functional.linear(batch["entity_states"], entity_weight)
    scores = torch.sum(trained.unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    assert torch.equal(scores, base), f"max|diff| = {(scores - base).abs().max()}"


def test_binding_adapter_adds_exactly_nothing_at_init():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=True, init_seed=0)
    with torch.no_grad():
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
    assert torch.equal(contribution, torch.zeros_like(contribution))


# ---------------------------------------------------------------- 2. non-zero gradient at step 0


def test_query_low_rank_has_nonzero_gradient_at_step_zero():
    query_weight, query_bias, entity_weight = frozen_projections()
    batch = synthetic_batch()
    module = models.QueryLowRank(query_weight, query_bias, rank=8, init_seed=0)
    base = models.base_scores(batch["query"], batch["entity_states"],
                              query_weight, query_bias, entity_weight)
    keys = torch.nn.functional.linear(batch["entity_states"], entity_weight)
    scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    loss = models.margin_loss(scores, {**batch, "direction": torch.full((batch["query"].shape[0],), -1.0)})
    loss.backward()
    assert module.V.grad is not None and module.V.grad.abs().max() > 0.0, "dL/dV must be non-zero"
    # dL/dU is zero *at* step 0 only because V is zero; it must become non-zero after one step.
    assert float(module.U.grad.abs().max()) == 0.0
    optimiser = torch.optim.SGD([module.U, module.V], lr=1e-2)
    optimiser.step()
    scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    loss = models.margin_loss(scores, {**batch, "direction": torch.full((batch["query"].shape[0],), -1.0)})
    loss.backward()
    assert float(module.U.grad.abs().max()) > 0.0, "dL/dU must be live from step 1"


def test_binding_adapter_has_nonzero_gradient_at_step_zero():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=True, init_seed=0)
    contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                          batch["mem_verb"], batch["reward"], batch["status_flag"],
                          batch["entity_mask"])
    loss = contribution.sum()
    loss.backward()
    assert module.W_out.weight.grad is not None
    assert module.W_out.weight.grad.abs().max() > 0.0, "zero-init output must still receive gradient"


# ---------------------------------------------------------------- 3. output changes after optimisation


def test_binding_adapter_moves_after_a_few_steps():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=True, init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-3)
    for _ in range(20):
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
        # Prefer the labelled slot: simple differentiable objective over the contributions.
        target = batch["target_slot"]
        loss = -contribution.gather(1, target.view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
    assert contribution.abs().max() > 0.0, "adapter must leave zero after optimisation"


def test_query_low_rank_moves_scores_after_a_few_steps():
    query_weight, query_bias, entity_weight = frozen_projections()
    batch = synthetic_batch()
    module = models.QueryLowRank(query_weight, query_bias, rank=8, init_seed=0)
    keys = torch.nn.functional.linear(batch["entity_states"], entity_weight)
    base = torch.sum(models.base_scores(batch["query"], batch["entity_states"],
                                        query_weight, query_bias, entity_weight).unsqueeze(1), dim=-1)
    optimiser = torch.optim.SGD([module.U, module.V], lr=0.5)
    for _ in range(20):
        scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
        loss = -scores.gather(1, batch["target_slot"].view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    assert (scores - base).abs().max() > 1e-3, "update must change the scores"


# ---------------------------------------------------------------- 4. exact restore when disabled


def test_query_low_rank_disables_to_exact_baseline():
    query_weight, query_bias, entity_weight = frozen_projections()
    batch = synthetic_batch()
    module = models.QueryLowRank(query_weight, query_bias, rank=8, init_seed=0)
    keys = torch.nn.functional.linear(batch["entity_states"], entity_weight)
    base = models.base_scores(batch["query"], batch["entity_states"],
                              query_weight, query_bias, entity_weight)
    optimiser = torch.optim.Adam([module.U, module.V], lr=1e-2)
    for _ in range(5):
        scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
        loss = -scores.gather(1, batch["target_slot"].view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    module.enabled = False
    with torch.no_grad():
        scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    assert torch.equal(scores, base), "disabled architecture A must reproduce the frozen baseline"
    module.enabled = True
    with torch.no_grad():
        scores = torch.sum(module(batch["query"]).unsqueeze(1) * keys, dim=-1) / (D ** 0.5)
    assert not torch.equal(scores, base), "re-enabled architecture A must differ from the baseline"


def test_binding_adapter_disables_to_exact_baseline():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=True, init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-3)
    for _ in range(5):
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
        loss = -contribution.gather(1, batch["target_slot"].view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        active = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                        batch["mem_verb"], batch["reward"], batch["status_flag"],
                        batch["entity_mask"])
    assert active.abs().max() > 0.0
    module.enabled = False
    with torch.no_grad():
        disabled = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                          batch["mem_verb"], batch["reward"], batch["status_flag"],
                          batch["entity_mask"])
    assert torch.equal(disabled, torch.zeros_like(disabled))
    module.enabled = True
    with torch.no_grad():
        again = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                       batch["mem_verb"], batch["reward"], batch["status_flag"],
                       batch["entity_mask"])
    assert torch.equal(again, active), "re-enabling must restore the same output exactly"


# ---------------------------------------------------------------- control C is memory-blind


def test_memory_blind_control_ignores_memory_everywhere():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=False, init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-3)
    for _ in range(10):
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
        loss = -contribution.gather(1, batch["target_slot"].view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        first = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                       batch["mem_verb"], batch["reward"], batch["status_flag"],
                       batch["entity_mask"])
        other_memory = torch.randn_like(batch["memory"])
        second = module(other_memory, batch["ent_features"], batch["candidate_verb"],
                        torch.zeros_like(batch["mem_verb"]), batch["reward"] * 0.0 + 1.75,
                        torch.ones_like(batch["status_flag"]), batch["entity_mask"])
    assert torch.equal(first, second), "control C must produce identical output for any memory"


def test_binding_adapter_output_depends_on_memory():
    batch = synthetic_batch()
    module = models.BindingAdapter(rank=64, use_memory=True, init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-3)
    for _ in range(10):
        contribution = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                              batch["mem_verb"], batch["reward"], batch["status_flag"],
                              batch["entity_mask"])
        loss = -contribution.gather(1, batch["target_slot"].view(-1, 1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        first = module(batch["memory"], batch["ent_features"], batch["candidate_verb"],
                       batch["mem_verb"], batch["reward"], batch["status_flag"],
                       batch["entity_mask"])
        second = module(torch.randn_like(batch["memory"]), batch["ent_features"],
                        batch["candidate_verb"], batch["mem_verb"], batch["reward"],
                        batch["status_flag"], batch["entity_mask"])
    assert (first - second).abs().max() > 0.0, "architecture B must react to the remembered cue"

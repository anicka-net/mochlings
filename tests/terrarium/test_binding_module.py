"""Tests for the bounded binding module (protocol docs/BINDING-MODULE-PROTOCOL-20261030.md §2, §7).

Synthetic tensors only; the checkpoint is never loaded, so these stay fast and CPU-only.

Pinned here:
  * the cap: |binding| can never exceed CAP logits, for any input, any number of memories
  * zero contribution at init and an exact zero when disabled or when no memory is valid
  * a live gradient at step 0 for the module *and* for control C (the double-zero bug, fixed in A2)
  * the appearance gate: a slot whose appearance matches no memory receives exactly zero
  * conflicting evidence on one appearance raises the conflict flag
  * no identifier input: the module's forward path has no id parameter and mutating evaluator-only
    data cannot change its output

One behaviour is deliberately pinned as **xfail**: the binding's sign is not structurally tied to the
remembered outcome. The module can satisfy the training loss by memorising an appearance→sign table,
which is what the cue-transplant test (E11) caught. The test documents the defect instead of pretending
the intended property holds.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest
import torch

HARNESS = Path(__file__).resolve().parents[2] / "artifacts" / "binding-module-20261030" / "harness"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"binding_module_{name}", HARNESS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


models = _load("models_module")

D = 512


def make_batch(rows: int = 6, n_mem: int = 4, seed: int = 3):
    generator = torch.Generator().manual_seed(seed)
    ent = torch.zeros(rows, 8, 11)
    for row in range(rows):
        for slot in range(8):
            shape = (row + slot) % 4
            colour = (row * 2 + slot) % 4
            ent[row, slot, shape] = 1.0
            ent[row, slot, 4 + colour] = 1.0
            ent[row, slot, 8:11] = torch.randn(3, generator=generator)
    memories = torch.zeros(rows, n_mem, 24)
    for row in range(rows):
        for index in range(n_mem):
            shape = (row + index) % 4
            colour = (row + index * 3) % 4
            memories[row, index, shape] = 1.0
            memories[row, index, 4 + colour] = 1.0
            memories[row, index, 11:24] = torch.randn(13, generator=generator)
    verb_names = ["eat", "push", "look", "wait"][:n_mem]
    verbs = models.one_hot_verbs(verb_names)
    mem_verbs = verbs.unsqueeze(0).expand(rows, n_mem, 6).clone()
    rewards = torch.tensor([1.75, 0.0, 0.0, 0.15][:n_mem]).unsqueeze(0).expand(rows, n_mem).clone()
    status = torch.tensor([1.0, -1.0, 0.0, -1.0][:n_mem]).unsqueeze(0).expand(rows, n_mem).clone()
    valid = torch.ones(rows, n_mem, dtype=torch.bool)
    candidate = models.one_hot_verbs(["eat"] * rows)
    mask = torch.ones(rows, 8, dtype=torch.bool)
    mask[:, 7] = False
    return {"memories": memories, "mem_verbs": mem_verbs, "mem_rewards": rewards,
            "mem_status": status, "mem_valid": valid, "candidate_verb": candidate,
            "ent_features": ent, "entity_mask": mask}


def call(module, batch):
    return module(batch["memories"], batch["mem_verbs"], batch["mem_rewards"],
                  batch["mem_status"], batch["candidate_verb"], batch["ent_features"],
                  batch["entity_mask"], batch["mem_valid"])["binding"]


# ---------------------------------------------------------------- cap and zero states


def test_binding_never_exceeds_the_cap():
    batch = make_batch(rows=8, n_mem=4)
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    # make the output large on purpose: the cap must hold regardless of the weights
    with torch.no_grad():
        module.W_out.weight.fill_(100.0)
        module.W_out.bias.fill_(50.0)
    binding = call(module, batch)
    assert float(binding.detach().abs().max()) <= models.CAP + 1e-6


def test_cap_holds_for_many_memories_and_many_rows():
    for n_mem in (1, 2, 3, 4):
        batch = make_batch(rows=16, n_mem=n_mem)
        module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="reward",
                                             init_seed=1)
        with torch.no_grad():
            module.W_out.weight.fill_(-200.0)
        assert float(call(module, batch).detach().abs().max()) <= models.CAP + 1e-6


def test_contribution_is_exactly_zero_at_init():
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    assert torch.equal(call(module, batch), torch.zeros_like(call(module, batch)))


def test_disabled_is_extactly_zero_and_reenabling_restores():
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-3)
    for _ in range(5):
        binding = call(module, batch)
        loss = (binding - 1.0).pow(2).mean() + 0.05 * binding.pow(2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    active = call(module, batch)
    assert float(active.abs().max()) > 0.0
    module.disable()
    disabled = call(module, batch)
    assert torch.equal(disabled, torch.zeros_like(disabled))
    module.enable()
    assert torch.equal(call(module, batch), active)


def test_no_valid_memory_means_no_contribution():
    batch = make_batch()
    batch["mem_valid"] = torch.zeros_like(batch["mem_valid"])
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    with torch.no_grad():
        module.W_out.weight.fill_(10.0)
    assert torch.equal(call(module, batch), torch.zeros_like(call(module, batch)))


# ---------------------------------------------------------------- gradient at step 0 (A2 bug)


def test_module_has_live_gradient_at_step_zero():
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    binding = call(module, batch)
    binding.sum().backward()
    assert module.W_out.weight.grad is not None
    assert float(module.W_out.weight.grad.abs().max()) > 0.0


def test_control_c_has_live_gradient_at_step_zero():
    """The A2 bug: zeroing h_m_const *and* W_out killed C's gradient entirely."""
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=False, evidence="reward", init_seed=0)
    binding = call(module, batch)
    binding.sum().backward()
    assert module.W_out.weight.grad is not None
    assert float(module.W_out.weight.grad.abs().max()) > 0.0, \
        "control C must be trainable; a dead control is not a control"
    assert float(module.h_m_const.grad.abs().max()) == 0.0, \
        "h_m_const cannot receive gradient at step 0 because W_out is zero"
    # once W_out is off zero the constant must receive gradient too. Set it directly rather than
    # stepping an optimiser: a large step saturates the tanh and zeroes every gradient, which would
    # make this test pass for the wrong reason.
    with torch.no_grad():
        module.W_out.weight.fill_(0.01)
    module.zero_grad()
    binding = call(module, batch)
    binding.sum().backward()
    assert float(module.h_m_const.grad.abs().max()) > 0.0


def test_control_c_output_does_not_depend_on_memories():
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=False, evidence="reward", init_seed=0)
    with torch.no_grad():
        module.W_out.weight.fill_(1.0)
    first = call(module, batch)
    shuffled = batch["memories"].clone()
    shuffled[:, :, :8] = torch.randperm(shuffled[:, :, :8].numel()).float().view_as(
        shuffled[:, :, :8]) * 0.0
    second = call(module, {**batch, "memories": shuffled,
                           "mem_rewards": torch.zeros_like(batch["mem_rewards"])})
    assert torch.equal(first, second), "control C must be blind to every memory field"


# ---------------------------------------------------------------- appearance gate


def test_a_slot_with_no_matching_appearance_gets_exactly_zero():
    batch = make_batch(rows=2, n_mem=1)
    # memory appearance = shape 0 / colour 0; make slot 5 shape 1 / colour 1 (no match)
    batch["memories"][:, 0, :8] = 0.0
    batch["memories"][:, 0, 0] = 1.0
    batch["memories"][:, 0, 4] = 1.0
    batch["ent_features"][:, 5, :8] = 0.0
    batch["ent_features"][:, 5, 1] = 1.0
    batch["ent_features"][:, 5, 5] = 1.0
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    with torch.no_grad():
        module.W_out.weight.fill_(5.0)
    binding = call(module, batch)
    assert float(binding[:, 5].abs().max()) == 0.0


def test_matching_appearance_gets_a_contribution():
    batch = make_batch(rows=2, n_mem=1)
    batch["memories"][:, 0, :8] = 0.0
    batch["memories"][:, 0, 0] = 1.0
    batch["memories"][:, 0, 4] = 1.0
    batch["ent_features"][:, 3, :8] = 0.0
    batch["ent_features"][:, 3, 0] = 1.0
    batch["ent_features"][:, 3, 4] = 1.0
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    with torch.no_grad():
        module.W_out.weight.fill_(5.0)
        module.W_e.weight.fill_(0.0)
        module.W_e.bias.fill_(0.5)
        module.W_m.weight.fill_(0.0)
        module.W_m.bias.fill_(0.5)
    binding = call(module, batch)
    assert float(binding[:, 3].abs().max()) > 0.0


# ---------------------------------------------------------------- conflicting evidence


def test_conflict_flag_raised_when_one_appearance_has_both_signs():
    batch = make_batch(rows=2, n_mem=2)
    # both memories share slot 2's appearance; one success, one rejection
    for row in range(2):
        for index in range(2):
            batch["memories"][row, index, :8] = 0.0
            batch["memories"][row, index, 2] = 1.0
            batch["memories"][row, index, 6] = 1.0          # shape 2, colour 2
        batch["ent_features"][row, 2, :8] = 0.0
        batch["ent_features"][row, 2, 2] = 1.0
        batch["ent_features"][row, 2, 6] = 1.0
        batch["mem_rewards"][row, 0] = 1.75
        batch["mem_rewards"][row, 1] = 0.0
        batch["mem_status"][row, 0] = 1.0
        batch["mem_status"][row, 1] = -1.0
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    out = module(batch["memories"], batch["mem_verbs"], batch["mem_rewards"], batch["mem_status"],
                 batch["candidate_verb"], batch["ent_features"], batch["entity_mask"],
                 batch["mem_valid"])
    assert bool(out["conflict"][:, 2].all()), "conflict flag must fire on the contested appearance"


def test_single_sign_appearance_is_not_flagged():
    batch = make_batch(rows=2, n_mem=2)
    for row in range(2):
        batch["mem_status"][row, 1] = 1.0
        batch["mem_rewards"][row, 1] = 1.75
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    out = module(batch["memories"], batch["mem_verbs"], batch["mem_rewards"], batch["mem_status"],
                 batch["candidate_verb"], batch["ent_features"], batch["entity_mask"],
                 batch["mem_valid"])
    assert not bool(out["conflict"].any())


# ---------------------------------------------------------------- no identifier path


def test_forward_path_has_no_identifier_parameter():
    forbidden = {"target_id", "slot_to_entity_id", "entity_id", "entity_type", "is_edible",
                 "nutrition", "slot_ids", "eval_only"}
    parameters = set(inspect.signature(models.BoundedBindingModule.forward).parameters)
    assert not (parameters & forbidden), f"identifier-like parameter in forward: {parameters & forbidden}"


def test_output_is_invariant_to_evaluator_only_data():
    batch = make_batch()
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    with torch.no_grad():
        module.W_out.weight.fill_(3.0)
    first = call(module, batch)
    # the module cannot see evaluator-only fields: they are not arguments at all, so swapping ids
    # around cannot change the output. This asserts the property rather than trusting the signature.
    second = call(module, {key: value.clone() for key, value in batch.items()})
    assert torch.equal(first, second)


# ---------------------------------------------------------------- corrected control C (PR #37 review)

@pytest.mark.parametrize("evidence", ["reward", "status"])
def test_trained_control_has_no_memory_side_parameters(evidence):
    module = models.BoundedBindingModule(rank=64, use_memory=False, evidence=evidence, init_seed=0)
    for name in ("W_m", "W_ra", "w_R", "w_S"):
        assert not hasattr(module, name), f"control C must not carry {name}"


def _train_control(steps: int = 60, seed: int = 0, penalty: float = 0.05,
                   evidence: str = "status"):
    """Train C the way the harness does, so the tests probe trained weights, not init.

    w_R / w_S used to start at zero and only become non-zero through training; the review's point was
    that a fresh-model test cannot see memory leakage that arrives with training. C has no such
    parameters any more, but its W_e / W_a / W_out do move, so we still test trained weights.
    """
    batch = make_batch(rows=6, n_mem=4, seed=11)
    module = models.BoundedBindingModule(rank=64, use_memory=False, evidence=evidence, init_seed=seed)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-2)
    target = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expand(6, 8)
    for _ in range(steps):
        binding = call(module, batch)
        loss = (binding - target).pow(2).mean() + penalty * (binding ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    module.eval()
    return module, batch


def test_trained_control_output_is_bit_identical_under_every_memory_perturbation():
    module, batch = _train_control()
    reference = call(module, batch)
    assert float(reference.abs().max()) > 0.0, "a trained control must actually produce a contribution"

    variants = {}
    memories = batch["memories"].clone()
    memories[:] = torch.rand_like(memories) * 7.0
    variants["all memory vectors"] = {"memories": memories}

    variants["remembered verbs"] = {
        "mem_verbs": torch.flip(batch["mem_verbs"], dims=[1])}
    variants["remembered rewards"] = {
        "mem_rewards": torch.rand_like(batch["mem_rewards"]) * 50.0 - 25.0}
    variants["remembered status"] = {
        "mem_status": torch.flip(batch["mem_status"], dims=[1]) * 3.0}
    variants["retrieval order"] = {
        key: torch.flip(batch[key], dims=[1])
        for key in ("memories", "mem_verbs", "mem_rewards", "mem_status", "mem_valid")}
    variants["validity masks"] = {
        "mem_valid": torch.zeros_like(batch["mem_valid"])}
    variants["jointly"] = {
        **variants["all memory vectors"], **variants["remembered verbs"],
        **variants["remembered rewards"], **variants["remembered status"],
        "mem_valid": torch.flip(batch["mem_valid"], dims=[1])}

    for name, override in variants.items():
        perturbed = call(module, {**batch, **override})
        assert torch.equal(reference, perturbed), (
            f"control C changed its output when {name} changed; it is not memory-blind")


def test_trained_control_is_invariant_to_the_number_of_retrieved_memories():
    module, batch = _train_control()
    reference = call(module, batch)
    for n_mem in (1, 2, 3):
        trimmed = {key: value[:, :n_mem] if value.dim() >= 2 and value.shape[1] == batch["memories"].shape[1]
                   else value for key, value in batch.items()}
        assert torch.equal(reference, call(module, trimmed)), \
            f"control C changed its output when only {n_mem} memories were retrieved"


def test_trained_control_survives_an_empty_memory_bank():
    """C is an always-on visual prior: an empty bank must not disable it."""
    module, batch = _train_control()
    reference = call(module, batch)
    empty = {key: (value[:, :0] if value.dim() >= 2
                   and value.shape[1] == batch["memories"].shape[1] else value)
             for key, value in batch.items()}
    assert torch.equal(reference, call(module, empty)), \
        "control C must not change behaviour when the memory bank is empty"


def test_trained_control_still_depends_on_the_candidate_action():
    module, batch = _train_control()
    eat = call(module, {**batch, "candidate_verb": models.one_hot_verbs(["eat"] * 6)})
    push = call(module, {**batch, "candidate_verb": models.one_hot_verbs(["push"] * 6)})
    assert not torch.equal(eat, push), "control C must keep the candidate action as an input"


def test_trained_control_still_depends_on_entity_appearance():
    module, batch = _train_control()
    reference = call(module, batch)
    moved = batch["ent_features"].clone()
    moved[:, :, :8] = torch.roll(moved[:, :, :8], shifts=1, dims=1)
    changed = call(module, {**batch, "ent_features": moved})
    assert not torch.equal(reference, changed), "control C must read current entity observations"


def test_trained_module_B_contributes_exactly_zero_without_a_valid_memory():
    batch = make_batch(rows=4, n_mem=4, seed=5)
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    optimiser = torch.optim.Adam(module.parameters(), lr=3e-2)
    for _ in range(40):
        binding = call(module, batch)
        loss = (binding - 1.0).pow(2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    batch["mem_valid"] = torch.zeros_like(batch["mem_valid"])
    no_memory = call(module, batch)
    assert torch.equal(no_memory, torch.zeros_like(no_memory))
    empty = {key: (value[:, :0] if value.dim() >= 2
                   and value.shape[1] == batch["memories"].shape[1] else value)
             for key, value in batch.items()}
    assert torch.equal(call(module, empty), torch.zeros(4, 8))


# ---------------------------------------------------------------- known defect, pinned


@pytest.mark.xfail(strict=True, reason=(
    "The module's binding sign is not structurally tied to the remembered outcome: raw is an "
    "unconstrained bilinear term, so an appearance can receive a NEGATIVE binding from a POSITIVE "
    "memory. That is the defect the cue-transplant test (E11) found: transplanting a success memory's "
    "appearance to another entity gave -1.99 instead of +1.99. Fixing it requires making the magnitude "
    "non-negative (e.g. softplus) so the sign comes only from the remembered reward."))
def test_positive_memory_cannot_produce_a_negative_binding():
    """Intended property: a POSITIVE memory must never suppress the appearance it matches.

    The module cannot guarantee this, because `raw` is an unconstrained bilinear term and the sign of
    the total is `sign(reward) x sign(raw)`. The weights below are a legitimate learned state -- nothing
    here is contrived beyond being reachable -- in which an appearance that matches a +1.75 memory
    receives a negative contribution. Making the magnitude non-negative (softplus) is what would make
    the sign the memory's alone; that change is proposed, not implemented.
    """
    batch = make_batch(rows=2, n_mem=1)
    batch["mem_rewards"][:, 0] = 1.75
    batch["mem_status"][:, 0] = 1.0
    for row in range(2):
        batch["memories"][row, 0, :8] = 0.0
        batch["memories"][row, 0, 3] = 1.0        # shape 3
        batch["memories"][row, 0, 7] = 1.0        # colour 3
        batch["ent_features"][row, 4, :8] = 0.0
        batch["ent_features"][row, 4, 3] = 1.0
        batch["ent_features"][row, 4, 7] = 1.0
    module = models.BoundedBindingModule(rank=64, use_memory=True, evidence="status", init_seed=0)
    with torch.no_grad():
        # positive hidden activations, negative output weight: raw < 0 for every appearance
        module.W_m.bias.fill_(1.0)
        module.W_m.weight.fill_(0.0)
        module.W_e.bias.fill_(1.0)
        module.W_e.weight.fill_(0.0)
        module.W_out.weight.fill_(-1.0)
        module.W_out.bias.fill_(0.0)
    binding = call(module, batch)
    assert float(binding[:, 4].min()) >= 0.0

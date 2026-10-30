"""Trainable heads for the binding experiment (protocol 2026-10-30).

Three architectures, all operating on the frozen activations cached by build_cache.py:

  A  QueryLowRank      low-rank update to target_query_proj; everything else frozen
  B  BindingAdapter    additive bilinear cue/verb/outcome binding term on the target head
  C  memory-blind      the same adapter with every memory-derived input zeroed

Nothing here touches the checkpoint, the masks, the world or the verb head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 512
MEM_DIM = 24
ENT_DIM = 11
VERB_DIM = 6
VERB_NAMES = ("look", "approach", "retreat", "eat", "push", "wait")


class QueryLowRank(nn.Module):
    """Architecture A: q' = (W + U V^T) x + b, with W, b and the keys frozen.

    U is small random and V is exactly zero at initialisation, so U V^T = 0 and the frozen
    baseline is reproduced bit-for-bit at step 0. dL/dV is non-zero at step 0 (it is
    proportional to U^T); dL/dU is zero on step 0 only because V is zero, and becomes
    non-zero from step 1 onward -- the declared "zero output, live gradient" construction.
    """

    def __init__(self, base_weight: torch.Tensor, base_bias: torch.Tensor, rank: int = 8,
                 init_seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(init_seed)
        self.base_weight = base_weight.detach().clone()
        self.base_bias = base_bias.detach().clone()
        self.U = nn.Parameter(torch.randn(D_MODEL, rank, generator=generator) * 0.01)
        self.V = nn.Parameter(torch.zeros(D_MODEL, rank))
        self.enabled = True

    def effective_weight(self) -> torch.Tensor:
        if not self.enabled:
            return self.base_weight
        return self.base_weight + self.U @ self.V.T

    def forward(self, query_states: torch.Tensor) -> torch.Tensor:
        return F.linear(query_states, self.effective_weight(), self.base_bias)

    def delta_norm(self) -> float:
        effective = self.effective_weight()
        return float((effective - self.base_weight).norm())


class BindingAdapter(nn.Module):
    """Architecture B (and, with `use_memory=False`, the memory-blind control C).

        h_m = tanh(W_m m)      h_e = tanh(W_e e_i)
        h_act = W_a a + W_ra ra + w_R R + w_S S
        binding_i = W_out · ( h_m  ⊙  h_e  ⊙  (1 + h_act) )

    W_out is zero-initialised: the baseline pointer score is reproduced exactly at step 0,
    and dL/dW_out is non-zero immediately because h_m ⊙ h_e ⊙ (1 + h_act) is non-zero.
    """

    def __init__(self, rank: int = 64, use_memory: bool = True, init_seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(init_seed)
        self.use_memory = use_memory
        self.W_m = nn.Linear(MEM_DIM, rank)
        self.W_e = nn.Linear(ENT_DIM, rank)
        self.W_a = nn.Linear(VERB_DIM, rank, bias=False)
        self.W_ra = nn.Linear(VERB_DIM, rank, bias=False)
        self.w_R = nn.Parameter(torch.zeros(1))
        self.w_S = nn.Parameter(torch.zeros(1))
        self.W_out = nn.Linear(rank, 1)
        nn.init.zeros_(self.W_out.weight)
        nn.init.zeros_(self.W_out.bias)
        self.enabled = True

    def forward(self, memory: torch.Tensor, ent_features: torch.Tensor,
                candidate_action: torch.Tensor, remembered_action: torch.Tensor,
                reward: torch.Tensor, status_flag: torch.Tensor,
                entity_mask: torch.Tensor) -> torch.Tensor:
        """Return per-slot binding contributions [N, 8].

        All arguments are [N, ...]; `ent_features` is [N, 8, 11].
        """
        batch = ent_features.shape[0]
        slots = ent_features.shape[1]
        if not self.enabled:
            return torch.zeros(batch, slots)

        if not self.use_memory:
            # Control C: every memory-derived input is zeroed. The adapter can still see the
            # candidate's features and the candidate action, so whatever it learns is a
            # visual/positional prior, not episodic memory.
            memory = torch.zeros_like(memory)
            remembered_action = torch.zeros_like(remembered_action)
            reward = torch.zeros_like(reward)
            status_flag = torch.zeros_like(status_flag)

        h_m = torch.tanh(self.W_m(memory))                                  # [N, r]
        h_e = torch.tanh(self.W_e(ent_features))                            # [N, 8, r]
        h_act = (self.W_a(candidate_action) + self.W_ra(remembered_action)
                 + self.w_R * reward.view(-1, 1) + self.w_S * status_flag.view(-1, 1))  # [N, r]
        interaction = h_m.unsqueeze(1) * h_e * (1.0 + h_act.unsqueeze(1))   # [N, 8, r]
        out = self.W_out(interaction).squeeze(-1)                           # [N, 8]
        return out * entity_mask.float()

    def binding_norm(self) -> float:
        return float(self.W_out.weight.norm())


def one_hot_verb(names) -> torch.Tensor:
    out = torch.zeros(len(names), VERB_DIM)
    for row, name in enumerate(names):
        if name in VERB_NAMES:
            out[row, VERB_NAMES.index(name)] = 1.0
    return out


def base_scores(query_states: torch.Tensor, entity_states: torch.Tensor,
                query_weight: torch.Tensor, query_bias: torch.Tensor,
                entity_weight: torch.Tensor) -> torch.Tensor:
    """Frozen pointer score q·k_i/sqrt(d) without any trainable part."""
    q = F.linear(query_states, query_weight, query_bias).unsqueeze(1)       # [N, 1, d]
    k = F.linear(entity_states, entity_weight)                             # [N, 8, d]
    return torch.sum(q * k, dim=-1) / math.sqrt(D_MODEL)


def masked_softmax(scores: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
    masked = scores.masked_fill(~entity_mask, -1e9)
    return torch.softmax(masked, dim=-1)


def margin_loss(scores: torch.Tensor, batch: dict, margin: float = 0.5) -> torch.Tensor:
    """Pre-registered ranking loss: per example, against every competing live slot.

    `direction` is +1 when the matched slot should be preferred (a success memory) and -1 when it
    should be suppressed (a rejection). Uniform suppression does not reduce this loss, which is why
    architecture C's global shift scores badly on it -- and why a fixed "suppress everything" head
    cannot pass the specificity criteria.
    """
    mask = batch["entity_mask"]
    target = batch["target_slot"]
    direction = batch["direction"]
    losses = []
    for row in range(scores.shape[0]):
        matched = int(target[row])
        if not bool(mask[row, matched]):
            continue
        competing = [slot for slot in range(scores.shape[1])
                     if slot != matched and bool(mask[row, slot])]
        if not competing:
            continue
        diff = scores[row, matched] - scores[row, competing]
        losses.append(torch.nn.functional.softplus(margin - direction[row] * diff).mean())
    if not losses:
        return torch.zeros((), requires_grad=True)
    return torch.stack(losses).mean()

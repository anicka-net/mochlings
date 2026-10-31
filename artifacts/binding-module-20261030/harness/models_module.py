"""The bounded, research-only binding module (protocol 2026-10-30).

Two things distinguish it from the previous study's adapter:

  1. **No oracle selection.** A memory may only influence an entity whose *observable appearance*
     matches the memory's remembered cue (shape one-hot + colour one-hot, both already in the
     24-dim vector and in the encoder's slots). `target_id` never enters this file.
  2. **Bounded aggregation.** Per-memory influence is weighted, the sum is normalised by the number
     of competing memories, and the result is passed through a saturating tanh and a hard cap, so no
     single memory can drive the target decision to certainty.

Three constructions live here:
  BoundedBindingModule(use_memory=True,  evidence="reward")   primary: outcome sign from reward only
  BoundedBindingModule(use_memory=True,  evidence="status")   secondary: also reads the recorded status
  BoundedBindingModule(use_memory=False)                      control C: memory-blind visual prior

Architecture A from the previous study (a rank-8 update to the frozen pointer query) is included as
`LowRankQuery` so all three baselines train and evaluate on exactly the same rows and labels.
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

CAP = 2.0            # hard bound on |binding| in logits
TAU = 1.0            # tanh temperature inside the cap
ABSTAIN = 0.25       # |binding| below this on a conflicting appearance = abstention


class BoundedBindingModule(nn.Module):
    def __init__(self, rank: int = 64, use_memory: bool = True, evidence: str = "reward",
                 init_seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(init_seed)
        assert evidence in ("reward", "status")
        self.rank = rank
        self.use_memory = use_memory
        self.evidence = evidence
        self.W_m = nn.Linear(MEM_DIM, rank)
        self.W_e = nn.Linear(ENT_DIM, rank)
        self.W_a = nn.Linear(VERB_DIM, rank, bias=False)
        self.W_ra = nn.Linear(VERB_DIM, rank, bias=False)
        self.w_R = nn.Parameter(torch.zeros(1))
        self.w_S = nn.Parameter(torch.zeros(1))
        self.W_out = nn.Linear(rank, 1)
        nn.init.zeros_(self.W_out.weight)   # exact frozen baseline at step 0
        nn.init.zeros_(self.W_out.bias)
        # control C: a learned constant stands in for the memory factor, so C has the same capacity
        # to learn a visual prior while genuinely having no episodic input.
        # ones, not zeros: zeroing this *and* W_out would kill C's gradient at step 0 (the
        # double-zero error). W_out = 0 still makes the contribution exactly zero at init.
        self.h_m_const = nn.Parameter(torch.ones(rank))
        self.enabled = True

    # ------------------------------------------------------------------ appearance matching
    def appearance_match(self, memories: torch.Tensor, ent_features: torch.Tensor,
                         mem_valid: torch.Tensor) -> torch.Tensor:
        """[N, M, 8] graded observable match: ½·shape agreement + ½·colour agreement.

        Both sides are one-hots taken from the encoder's own slots and from the memory vector, so
        this uses only observable appearance. No ids, no types, no truth.
        """
        mem_cue = memories[..., :8]        # [N, M, 8]  shape4 + colour4
        ent_cue = ent_features[..., :8]    # [N, 8, 8]
        shape = torch.einsum("nmc,nic->nmi", mem_cue[..., :4], ent_cue[..., :4])
        colour = torch.einsum("nmc,nic->nmi", mem_cue[..., 4:8], ent_cue[..., 4:8])
        match = 0.5 * shape + 0.5 * colour
        return match * mem_valid.unsqueeze(-1).float()

    def outcome_sign(self, mem_rewards: torch.Tensor, mem_status: torch.Tensor) -> torch.Tensor:
        """[N, M] signed evidence. Rejections carry reward 0.0, so reward-only evidence cannot
        express suppression -- that is measured, not worked around."""
        if self.evidence == "reward":
            return (mem_rewards > 0.0).float()
        positive = (mem_status > 0.5).float()
        negative = (mem_status < -0.5).float()
        return positive - negative

    # ------------------------------------------------------------------ forward
    def forward(self, memories: torch.Tensor, mem_verbs: torch.Tensor, mem_rewards: torch.Tensor,
                mem_status: torch.Tensor, candidate_verb: torch.Tensor,
                ent_features: torch.Tensor, entity_mask: torch.Tensor,
                mem_valid: torch.Tensor) -> dict:
        # Accept both [N, 6] and [N, 1, 6] for the candidate action: a caller that passes a single
        # row must not silently get a [N, 1, M, r] interaction tensor.
        if candidate_verb.dim() == 3:
            candidate_verb = candidate_verb.squeeze(1)
        batch, n_mem, slots = ent_features.shape[0], memories.shape[1], ent_features.shape[1]
        zero = torch.zeros(batch, slots)
        if not self.enabled:
            return {"binding": zero, "per_memory": torch.zeros(batch, n_mem, slots),
                    "match": torch.zeros(batch, n_mem, slots),
                    "share": torch.zeros(batch, n_mem, slots),
                    "conflict": torch.zeros(batch, slots, dtype=torch.bool)}

        h_e = torch.tanh(self.W_e(ent_features))                       # [N, 8, r]
        h_act = (self.W_a(candidate_verb).unsqueeze(1)
                 + self.W_ra(mem_verbs)
                 + self.w_R * mem_rewards.unsqueeze(-1)
                 + self.w_S * mem_status.unsqueeze(-1))                # [N, M, r]

        if self.use_memory:
            h_m = torch.tanh(self.W_m(memories))                       # [N, M, r]
            match = self.appearance_match(memories, ent_features, mem_valid)
            sign = self.outcome_sign(mem_rewards, mem_status)
            # bounded per-memory weight: ≤ 1, shrinks as memories compete for the same appearance
            weight = match / (1.0 + match.sum(dim=1, keepdim=True))
        else:
            h_m = self.h_m_const.view(1, 1, self.rank).expand(batch, n_mem, self.rank)
            match = torch.ones(batch, n_mem, slots) * mem_valid.unsqueeze(-1).float()
            sign = torch.ones(batch, n_mem)
            weight = torch.full((batch, n_mem, slots), 1.0 / max(n_mem, 1))

        interaction = (h_m.unsqueeze(2) * h_e.unsqueeze(1)
                       * (1.0 + h_act.unsqueeze(2)))                   # [N, M, 8, r]
        raw = self.W_out(interaction).squeeze(-1)                      # [N, M, 8]
        signed = sign.unsqueeze(-1) * weight * raw
        total = signed.sum(dim=1)                                      # [N, 8]
        binding = CAP * torch.tanh(total / TAU)

        abs_signed = signed.abs()
        share = abs_signed / (abs_signed.sum(dim=1, keepdim=True) + 1e-9)
        # conflicting evidence on one appearance: at least one positive and one negative contributor
        strong = match > 0.5
        has_pos = ((sign > 0).unsqueeze(-1) & strong).any(dim=1)
        has_neg = ((sign < 0).unsqueeze(-1) & strong).any(dim=1)
        conflict = has_pos & has_neg
        return {"binding": binding * entity_mask.float(), "per_memory": signed,
                "match": match, "share": share, "conflict": conflict,
                "abstains": conflict & (binding.abs() < ABSTAIN)}

    def disable(self) -> None:
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True


class LowRankQuery(nn.Module):
    """Architecture A from the previous study: q' = (W + U V^T) x + b, keys frozen."""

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
        return self.base_weight if not self.enabled else self.base_weight + self.U @ self.V.T

    def forward(self, query_states: torch.Tensor) -> torch.Tensor:
        return F.linear(query_states, self.effective_weight(), self.base_bias)

    def disable(self) -> None:
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True


def one_hot_verbs(names) -> torch.Tensor:
    out = torch.zeros(len(names), VERB_DIM)
    for row, name in enumerate(names):
        if name in VERB_NAMES:
            out[row, VERB_NAMES.index(name)] = 1.0
    return out


def base_scores(query_states, entity_states, query_weight, query_bias, entity_weight):
    q = F.linear(query_states, query_weight, query_bias).unsqueeze(1)
    k = F.linear(entity_states, entity_weight)
    return torch.sum(q * k, dim=-1) / math.sqrt(D_MODEL)


def masked_softmax(scores, entity_mask):
    return torch.softmax(scores.masked_fill(~entity_mask, -1e9), dim=-1)


def pairwise_margin_loss(scores, labels, entity_mask, excluded=None, margin=0.5):
    """Rank slots by label with a margin; skip pairs where either side is excluded."""
    losses = []
    for row in range(scores.shape[0]):
        live = [slot for slot in range(scores.shape[1]) if bool(entity_mask[row, slot])]
        for high in live:
            for low in live:
                if labels[row, high] <= labels[row, low]:
                    continue
                if excluded is not None and (bool(excluded[row, high]) or bool(excluded[row, low])):
                    continue
                losses.append(F.softplus(margin - (scores[row, high] - scores[row, low])))
    if not losses:
        return torch.zeros((), requires_grad=True)
    return torch.stack(losses).mean()

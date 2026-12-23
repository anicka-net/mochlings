"""Shared model classes for AFFECT-1 V2 Task 1 / Task 3 training (CPU-only, offline).

Nothing under ``mochi/`` or ``terrarium/`` is modified; this module only defines
new ``nn.Module`` classes that stay drop-in compatible with the Phase D wiring
in ``experiments/affect_1/phase_d_experiment.py`` (``AffectController``,
``attach_affect_hooks``, ``armed_probs``):

- ``GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS))`` exposes
  ``.hidden``, ``.step_latent(h, u)``, ``.delta_q(h, q, body4, contact)`` and
  ``.val(h)`` with exactly the Phase D semantics.  Exact zero-state identity is
  guaranteed structurally: the ``proj`` readout is ``nn.Linear(latent_dim,
  d_model, bias=False)`` so ``proj(0) == 0`` bit-exactly, and
  ``delta_q(0, ...) = sigmoid(gate(...)) * proj(0) == 0.0`` exactly (0.0 times
  any finite gate is 0.0).  No bias-subtraction hack is needed.
- ``OutcomePredictor`` is the Task 3 pure outcome predictor:
  ``nn.GRUCell(7, 8)`` + heads for next-step reward ``r_{t+1}``, next-step
  relief ``(-d_hunger_{t+1}, d_energy_{t+1})``, next-step rejection logit, and
  discounted future return ``V_t``.  It consumes only the unprivileged 7-dim
  step vector ``u_t``; ZERO action/policy labels exist anywhere in it.

Both recurrent cores use the Phase D update convention
``h <- 0.92 * GRUCell(u, h)`` when ``u != 0`` else ``0.92 * h``, so latents are
comparable across models and the zero state is a fixed point.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mochi.actions import ActionVerb

VERBS: List[str] = [v.value for v in ActionVerb]  # look, approach, retreat, eat, push, wait
TRAIN_SEED = 77


def _step_latent(gru: nn.GRUCell, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Phase D workspace update: 0.92 * GRUCell(u, h) when u != 0 else 0.92 * h."""
    nonzero = (u.abs().sum(dim=1, keepdim=True) > 0)
    h_new = gru(u, h)
    return torch.where(nonzero, 0.92 * h_new, 0.92 * h)


class GRUAffectWorkspace(nn.Module):
    """V2 affect workspace compatible with Phase D ``AffectController`` hooks.

    ``delta_q`` is injected as ``q + delta_q`` into the ``verb_head`` input by
    the scoped ``forward_pre_hook`` from ``phase_d_experiment.attach_affect_hooks``;
    at ``h == 0`` it is exactly ``0.0`` because ``proj`` has ``bias=False``.
    """

    def __init__(self, input_dim: int = 7, latent_dim: int = 8,
                 n_verbs: int = len(VERBS), d_model: int = 512, seed: int = TRAIN_SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.hidden = latent_dim          # AffectController reads module.hidden
        self.n_verbs = n_verbs
        self.d_model = d_model
        self.gru = nn.GRUCell(input_dim, latent_dim)
        for p in self.gru.parameters():
            nn.init.normal_(p, std=0.1)
        self.gate = nn.Linear(latent_dim + 5, 1)
        self.proj = nn.Linear(latent_dim, d_model, bias=False)  # bias=False: proj(0) == 0 exactly
        self.val_head = nn.Linear(latent_dim, 1)
        for m in (self.gate, self.val_head):
            for p in m.parameters():
                nn.init.normal_(p, std=0.1) if p.dim() >= 2 else nn.init.zeros_(p)
        nn.init.normal_(self.proj.weight, std=0.05)

    def step_latent(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return _step_latent(self.gru, h, u)

    def delta_q(self, h: torch.Tensor, q: torch.Tensor, body4: torch.Tensor,
                contact: torch.Tensor) -> torch.Tensor:
        if contact.dim() == 1:
            contact = contact.unsqueeze(1)
        x = torch.cat([h, body4, contact], dim=1)          # [B, latent+5]
        g = torch.sigmoid(self.gate(x))                    # [B, 1]
        return g * self.proj(h)                            # [B, d_model]; exactly 0 at h == 0

    def delta_logits(self, h: torch.Tensor, q: torch.Tensor, body4: torch.Tensor,
                     contact: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Verb-space logit delta ``delta_q @ W.T`` ([B, n_verbs])."""
        return self.delta_q(h, q, body4, contact) @ W.T

    def val(self, h: torch.Tensor) -> torch.Tensor:
        return self.val_head(h)                            # [B, 1]


class OutcomePredictor(nn.Module):
    """Task 3 pure outcome prediction: ``nn.GRUCell(7, 8)`` + outcome heads ONLY.

    Heads (all from ``h_t`` which encodes only ``u_{<=t}``):
      - ``r_next``:      predicted next-step reward r_{t+1}
      - ``relief_next``: predicted next-step relief (-d_hunger_{t+1}, d_energy_{t+1})
      - ``rej_next``:    predicted next-step rejection logit (sigmoid -> probability)
      - ``V``:           predicted discounted future return V_t (gamma=0.85, RAW scale)

    No action/policy label is ever consumed: training targets are environment
    outcomes only (reward / body deltas / rejection status), read from the
    unprivileged audit stream.
    """

    def __init__(self, input_dim: int = 7, latent_dim: int = 8, seed: int = TRAIN_SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.hidden = latent_dim
        self.gru = nn.GRUCell(input_dim, latent_dim)
        for p in self.gru.parameters():
            nn.init.normal_(p, std=0.1)
        self.r_head = nn.Linear(latent_dim, 1)
        self.relief_head = nn.Linear(latent_dim, 2)
        self.rej_head = nn.Linear(latent_dim, 1)
        self.v_head = nn.Linear(latent_dim, 1)
        for m in (self.r_head, self.relief_head, self.rej_head, self.v_head):
            nn.init.normal_(m.weight, std=0.1)
            nn.init.zeros_(m.bias)

    def step_latent(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return _step_latent(self.gru, h, u)

    def heads(self, h: torch.Tensor) -> dict:
        return {
            "r_next": self.r_head(h),                    # [B, 1]
            "relief_next": self.relief_head(h),          # [B, 2] = (-d_hunger, d_energy)
            "rej_next_logit": self.rej_head(h),          # [B, 1]
            "V": self.v_head(h),                         # [B, 1]
        }


def unroll_u(module, u_seq: torch.Tensor) -> torch.Tensor:
    """Unroll a single stream u_seq [T, input_dim] from h=0 -> latents [T, hidden]."""
    h = torch.zeros(1, module.hidden)
    lats = []
    for t in range(u_seq.shape[0]):
        h = module.step_latent(h, u_seq[t:t + 1])
        lats.append(h)
    return torch.cat(lats, dim=0)


def unroll_u_batch(module, u_batch: torch.Tensor) -> torch.Tensor:
    """Unroll batched streams u_batch [B, T, input_dim] from h=0 -> [B, T, hidden]."""
    B, T, _ = u_batch.shape
    h = torch.zeros(B, module.hidden)
    lats = []
    for t in range(T):
        h = module.step_latent(h, u_batch[:, t, :])
        lats.append(h)
    return torch.stack(lats, dim=1)

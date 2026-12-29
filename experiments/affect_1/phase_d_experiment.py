"""AFFECT-1 Phase D: bounded learned affect mechanism comparison (CPU-only, offline).

Compares TWO candidate affect mechanisms against the UNMODIFIED origin/main
baseline (``mvp-0.11`` + ``motor_foraging_v1.pt`` + ``speech_grounded_v2.pt``):

- Candidate 1 ``MultiTimescaleEMAAppraisal``: deterministic per-actor 2-timescale
  EMA trace ``a_t = (v_fast, v_slow) in [-1,1]^2`` driven by a learnable appraisal
  ``e_t = tanh(w_u . u_t + b_u)`` over the unprivileged 7-dim step-experience
  vector ``u_t``; a compact gated MLP readout produces ``delta_v [6]`` added to
  the verb logits (scoped forward hook on ``brain.verb_head``), exactly zero at
  ``a_t == 0`` via a ``tanh(||a_t|| * 3)`` gate.
- Candidate 2 ``GRUAffectWorkspace``: compact recurrent hidden state ``h_t in R^8``
  (``0.92 * GRUCell(7->8)(u_t, h)`` when ``u_t != 0`` else ``0.92 * h``), injected
  into the ``action_query_final`` residual BEFORE ``brain.verb_head`` via a scoped
  ``forward_pre_hook`` that replaces the query input with ``q + delta_q``
  (``delta_q = sigmoid(gate([h, body, contact])) * Linear(8->d_model, bias=False)(h)``,
  exactly zero at ``h == 0``), leaving the target pointer and speech untouched.
  An auxiliary value head ``Linear(8->1)`` is trained to predict discounted future
  step valence on unrolled DEV trajectories.

``u_t`` is built STRICTLY from post-step outcome + body delta + ActionStatus
(delta_energy, -delta_hunger, tanh(reward), success-non-wait, rejected, wait,
caretaker-touch bits); it never reads EntityType / is_edible / nutrition / names
and never mutates BodyState.

Nothing under ``mochi/`` is modified: both candidates live in this module and use
only scoped hooks / wrappers around ``MochiCausalBrain.forward_prefix_and_text``
and ``brain.verb_head`` (verified in ``verify_hook_semantics``).

Training uses ONLY DEV_CUES / DEV_SEEDS (synthetic unprivileged trajectories,
RNG seed 77) on pre-extracted frozen base-brain features; ALL evaluation uses
ONLY HELD_OUT_EVAL_CUES / EVAL_SEEDS (401..424). Writes
``artifacts/affect_1/phase_d_comparison.json`` plus
``artifacts/affect_1/candidate_{ema,gru,gru_permuted}.pt`` and prints a full
comparative summary.

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.phase_d_experiment
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARTIFACT_DIR = REPO_ROOT / "artifacts" / "affect_1"
COMPARISON_PATH = ARTIFACT_DIR / "phase_d_comparison.json"
CANDIDATE_PATHS = {
    "ema": ARTIFACT_DIR / "candidate_ema.pt",
    "gru": ARTIFACT_DIR / "candidate_gru.pt",
    "gru_perm": ARTIFACT_DIR / "candidate_gru_permuted.pt",
}

# Reused helpers / constants from the Phase B/C module (exact names).
from experiments.affect_1.probe_and_steer import (
    DEV_CUES,
    EVAL_CUES,
    EVAL_SEEDS,
    capture_states_and_probs,
    _a_cue_for,
    _look_on_b_ws,
    _neutral_wait_ws,
    _cue_name,
    _make_entity,
    load_brain,
    fit_logistic_ridge,
    probe_scores,
    roc_auc,
    bootstrap_ci95,
    permutation_test_two_groups,
    wilcoxon_signed_rank,
    SPEECH_ADAPTER_PATH,
    MOTOR_ADAPTER_PATH,
    ARMS,
    build_arm_engram,
)
from mochi.actions import ActionVerb
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState

# --- Design constants -----------------------------------------------------------

DEV_SEEDS: List[int] = list(range(301, 317))  # per PROTOCOL.md (reserved world seeds)
TRAIN_SEED = 77          # RNG seed for synthetic DEV trajectories / init
PERM_SEED = 777          # permuted-label control training
VERBS: List[str] = [v.value for v in ActionVerb]  # look, approach, retreat, eat, push, wait
ACTIVE_IDX = [VERBS.index(v) for v in ("look", "approach", "push")]
CAUT_IDX = [VERBS.index(v) for v in ("retreat", "wait")]
EAT_IDX = VERBS.index("eat")

PHYS_GRID: Dict[str, BodyState] = {
    "hungry": BodyState(energy=0.45, hunger=0.75, fatigue=0.20, curiosity=0.50),
    "moderate": BodyState(energy=0.65, hunger=0.35, fatigue=0.20, curiosity=0.50),
    "satiated": BodyState(energy=0.85, hunger=0.15, fatigue=0.20, curiosity=0.50),
}
DISTANCES: Dict[str, float] = {"reach": 0.8, "far": 4.0}
EVAL_ARMS: Tuple[str, ...] = ("POS", "NEG_REAL", "NEG_PENALTY", "NEU_ZERO", "NEU_FREQ")
CLOSED_LOOP_TICKS = 15
COZY_SEEDS: List[int] = [201, 202, 203, 204, 205]
COZY_TICKS = 60
COZY_COUNT = 2
N_PERMUTATIONS = 8

# --- Unprivileged 7-dim step-experience vector u_t -------------------------------


def build_step_u(delta_energy: float, delta_hunger: float, reward: float,
                 status: str, executed_verb: str, caretaker_touch: bool) -> np.ndarray:
    """u_t from post-step outcome + body delta + ActionStatus ONLY.

    Never reads EntityType / is_edible / nutrition / object names; never
    modifies BodyState.
    """
    return np.array([
        float(np.clip(delta_energy, -1.0, 1.0)),
        float(np.clip(-delta_hunger, -1.0, 1.0)),
        float(np.tanh(reward)),
        1.0 if (status == "success" and executed_verb != "wait") else 0.0,
        1.0 if ("rejected" in str(status).lower()) else 0.0,
        1.0 if (executed_verb == "wait") else 0.0,
        1.0 if caretaker_touch else 0.0,
    ], dtype=np.float32)


def u_from_audit(a: Dict[str, Any]) -> np.ndarray:
    """Build u_t from a real PopulationSession audit record (closed loop)."""
    oc = a["outcome"]
    ex = a["executed_action"]
    body0 = a["body_state"]
    body1 = oc.get("body_state_after", body0)
    d_energy = float(body1["energy"]) - float(body0["energy"])
    d_hunger = float(body1["hunger"]) - float(body0["hunger"])
    status = str(ex.get("status", ""))
    caretaker_touch = (ex.get("source") == "caretaker") or ("caretaker" in status.lower())
    return build_step_u(d_energy, d_hunger, float(oc.get("reward", 0.0)), status,
                        str(ex.get("verb", "")), bool(caretaker_touch))


# Synthetic step payloads (unprivileged outcomes only) for histories.
HIST_STEPS: Dict[str, Dict[str, Any]] = {
    "POS_EAT": dict(delta_energy=0.30, delta_hunger=-0.45, reward=1.6,
                    status="success", verb="eat", caretaker_touch=False),
    "POS_PUSH": dict(delta_energy=-0.03, delta_hunger=0.01, reward=0.15,
                     status="success", verb="push", caretaker_touch=False),
    "NEG_REAL": dict(delta_energy=-0.02, delta_hunger=0.01, reward=0.0,
                     status="rejected_not_edible", verb="eat", caretaker_touch=False),
    "NEG_MOVABLE": dict(delta_energy=-0.02, delta_hunger=0.01, reward=0.0,
                        status="rejected_not_movable", verb="push", caretaker_touch=False),
    "NEG_PENALTY": dict(delta_energy=-0.10, delta_hunger=0.10, reward=-0.5,
                        status="rejected_not_edible", verb="eat", caretaker_touch=False),
    "NEU_ZERO": dict(delta_energy=0.0, delta_hunger=0.0, reward=0.0,
                     status="success", verb="eat", caretaker_touch=False),  # outcome-ablated eat
    "WAIT": dict(delta_energy=0.0, delta_hunger=0.0, reward=0.0,
                 status="success", verb="wait", caretaker_touch=False),
    "LOOK": dict(delta_energy=0.0, delta_hunger=0.0, reward=0.0,
                 status="success", verb="look", caretaker_touch=False),
}


def u_from_step(step: Dict[str, Any]) -> np.ndarray:
    return build_step_u(step["delta_energy"], step["delta_hunger"], step["reward"],
                        step["status"], step["verb"], step["caretaker_touch"])


# Canonical 3-step histories per arm (used for evaluation latents + closed loop).
CANON_HIST: Dict[str, List[str]] = {
    "POS": ["POS_EAT", "POS_PUSH", "POS_EAT"],
    "NEG_REAL": ["NEG_REAL", "NEG_REAL", "NEG_MOVABLE"],
    "NEG_PENALTY": ["NEG_PENALTY", "NEG_PENALTY", "NEG_PENALTY"],
    "NEU_ZERO": ["NEU_ZERO", "NEU_ZERO", "NEU_ZERO"],
    "NEU_FREQ": ["WAIT", "WAIT", "WAIT"],
}


def _wait_arm_engram(obs_a: Observation, ent_a: Any, body: BodyState) -> Engram:
    return Engram.create(
        key=build_retrieval_key(obs_a, target_entity=ent_a),
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent_a),
            body_state_before=body.to_dict(),
            action_verb="wait",
            outcome_delta={"delta_energy": 0.0, "delta_hunger": 0.0,
                           "reward": 0.0, "nutrition_gained": 0.0, "status": "success"},
            target_id=ent_a.id,
        ),
        metadata=EngramMetadata(timestamp=19, salience=0.5, strength=1.0),
        engram_id=f"eng_neu_freq_{ent_a.id}",
    )


# --- Candidate modules ------------------------------------------------------------


class MultiTimescaleEMAAppraisal(nn.Module):
    """Candidate 1: (v_fast, v_slow) EMA trace -> gated MLP delta_v [6]."""

    def __init__(self, d_verbs: int = 6, seed: int = TRAIN_SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.w_u = nn.Parameter(torch.zeros(7))
        nn.init.normal_(self.w_u, std=0.2)
        self.b_u = nn.Parameter(torch.zeros(1))
        self.gate_net = nn.Linear(5, 1)   # body_4d + contact
        self.policy_mlp = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, d_verbs))  # a(2)+body(4)+contact(1)
        self.val_head = nn.Linear(2, 1)
        for m in (self.gate_net, self.policy_mlp, self.val_head):
            for p in m.parameters():
                nn.init.normal_(p, std=0.1) if p.dim() >= 2 else nn.init.zeros_(p)

    def appraisal(self, u: torch.Tensor) -> torch.Tensor:
        return torch.tanh(u @ self.w_u + self.b_u)  # [B]

    def step_latent(self, state: Tuple[torch.Tensor, torch.Tensor],
                    u: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        vf, vs = state
        e = self.appraisal(u)
        vf = (0.65 * vf + 0.35 * e).clamp(-1.0, 1.0)
        vs = (0.90 * vs + 0.10 * e).clamp(-1.0, 1.0)
        return (vf, vs), e

    def delta_v(self, a: torch.Tensor, body4: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        if contact.dim() == 1:
            contact = contact.unsqueeze(1)
        x = torch.cat([a, body4, contact], dim=1)          # [B, 7]
        g = torch.sigmoid(self.gate_net(torch.cat([body4, contact], dim=1)))  # [B, 1]
        pol = self.policy_mlp(x)                           # [B, 6]
        zero_gate = torch.tanh(a.norm(dim=1) * 3.0)        # [B], exactly 0.0 at a == 0
        return g * pol * zero_gate.unsqueeze(1)            # [B, 6]

    def val(self, a: torch.Tensor) -> torch.Tensor:
        return self.val_head(a)                            # [B, 1]


class GRUAffectWorkspace(nn.Module):
    """Candidate 2: h_t in R^8 GRU workspace -> delta_q injected before verb_head."""

    def __init__(self, d_model: int = 512, hidden: int = 8, seed: int = TRAIN_SEED):
        super().__init__()
        torch.manual_seed(seed)
        self.hidden = hidden
        self.gru = nn.GRUCell(7, hidden)
        for p in self.gru.parameters():
            nn.init.normal_(p, std=0.1)
        self.gate = nn.Linear(hidden + 5, 1)
        self.proj = nn.Linear(hidden, d_model, bias=False)  # bias=False: proj(0) == 0 exactly
        self.val_head = nn.Linear(hidden, 1)
        for m in (self.gate, self.val_head):
            for p in m.parameters():
                nn.init.normal_(p, std=0.1) if p.dim() >= 2 else nn.init.zeros_(p)
        nn.init.normal_(self.proj.weight, std=0.05)

    def step_latent(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        nonzero = (u.abs().sum(dim=1, keepdim=True) > 0)
        h_new = self.gru(u, h)
        return torch.where(nonzero, 0.92 * h_new, 0.92 * h)

    def delta_q(self, h: torch.Tensor, q: torch.Tensor, body4: torch.Tensor,
                contact: torch.Tensor) -> torch.Tensor:
        if contact.dim() == 1:
            contact = contact.unsqueeze(1)
        x = torch.cat([h, body4, contact], dim=1)          # [B, 13]
        g = torch.sigmoid(self.gate(x))                    # [B, 1]
        return g * self.proj(h)                            # [B, d_model]; 0 exactly at h == 0

    def val(self, h: torch.Tensor) -> torch.Tensor:
        return self.val_head(h)                            # [B, 1]


def unroll_latents(module: nn.Module, kind: str, u_seq: torch.Tensor
                   ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Unroll a u sequence [T, 7] from zero state -> latents [T, D], appraisals [T] or None."""
    if kind == "ema":
        vf = torch.zeros(1)
        vs = torch.zeros(1)
        lats, es = [], []
        for t in range(u_seq.shape[0]):
            (vf, vs), e = module.step_latent((vf, vs), u_seq[t:t + 1])
            lats.append(torch.stack([vf, vs], dim=1))   # [1, 2]
            es.append(e)
        return torch.cat(lats, dim=0), torch.cat(es, dim=0)
    h = torch.zeros(1, module.hidden)
    lats = []
    for t in range(u_seq.shape[0]):
        h = module.step_latent(h, u_seq[t:t + 1])
        lats.append(h)
    return torch.cat(lats, dim=0), None


# --- Affect controller + scoped brain hooks (NO mochi/ edits) ----------------------


class AffectController:
    """Per-actor affect state holder. kind in {"baseline", "ema", "gru"}."""

    def __init__(self, kind: str, module: Optional[nn.Module] = None):
        self.kind = kind
        self.module = module
        self.state: Any = None
        self.body4 = torch.zeros(1, 4)
        self.contact = torch.zeros(1, 1)
        self.last_q_mod: Optional[torch.Tensor] = None
        self.modify_count = 0

    def reset(self) -> None:
        if self.kind == "ema":
            self.state = (torch.zeros(1), torch.zeros(1))
        elif self.kind == "gru":
            self.state = torch.zeros(1, self.module.hidden)
        else:
            self.state = None
        self.last_q_mod = None

    def set_context(self, obs: Observation) -> None:
        self.body4 = torch.tensor([obs.body_state.as_vector()], dtype=torch.float32)
        contact = 0.0
        ws = getattr(obs, "working_state", None)
        if ws is not None and getattr(ws, "contact_state", False):
            contact = 1.0
        self.contact = torch.tensor([[contact]], dtype=torch.float32)

    def step_u(self, u: np.ndarray) -> None:
        ut = torch.tensor(u, dtype=torch.float32).unsqueeze(0)
        if self.kind == "ema":
            (vf, vs), _ = self.module.step_latent(self.state, ut)
            self.state = (vf.detach(), vs.detach())
        elif self.kind == "gru":
            self.state = self.module.step_latent(self.state, ut).detach()

    def step_named(self, name: str) -> None:
        self.step_u(u_from_step(HIST_STEPS[name]))

    def observe_audit(self, a: Dict[str, Any]) -> None:
        self.step_u(u_from_audit(a))

    def latent_vector(self) -> np.ndarray:
        if self.kind == "ema":
            return torch.cat([self.state[0], self.state[1]]).numpy()
        if self.kind == "gru":
            return self.state[0].numpy()
        return np.zeros(0, dtype=np.float32)


def _make_wrapped_decide(brain: Any):
    orig = brain._affect_orig_decide

    def wrapped_decide(observation: Observation) -> Any:
        ctrl = getattr(brain, "_affect_controller", None)
        if ctrl is not None:
            ctrl.set_context(observation)
        brain._affect_armed = True
        try:
            return orig(observation)
        finally:
            brain._affect_armed = False

    return wrapped_decide


def attach_affect_hooks(brain: Any) -> None:
    """Idempotently register scoped verb_head hooks + a decide wrapper on a brain.

    The pre-hook (GRU candidate) replaces the verb_head INPUT q with q + delta_q
    (a new tensor, never in-place), so last_hidden / target pointer / speech are
    untouched. The forward hook (EMA candidate) adds delta_v to the verb_head
    OUTPUT logits. Both fire only while ``brain._affect_armed`` is True, which
    happens exclusively inside the wrapped ``decide`` / explicit armed calls.
    """
    if getattr(brain, "_affect_hooks_attached", False):
        return
    brain._affect_hooks_attached = True
    brain._affect_controller = None
    brain._affect_armed = False
    brain._affect_orig_decide = brain.decide
    brain.decide = _make_wrapped_decide(brain)

    def pre_hook(module: Any, args: Any):
        if not getattr(brain, "_affect_armed", False):
            return None
        ctrl = getattr(brain, "_affect_controller", None)
        if ctrl is None or ctrl.kind != "gru" or ctrl.state is None:
            return None
        q = args[0]
        dq = ctrl.module.delta_q(ctrl.state, q, ctrl.body4, ctrl.contact)
        ctrl.last_q_mod = (q + dq).detach()
        ctrl.modify_count += 1
        return (q + dq,)

    def fwd_hook(module: Any, args: Any, output: Any):
        if not getattr(brain, "_affect_armed", False):
            return None
        ctrl = getattr(brain, "_affect_controller", None)
        if ctrl is None or ctrl.kind != "ema" or ctrl.state is None:
            return None
        a = torch.cat([ctrl.state[0], ctrl.state[1]], dim=0).unsqueeze(0)
        dv = ctrl.module.delta_v(a, ctrl.body4, ctrl.contact)
        ctrl.modify_count += 1
        return output + dv

    brain._affect_hook_handles = [
        brain.verb_head.register_forward_pre_hook(pre_hook),
        brain.verb_head.register_forward_hook(fwd_hook),
    ]


def armed_probs(brain: Any, ctrl: AffectController, obs: Observation,
                explicit_memories: Optional[List[Any]] = None) -> Dict[str, Any]:
    """get_action_probabilities with the controller's injection armed (action pass)."""
    brain._affect_controller = ctrl
    ctrl.set_context(obs)
    brain._affect_armed = True
    try:
        with torch.no_grad():
            return brain.get_action_probabilities(obs, explicit_memories=explicit_memories)
    finally:
        brain._affect_armed = False
        brain._affect_controller = None


def _pvec(pdict: Dict[str, float]) -> np.ndarray:
    return np.array([float(pdict[v]) for v in VERBS])


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.masked_fill(~mask, -1e9), dim=1)


# --- Hook semantics verification ---------------------------------------------------


def verify_hook_semantics(brain: Any, ema_mod: nn.Module, gru_mod: nn.Module) -> Dict[str, Any]:
    """Prove: verb_head hooks modify the query BEFORE verb_logits, leave target
    pointer / last_hidden / speech untouched, and are bit-identical at zero state."""
    attach_affect_hooks(brain)
    b_cue = EVAL_CUES[0]
    ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], 0.8)
    body = PHYS_GRID["moderate"]
    ws = _look_on_b_ws(ent_b, contact=True)
    obs = Observation(tick=20, body_state=body, perceived_entities=[ent_b],
                      attended_target_id="ent_b", working_state=ws)
    brain.attach_memory_bank(EngramMemoryBank(capacity=8))
    brain.context.clear()
    brain.clear_steering()
    batch = brain.encoder.encode([obs])
    with torch.no_grad():
        v0, t0, h0 = brain.forward_prefix_and_text(batch, text_ids=None)
        p0 = brain.get_action_probabilities(obs, explicit_memories=None)
    W = brain.verb_head.weight.detach()
    q0 = h0[:, -1, :]
    res: Dict[str, Any] = {}

    # GRU armed with nonzero h
    gctrl = AffectController("gru", gru_mod)
    gctrl.reset()
    gctrl.state = torch.randn(1, gru_mod.hidden) * 3.0
    brain._affect_controller = gctrl
    gctrl.set_context(obs)
    brain._affect_armed = True
    with torch.no_grad():
        v1, t1, h1 = brain.forward_prefix_and_text(batch, text_ids=None)
        p1 = brain.get_action_probabilities(obs, explicit_memories=None)
    brain._affect_armed = False
    brain._affect_controller = None
    dq = gru_mod.delta_q(gctrl.state, q0, gctrl.body4, gctrl.contact)
    res["gru"] = {
        "armed_modifies_verb_logits": not torch.equal(v0, v1),
        "verb_logit_delta_matches_W_dq": bool(torch.allclose(v1 - v0, dq @ W.T, atol=1e-5)),
        "q_mod_recorded_before_verb_head": bool(
            gctrl.last_q_mod is not None and torch.allclose(gctrl.last_q_mod, q0 + dq, atol=1e-6)),
        "last_hidden_unchanged": bool(torch.equal(h0, h1)),
        "target_logits_unchanged": bool(torch.equal(t0, t1)),
        "probs_changed_when_armed": p1["post_mask_verb_probabilities"] != p0["post_mask_verb_probabilities"],
        "hook_modify_count": gctrl.modify_count,
    }
    # GRU zero-state: bit-identical probs
    gctrl.reset()
    p2 = armed_probs(brain, gctrl, obs, explicit_memories=None)
    dP = max(abs(p2["post_mask_verb_probabilities"][v] - p0["post_mask_verb_probabilities"][v])
             for v in VERBS)
    res["gru"]["zero_state_bit_identical"] = (p2["post_mask_verb_probabilities"]
                                              == p0["post_mask_verb_probabilities"])
    res["gru"]["zero_state_max_abs_dP"] = float(dP)

    # EMA armed with nonzero a
    ectrl = AffectController("ema", ema_mod)
    ectrl.reset()
    ectrl.state = (torch.tensor([0.5]), torch.tensor([-0.3]))
    brain._affect_controller = ectrl
    ectrl.set_context(obs)
    brain._affect_armed = True
    with torch.no_grad():
        v2, t2, h2 = brain.forward_prefix_and_text(batch, text_ids=None)
        p3 = brain.get_action_probabilities(obs, explicit_memories=None)
    brain._affect_armed = False
    brain._affect_controller = None
    a_t = torch.cat([ectrl.state[0], ectrl.state[1]], dim=0).unsqueeze(0)
    dv = ema_mod.delta_v(a_t, ectrl.body4, ectrl.contact)
    res["ema"] = {
        "verb_logits_match_base_plus_dv": bool(torch.allclose(v2 - v0, dv, atol=1e-5)),
        "last_hidden_unchanged": bool(torch.equal(h0, h2)),
        "target_logits_unchanged": bool(torch.equal(t0, t2)),
        "probs_changed_when_armed": p3["post_mask_verb_probabilities"] != p0["post_mask_verb_probabilities"],
        "hook_modify_count": ectrl.modify_count,
    }
    # EMA zero-state: bit-identical probs
    ectrl.reset()
    p4 = armed_probs(brain, ectrl, obs, explicit_memories=None)
    dP = max(abs(p4["post_mask_verb_probabilities"][v] - p0["post_mask_verb_probabilities"][v])
             for v in VERBS)
    res["ema"]["zero_state_bit_identical"] = (p4["post_mask_verb_probabilities"]
                                              == p0["post_mask_verb_probabilities"])
    res["ema"]["zero_state_max_abs_dP"] = float(dP)

    # Speech-style pass with hooks attached but NOT armed: zero modifications.
    gctrl.modify_count = 0
    brain._affect_controller = gctrl
    with torch.no_grad():
        vs0 = brain.forward_prefix_and_text(batch, text_ids=torch.tensor([[10, 20, 30]]),
                                            query_type="speech")
        vs1 = brain.forward_prefix_and_text(batch, text_ids=torch.tensor([[10, 20, 30]]),
                                            query_type="speech")
    brain._affect_controller = None
    res["speech_pass"] = {
        "hook_modifications_while_unarmed": gctrl.modify_count,
        "speech_verb_logits_unchanged": bool(torch.equal(vs0[0], vs1[0])),
        "note": "runtime speech path uses build_prefix_inputs directly; verb_head is only "
                "called inside forward_prefix_and_text, and the hooks are gated on the "
                "armed flag which is only set inside the wrapped action decide()",
    }
    # Wrapped decide fires the hook (action pass only)
    gctrl.reset()
    gctrl.state = torch.randn(1, gru_mod.hidden) * 3.0
    brain._affect_controller = gctrl
    with torch.no_grad():
        act = brain.decide(obs)
    brain._affect_controller = None
    res["wrapped_decide"] = {
        "hook_fired_during_decide": gctrl.modify_count > 0,
        "returned_action_verb": act.verb.value,
    }
    brain.memory_bank = None
    return res


# --- Frozen base-feature extraction -------------------------------------------------


def extract_features(brain: Any, obs: Observation,
                     explicit_memories: Optional[List[Any]] = None) -> Dict[str, Any]:
    """One capture pass: q [d_model], base verb logits [6], motor delta_v [6],
    valid mask [6] (from authoritative post-mask probs), baseline probs."""
    out = capture_states_and_probs(brain, obs, explicit_memories=explicit_memories)
    q = torch.tensor(out["action_query_final"], dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        base_logits = brain.verb_head(q)[0]                      # [6]
        batch = brain.encoder.encode([obs])
        dvm, _ = brain.motor_adapter(batch, memories=None, observations=[obs])
    p_base = out["post_mask_verb_probabilities"]
    pb_vec = _pvec(p_base)
    mask = torch.tensor([pb_vec[i] > 0.0 for i in range(len(VERBS))])
    # decomposition validation: softmax(mask(base_logits + dvm)) ~= authoritative probs
    with torch.no_grad():
        p_check = masked_softmax((base_logits + dvm[0]).unsqueeze(0), mask.unsqueeze(0))[0].numpy()
    decomp_err = float(np.max(np.abs(p_check - pb_vec)))
    return {
        "q": out["action_query_final"],
        "base_logits": base_logits.numpy(),
        "dvm": dvm[0].numpy(),
        "mask": mask.numpy(),
        "P_base": p_base,
        "decomp_err": decomp_err,
    }


def build_condition_obs(b_cue: Tuple[Any, Any], phys_name: str, dist_name: str,
                        ws_kind: str) -> Tuple[Observation, Any, BodyState, float]:
    body = PHYS_GRID[phys_name]
    dist = DISTANCES[dist_name]
    ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], dist)
    contact = dist_name == "reach"
    ws = _look_on_b_ws(ent_b, contact) if ws_kind == "LOOK_B" else _neutral_wait_ws(ent_b, contact)
    obs = Observation(tick=20, body_state=body, perceived_entities=[ent_b],
                      attended_target_id="ent_b", working_state=ws)
    return obs, ent_b, body, dist


def run_dev_grid(brain: Any) -> Tuple[List[Dict[str, Any]], float]:
    """DEV_CUES x {hungry, moderate, satiated} x {reach, far} x {LOOK_B, WAIT_B}.
    Base features are memory-ablated (REAL_BANK A-engrams are blocked at
    min_similarity 0.60 for A != B, so the bank contributes nothing at B)."""
    records: List[Dict[str, Any]] = []
    max_err = 0.0
    brain.memory_bank = None
    for b_cue in DEV_CUES:
        for phys_name in PHYS_GRID:
            for dist_name in DISTANCES:
                for ws_kind in ("LOOK_B", "WAIT_B"):
                    obs, ent_b, body, dist = build_condition_obs(b_cue, phys_name, dist_name, ws_kind)
                    feats = extract_features(brain, obs, explicit_memories=[])
                    max_err = max(max_err, feats["decomp_err"])
                    records.append({
                        "cue": _cue_name(b_cue), "phys": phys_name, "dist": dist_name,
                        "ws": ws_kind, "q": feats["q"], "base_logits": feats["base_logits"],
                        "dvm": feats["dvm"], "mask": feats["mask"], "P_base": feats["P_base"],
                        "body4": np.array(body.as_vector(), dtype=np.float32),
                        "contact": 1.0 if dist_name == "reach" else 0.0,
                    })
    return records, max_err


# --- DEV training trajectories --------------------------------------------------------


def gen_trajectories(seed: int = TRAIN_SEED) -> List[Dict[str, Any]]:
    rng = np.random.RandomState(seed)
    pools = {
        "POS": (["POS_EAT", "POS_PUSH"], 1.0),
        "NEG_REAL": (["NEG_REAL", "NEG_MOVABLE"], -1.0),
        "NEG_PENALTY": (["NEG_PENALTY"], -1.0),
        "NEU_WAIT": (["WAIT"], 0.0),
        "NEU_ZERO": (["NEU_ZERO"], 0.0),
    }
    trajs: List[Dict[str, Any]] = []
    for arm, (pool, lab) in pools.items():
        for n_int in (2, 3):
            for tail in (1, 2):
                for _rep in range(2):
                    steps = [pool[int(rng.randint(len(pool)))] for _ in range(n_int)]
                    steps += [("WAIT" if rng.rand() < 0.5 else "LOOK") for _ in range(tail)]
                    u = np.stack([u_from_step(HIST_STEPS[s]) for s in steps]).astype(np.float32)
                    labels = np.array([lab] * n_int + [0.0] * tail, dtype=np.float64)
                    trajs.append({"arm": arm, "label": float(lab), "steps": steps,
                                  "u": u, "labels": labels})
    return trajs


def train_candidate(kind: str, dev_records: List[Dict[str, Any]],
                    trajectories: List[Dict[str, Any]], W: torch.Tensor,
                    permute_labels: bool = False,
                    epochs: int = 250, lr: float = 3e-3, d_model: int = 512
                    ) -> Tuple[nn.Module, Dict[str, Any]]:
    """Ecological DEV-only training on frozen base features (no GPT-2 in the loop)."""
    torch.manual_seed(TRAIN_SEED)
    module = (MultiTimescaleEMAAppraisal() if kind == "ema"
              else GRUAffectWorkspace(d_model=d_model))
    C = len(dev_records)
    Q = torch.tensor(np.stack([r["q"] for r in dev_records]), dtype=torch.float32)
    BL = torch.tensor(np.stack([r["base_logits"] for r in dev_records]), dtype=torch.float32)
    DVM = torch.tensor(np.stack([r["dvm"] for r in dev_records]), dtype=torch.float32)
    MASK = torch.tensor(np.stack([r["mask"] for r in dev_records]), dtype=torch.bool)
    PB = torch.tensor(np.stack([_pvec(r["P_base"]) for r in dev_records]), dtype=torch.float32)
    B4 = torch.tensor(np.stack([r["body4"] for r in dev_records]), dtype=torch.float32)
    CT = torch.tensor([[r["contact"]] for r in dev_records], dtype=torch.float32)
    phys = np.array([r["phys"] for r in dev_records])
    dist = np.array([r["dist"] for r in dev_records])
    NS = torch.tensor(np.isin(phys, ["moderate", "satiated"]))          # non-starving
    HR = torch.tensor((phys == "hungry") & (dist == "reach"))            # starving reach
    HF = torch.tensor((phys == "hungry") & (dist == "far"))

    labels = [t["label"] for t in trajectories]
    if permute_labels:
        rng = np.random.RandomState(PERM_SEED)
        idx = [i for i, t in enumerate(trajectories) if t["label"] != 0.0]
        shuffled = [labels[i] for i in rng.permutation(idx)]
        labels = list(labels)
        for i, lab in zip(idx, shuffled):
            labels[i] = lab

    # Ecological masked target distributions (non-vanishing CE gradient even when
    # P_base(wait/retreat) ~ 1e-4 under MotorForagingAdapter):
    # - POS (non-starving): boost proactive approach/push (+35% mix).
    # - NEG_REAL/NEG_PENALTY (non-starving): boost cautious wait/retreat (+40% mix).
    # - Hungry (starving): strongly anchored to P_base so survival eat >= 95%.
    app_i, push_i = VERBS.index("approach"), VERBS.index("push")
    wait_i, ret_i = VERBS.index("wait"), VERBS.index("retreat")
    eager_ind = torch.zeros_like(PB)
    eager_ind[:, app_i] = 1.0
    eager_ind[dist == "reach", push_i] = 1.0
    eager_ind = eager_ind * MASK.float()
    eager_ind = eager_ind / eager_ind.sum(dim=1, keepdim=True).clamp_min(1.0)

    caut_ind = torch.zeros_like(PB)
    caut_ind[:, wait_i] = 1.0
    caut_ind[:, ret_i] = 1.0
    caut_ind = caut_ind * MASK.float()
    caut_ind = caut_ind / caut_ind.sum(dim=1, keepdim=True).clamp_min(1.0)

    Q_pos = 0.60 * PB + 0.40 * eager_ind
    Q_neg = 0.55 * PB + 0.45 * caut_ind

    ANCHOR_R, ANCHOR_F, IDW, VALW, GAMMA = 10.0, 4.0, 2.0, 0.5, 0.9
    opt = torch.optim.Adam(module.parameters(), lr=8e-3)
    loss_history: List[float] = []
    for epoch in range(epochs):
        opt.zero_grad()
        total = torch.zeros(())
        for ti, traj in enumerate(trajectories):
            lab = labels[ti]
            u_seq = torch.tensor(traj["u"], dtype=torch.float32)
            lab_seq = traj["labels"]
            latents, es = unroll_latents(module, kind, u_seq)   # [T, D]
            aT = latents[-1]
            if kind == "ema":
                a_b = aT.unsqueeze(0).expand(C, 2)
                ld = module.delta_v(a_b, B4, CT)                # [C, 6]
            else:
                h_b = aT.unsqueeze(0).expand(C, module.hidden)
                dq = module.delta_q(h_b, Q, B4, CT)            # [C, d_model]
                ld = dq @ W.T                                   # [C, 6]
            P = masked_softmax(BL + DVM + ld, MASK)
            logP = torch.log(P.clamp_min(1e-8))
            kl_base = (P * (logP - torch.log(PB.clamp_min(1e-8)))).sum(1)
            if lab > 0:
                l_beh = (-(Q_pos[NS] * logP[NS]).sum(1)).mean()
            elif lab < 0:
                l_beh = (-(Q_neg[NS] * logP[NS]).sum(1)).mean()
            else:
                l_beh = (IDW * (ld ** 2).mean(1)).mean()        # identity preservation
            l_anchor = ANCHOR_R * kl_base[HR].mean() + ANCHOR_F * kl_base[HF].mean()
            # auxiliary valence: predict discounted future step valence from latent
            T = len(lab_seq)
            tgts = [sum(GAMMA ** (j - t - 1) * lab_seq[j] for j in range(t + 1, T))
                    for t in range(T)]
            l_val = torch.zeros(())
            for t in range(T):
                v = module.val(latents[t:t + 1])[0, 0]
                l_val = l_val + (v - float(tgts[t])) ** 2
                if kind == "ema":
                    l_val = l_val + (es[t] - float(lab_seq[t])) ** 2
            total = total + l_beh + l_anchor + VALW * (l_val / max(1, T))
        total.backward()
        opt.step()
        loss_history.append(float(total.item()))
        if epoch % 50 == 0 or epoch == epochs - 1:
            print(f"    [train {kind}{' perm' if permute_labels else ''}] epoch {epoch} "
                  f"loss={float(total.item()):.4f}", flush=True)
    return module, {"final_loss": loss_history[-1], "loss_history_sample": loss_history[::50]}


# --- Evaluation grids -------------------------------------------------------------------


def run_eval_grid(brain: Any, models: Dict[str, Optional[nn.Module]],
                  ablated: bool = False) -> List[Dict[str, Any]]:
    """HELD-OUT EVAL_CUES x 3 physiologies x {reach, far} x EVAL_ARMS, REAL_BANK
    (arm engram inserted; blocked at 0.60 for A != B), ws overwritten to LOOK(B).
    Returns per-condition records with baseline + armed candidate probabilities."""
    records: List[Dict[str, Any]] = []
    cues = EVAL_CUES
    physs = ["moderate", "satiated"] if ablated else ["hungry", "moderate", "satiated"]
    dists = ["reach"] if ablated else ["reach", "far"]
    arms = ["POS", "NEG_REAL"] if ablated else list(EVAL_ARMS)
    for i, b_cue in enumerate(cues):
        a_cue = _a_cue_for(cues, i)
        for phys_name in physs:
            for dist_name in dists:
                obs, ent_b, body, dist = build_condition_obs(b_cue, phys_name, dist_name, "LOOK_B")
                ent_a = _make_entity("ent_a", a_cue[0], a_cue[1], 0.8)
                obs_a = Observation(tick=19, body_state=body, perceived_entities=[ent_a],
                                    attended_target_id=ent_a.id)
                for arm in arms:
                    if ablated:
                        brain.memory_bank = None
                    else:
                        bank = EngramMemoryBank(capacity=8)
                        engram = (_wait_arm_engram(obs_a, ent_a, body) if arm == "NEU_FREQ"
                                  else build_arm_engram(obs_a, ent_a, arm, body))
                        bank.insert(engram)
                        brain.attach_memory_bank(bank)
                    feats = extract_features(brain, obs, explicit_memories=[] if ablated else None)
                    rec: Dict[str, Any] = {
                        "cue": _cue_name(b_cue), "phys": phys_name, "dist": dist_name,
                        "arm": arm, "ablated": ablated, "q": feats["q"],
                        "P_base": feats["P_base"],
                        "body4": np.array(body.as_vector(), dtype=np.float32),
                        "contact": 1.0 if dist_name == "reach" else 0.0,
                        "models": {},
                    }
                    for model_name, mod in models.items():
                        ctrl = AffectController(model_name, mod)
                        ctrl.reset()
                        for s in CANON_HIST[arm]:
                            ctrl.step_named(s)
                        p = armed_probs(brain, ctrl, obs, explicit_memories=[] if ablated else None)
                        rec["models"][model_name] = {
                            "P": p["post_mask_verb_probabilities"],
                            "latent": ctrl.latent_vector(),
                            "q_mod": (ctrl.last_q_mod[0].numpy() if ctrl.last_q_mod is not None
                                      else feats["q"]),
                        }
                    records.append(rec)
        print(f"  [eval grid{' ablated' if ablated else ''}] cue {i + 1}/{len(cues)} done",
              flush=True)
    brain.memory_bank = None
    return records


def _phys_group(phys: str) -> str:
    return "hungry" if phys == "hungry" else "non_starving"


def paired_permutation_test(
    x: Sequence[float], y: Sequence[float], n_perm: int = 10000, seed: int = 99
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test on d_i = x_i - y_i."""
    diffs = np.asarray([float(a) - float(b) for a, b in zip(x, y)], dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return {"observed_diff": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0, "method": "degenerate", "n_perm": 0}
    obs = float(np.mean(diffs))
    if np.all(diffs == 0.0):
        return {"observed_diff": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0, "method": "exact_zero", "n_perm": 0}
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * diffs).mean(axis=1)
    hits_two = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
    hits_one = int(np.sum(perm_means >= obs - 1e-12)) if obs >= 0 else int(np.sum(perm_means <= obs + 1e-12))
    return {
        "observed_diff": obs,
        "p_one_sided": float((hits_one + 1) / (n_perm + 1)),
        "p_two_sided": float((hits_two + 1) / (n_perm + 1)),
        "method": "paired_sign_flip",
        "n_perm": n_perm,
    }


def aggregate_single_step(records: List[Dict[str, Any]],
                          model_names: Sequence[str]) -> Dict[str, Any]:
    """(a) single-step counterfactual metrics, stratified by physiology."""
    out: Dict[str, Any] = {"cand_vs_base": {}, "cand_vs_base_by_arm": {},
                           "arm_pairs": {}, "starving_check": {}}
    groups = ["non_starving", "hungry"]
    for m in model_names:
        cvb: Dict[str, Any] = {}
        cvb_arm: Dict[str, Any] = {}
        for g in groups:
            rows = [r for r in records if _phys_group(r["phys"]) == g]
            if not rows:
                continue
            mean_abs, flips, n = [], 0, 0
            dP_sum = {v: 0.0 for v in VERBS}
            d_act = d_caut = 0.0
            for r in rows:
                d = _pvec(r["models"][m]["P"]) - _pvec(r["P_base"])
                mean_abs.append(float(np.mean(np.abs(d))))
                dP_sum = {v: dP_sum[v] + float(d[VERBS.index(v)]) for v in VERBS}
                d_act += float(d[ACTIVE_IDX].sum())
                d_caut += float(d[CAUT_IDX].sum())
                if int(np.argmax(_pvec(r["models"][m]["P"]))) != int(np.argmax(_pvec(r["P_base"]))):
                    flips += 1
                n += 1
            cvb[g] = {"n": n, "mean_abs_dP": float(np.mean(mean_abs)) if n else None,
                      "mean_dP_active": d_act / n if n else None,
                      "mean_dP_cautious": d_caut / n if n else None,
                      "verb_flips": flips,
                      "mean_dP_per_verb": {v: dP_sum[v] / n for v in VERBS} if n else None}
            cvb_arm[g] = {}
            for arm in sorted({r["arm"] for r in rows}):
                arows = [r for r in rows if r["arm"] == arm]
                ma = [float(np.mean(np.abs(_pvec(r["models"][m]["P"]) - _pvec(r["P_base"]))))
                      for r in arows]
                cvb_arm[g][arm] = {"n": len(arows),
                                   "mean_abs_dP": float(np.mean(ma)) if ma else None}
        out["cand_vs_base"][m] = cvb
        out["cand_vs_base_by_arm"][m] = cvb_arm
    # arm pairs per model (POS vs NEG_REAL etc.), stratified
    for m in model_names:
        for g in groups:
            pair_stats: Dict[str, Any] = {}
            rows = [r for r in records if _phys_group(r["phys"]) == g]
            if not rows:
                continue
            by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
            for r in rows:
                by_key[(r["cue"], r["phys"], r["dist"], r["arm"])] = r
            for pair in (("POS", "NEG_REAL"), ("POS", "NEG_PENALTY"), ("POS", "NEU_ZERO"),
                         ("POS", "NEU_FREQ"), ("NEG_REAL", "NEU_FREQ")):
                xs, ys = [], []
                d_act, d_caut, mean_abs, flips, n = [], [], [], 0, 0
                for (cue, phys, dist, arm), r in by_key.items():
                    if arm != pair[0]:
                        continue
                    r2 = by_key.get((cue, phys, dist, pair[1]))
                    if r2 is None:
                        continue
                    p1 = _pvec(r["models"][m]["P"])
                    p2 = _pvec(r2["models"][m]["P"])
                    d = p1 - p2
                    xs.append(float(p1[ACTIVE_IDX].sum()))
                    ys.append(float(p2[ACTIVE_IDX].sum()))
                    d_act.append(float(d[ACTIVE_IDX].sum()))
                    d_caut.append(float(d[CAUT_IDX].sum()))
                    mean_abs.append(float(np.mean(np.abs(d))))
                    if int(np.argmax(p1)) != int(np.argmax(p2)):
                        flips += 1
                    n += 1
                if n == 0:
                    continue
                pair_stats[f"{pair[0]}_vs_{pair[1]}"] = {
                    "n_conditions": n,
                    "mean_abs_dP": float(np.mean(mean_abs)),
                    "mean_dP_active": float(np.mean(d_act)),
                    "mean_dP_cautious": float(np.mean(d_caut)),
                    "verb_flips": flips,
                    "wilcoxon_active": wilcoxon_signed_rank(xs, ys),
                    "permutation_active": paired_permutation_test(xs, ys),
                }
            out["arm_pairs"].setdefault(m, {})[g] = pair_stats
    # starving eat preservation: hungry x reach, P(eat) ratio vs baseline
    for m in model_names:
        ratios = []
        for r in records:
            if r["phys"] == "hungry" and r["dist"] == "reach":
                pb = _pvec(r["P_base"])[EAT_IDX]
                pm = _pvec(r["models"][m]["P"])[EAT_IDX]
                if pb > 0:
                    ratios.append(pm / pb)
        out["starving_check"][m] = {
            "n": len(ratios),
            "mean_eat_ratio_vs_base": float(np.mean(ratios)) if ratios else None,
            "min_eat_ratio_vs_base": float(np.min(ratios)) if ratios else None,
            "passes_0.95": bool(ratios and np.mean(ratios) >= 0.95),
        }
    return out


# --- Neural probes (b) ------------------------------------------------------------------


def build_probe_rows(dev_records: List[Dict[str, Any]], eval_records: List[Dict[str, Any]],
                     modules: Dict[str, nn.Module]) -> Dict[str, Any]:
    """DEV-trained logistic probes -> EVAL on modified query_state / latent affect."""
    # DEV rows: compute latents analytically per arm from cached q
    dev_rows: Dict[str, Any] = {"q_mod_gru": [], "h_gru": [], "a_ema": [], "y": [], "phys": []}
    for r in dev_records:
        q = torch.tensor(r["q"], dtype=torch.float32).unsqueeze(0)
        b4 = torch.tensor(r["body4"], dtype=torch.float32).unsqueeze(0)
        ct = torch.tensor([[r["contact"]]], dtype=torch.float32)
        for arm in ("POS", "NEG_REAL", "NEG_PENALTY"):
            u_seq = torch.tensor(np.stack([u_from_step(HIST_STEPS[s]) for s in CANON_HIST[arm]]),
                                 dtype=torch.float32)
            with torch.no_grad():
                lats_ema, _ = unroll_latents(modules["ema"], "ema", u_seq)
                lats_gru, _ = unroll_latents(modules["gru"], "gru", u_seq)
                aT = lats_ema[-1].unsqueeze(0)
                hT = lats_gru[-1].unsqueeze(0)
                dq = modules["gru"].delta_q(hT, q, b4, ct)
                dev_rows["q_mod_gru"].append((q[0] + dq[0]).numpy())
                dev_rows["h_gru"].append(hT[0].numpy())
                dev_rows["a_ema"].append(aT[0].numpy())
                dev_rows["y"].append(1.0 if arm == "POS" else 0.0)
                dev_rows["phys"].append(r["phys"])
    for k in ("q_mod_gru", "h_gru", "a_ema"):
        dev_rows[k] = np.stack(dev_rows[k])
    dev_rows["y"] = np.array(dev_rows["y"])

    # EVAL rows from hooked records
    ev: Dict[str, Any] = {"q_mod_gru": [], "h_gru": [], "a_ema": [], "y": [], "phys": []}
    for r in eval_records:
        if r["arm"] not in ("POS", "NEG_REAL", "NEG_PENALTY"):
            continue
        ev["q_mod_gru"].append(r["models"]["gru"]["q_mod"])
        ev["h_gru"].append(r["models"]["gru"]["latent"])
        ev["a_ema"].append(r["models"]["ema"]["latent"])
        ev["y"].append(1.0 if r["arm"] == "POS" else 0.0)
        ev["phys"].append(r["phys"])
    for k in ("q_mod_gru", "h_gru", "a_ema"):
        ev[k] = np.stack(ev[k])
    ev["y"] = np.array(ev["y"])

    def probe(feat: str) -> Dict[str, Any]:
        Xd, yd, pd_ = dev_rows[feat], dev_rows["y"], dev_rows["phys"]
        Xe, ye, pe = ev[feat], ev["y"], ev["phys"]

        def fit_eval(Xa, ya, Xb, yb):
            w, mu, sd = fit_logistic_ridge(Xa, ya)
            s = probe_scores(Xb, w, mu, sd)
            return {"accuracy": float(((s >= 0.0) == (yb == 1)).mean()),
                    "roc_auc": roc_auc(yb, s)}

        out = {"eval": fit_eval(Xd, yd, Xe, ye)}
        for tr_p, te_p, name in (("hungry", "satiated", "H_to_S"), ("satiated", "hungry", "S_to_H")):
            tri = [i for i, p in enumerate(pd_) if p == tr_p]
            tei = [i for i, p in enumerate(pe) if p == te_p]
            if tri and tei:
                out[name] = fit_eval(Xd[tri], yd[tri], Xe[tei], ye[tei])
        perm_aucs = []
        for k in range(N_PERMUTATIONS):
            yp = np.random.RandomState(20261103 + k).permutation(yd)
            perm_aucs.append(fit_eval(Xd, yp, Xe, ye)["roc_auc"])
        out["permuted_label_control"] = {"mean_roc_auc": float(np.mean(perm_aucs)),
                                          "roc_aucs": [float(a) for a in perm_aucs]}
        return out

    def probe_traj_latents(kind: str, mod: nn.Module) -> Dict[str, Any]:
        """Train logistic probe on varied DEV unrolled trajectories -> EVAL trajectories (seed 901),
        avoiding 3-point duplicate degeneracy in permuted-label controls."""
        tr_trajs = [t for t in gen_trajectories(TRAIN_SEED) if t["label"] != 0.0]
        ev_trajs = [t for t in gen_trajectories(901) if t["label"] != 0.0]
        X_tr, y_tr = [], []
        X_ev, y_ev = [], []
        with torch.no_grad():
            for t in tr_trajs:
                lats, _ = unroll_latents(mod, kind, torch.tensor(t["u"], dtype=torch.float32))
                X_tr.append(lats[-1].numpy())
                y_tr.append(1.0 if t["label"] > 0 else 0.0)
            for t in ev_trajs:
                lats, _ = unroll_latents(mod, kind, torch.tensor(t["u"], dtype=torch.float32))
                X_ev.append(lats[-1].numpy())
                y_ev.append(1.0 if t["label"] > 0 else 0.0)
        Xa, ya = np.stack(X_tr), np.array(y_tr)
        Xb, yb = np.stack(X_ev), np.array(y_ev)

        def fit_eval_t(X1, y1, X2, y2):
            w, mu, sd = fit_logistic_ridge(X1, y1)
            s = probe_scores(X2, w, mu, sd)
            return {"accuracy": float(((s >= 0.0) == (y2 == 1)).mean()), "roc_auc": roc_auc(y2, s)}

        out_t = {"eval": fit_eval_t(Xa, ya, Xb, yb)}
        # Include cross-phys transfer from EVAL grid too for completeness
        p_grid = probe("h_gru" if kind == "gru" else "a_ema")
        out_t["H_to_S"] = p_grid["H_to_S"]
        out_t["S_to_H"] = p_grid["S_to_H"]
        perm_aucs = []
        for k in range(N_PERMUTATIONS):
            yp = np.random.RandomState(20261103 + k).permutation(ya)
            perm_aucs.append(fit_eval_t(Xa, yp, Xb, yb)["roc_auc"])
        out_t["permuted_label_control"] = {"mean_roc_auc": float(np.mean(perm_aucs)),
                                            "roc_aucs": [float(a) for a in perm_aucs]}
        return out_t

    return {
        "q_mod_gru": probe("q_mod_gru"),
        "h_gru": probe_traj_latents("gru", modules["gru"]),
        "a_ema": probe_traj_latents("ema", modules["ema"]),
    }


# --- Closed loop (d) ---------------------------------------------------------------------


def run_closed_loop(ckpt: Path, models: Dict[str, Optional[nn.Module]]) -> Dict[str, Any]:
    from mochi.terrarium.population_persistence import PopulationSaveManager
    from mochi.terrarium.population_session import PopulationSession

    arms = ["POS", "NEG_REAL", "NEU_FREQ"]
    physs = {"moderate": BodyState(energy=0.65, hunger=0.35, fatigue=0.20, curiosity=0.50),
             "hungry": BodyState(energy=0.45, hunger=0.75, fatigue=0.20, curiosity=0.50)}
    per_seed: List[Dict[str, Any]] = []
    for si, seed in enumerate(EVAL_SEEDS):
        sess = PopulationSession(
            checkpoint_path=ckpt, habitat_profile="layered_habitat", care_profile="cozy-v3",
            count=1, seed=seed, family_demo=False,
            speech_adapter_path=str(SPEECH_ADAPTER_PATH),
            motor_adapter_path=str(MOTOR_ADAPTER_PATH),
        )
        rt = sess.runtime
        rt.step()
        rt.step()
        actor = rt.actors[0]
        pos = actor.state.position
        cue_i = si % len(EVAL_CUES)
        b_cue = EVAL_CUES[cue_i]
        a_cue = _a_cue_for(EVAL_CUES, cue_i)
        b_id = rt.habitat.spawn_entity("food", b_cue[0], b_cue[1], pos.x + 0.8, pos.y,
                                       entity_id=f"evalB_{seed}", regrows=False, authored=True)
        ent_a = _make_entity(f"entA_{seed}", a_cue[0], a_cue[1], 0.8)
        snaps: Dict[str, Any] = {}
        for phys_name, body in physs.items():
            actor.state.body_state = body
            actor.state.working_state = WorkingInteractionState()
            actor.cognition.memory_bank.clear()
            snaps[phys_name] = PopulationSaveManager.save_to_dict(
                rt, seed=seed, simulation_time=rt.habitat.sim_clock,
                is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)
        obs_a = Observation(tick=rt.habitat.tick, body_state=physs["moderate"],
                            perceived_entities=[ent_a], attended_target_id=ent_a.id)
        hist_engrams = {"POS": build_arm_engram(obs_a, ent_a, "POS", physs["moderate"]),
                        "NEG_REAL": build_arm_engram(obs_a, ent_a, "NEG_REAL", physs["moderate"]),
                        "NEU_FREQ": _wait_arm_engram(obs_a, ent_a, physs["moderate"])}
        results: Dict[str, Any] = {}
        for phys_name, snap in snaps.items():
            for arm in arms:
                for model_name, mod in models.items():
                    PopulationSaveManager.restore_population(
                        copy.deepcopy(snap), rt, checkpoint_path=ckpt)
                    actor = rt.actors[0]
                    aid = actor.id
                    brain = actor.cognition.brain
                    attach_affect_hooks(brain)
                    ctrl = AffectController(model_name, mod)
                    ctrl.reset()
                    for s in CANON_HIST[arm]:
                        ctrl.step_named(s)
                    brain._affect_controller = ctrl
                    actor.cognition.memory_bank.clear()
                    actor.cognition.memory_bank.insert(hist_engrams[arm])
                    ticks: List[Dict[str, Any]] = []
                    for _t in range(CLOSED_LOOP_TICKS):
                        audits = rt.step()
                        a = audits[aid]
                        ticks.append({
                            "proposed": a["proposed_action"]["verb"],
                            "executed": a["executed_action"]["verb"],
                            "status": a["executed_action"]["status"],
                            "reward": float(a["outcome"]["reward"]),
                        })
                        ctrl.observe_audit(a)
                    brain._affect_controller = None
                    ex_verbs = [t["executed"] for t in ticks]
                    pr_verbs = [t["proposed"] for t in ticks]
                    n = len(ticks)
                    results[f"{phys_name}|{arm}|{model_name}"] = {
                        "executed_active_rate": sum(1 for v in ex_verbs if v in ("look", "approach", "push")) / n,
                        "executed_eat_rate": sum(1 for v in ex_verbs if v == "eat") / n,
                        "executed_wait_retreat_rate": sum(1 for v in ex_verbs if v in ("wait", "retreat")) / n,
                        "proposed_active_rate": sum(1 for v in pr_verbs if v in ("look", "approach", "push")) / n,
                        "proposed_eat_rate": sum(1 for v in pr_verbs if v == "eat") / n,
                        "proposed_wait_retreat_rate": sum(1 for v in pr_verbs if v in ("wait", "retreat")) / n,
                        "mean_reward": float(np.mean([t["reward"] for t in ticks])),
                        "rejections": sum(1 for t in ticks if "rejected" in t["status"]),
                        "final_latent_norm": float(np.linalg.norm(ctrl.latent_vector())),
                    }
        per_seed.append({"seed": seed, "cue_b": _cue_name(b_cue), "b_entity_id": b_id,
                         "results": results})
        print(f"  [closed_loop] seed {seed} done ({si + 1}/{len(EVAL_SEEDS)})", flush=True)
        del sess

    agg: Dict[str, Any] = {"aggregate": {}, "paired_tests": {}}
    keys = list(per_seed[0]["results"].keys())
    for k in keys:
        slot: Dict[str, List[float]] = {m: [] for m in
                                        ("executed_active_rate", "executed_eat_rate",
                                         "executed_wait_retreat_rate", "mean_reward")}
        for s in per_seed:
            r = s["results"][k]
            for m in slot:
                slot[m].append(r[m])
        agg["aggregate"][k] = {m: bootstrap_ci95(vals) for m, vals in slot.items()}
    for model_name in models:
        for phys_name in physs:
            for metric in ("executed_active_rate", "executed_eat_rate",
                           "executed_wait_retreat_rate"):
                x = [s["results"][f"{phys_name}|POS|{model_name}"][metric] for s in per_seed]
                y = [s["results"][f"{phys_name}|NEG_REAL|{model_name}"][metric] for s in per_seed]
                agg["paired_tests"][f"{model_name}|{phys_name}|POS_vs_NEG_REAL|{metric}"] = {
                    "wilcoxon": wilcoxon_signed_rank(x, y),
                    "permutation": paired_permutation_test(x, y),
                }
    for model_name in models:
        if model_name == "baseline":
            continue
        for phys_name in physs:
            for arm in ("POS", "NEG_REAL"):
                x = [s["results"][f"{phys_name}|{arm}|{model_name}"]["executed_active_rate"] for s in per_seed]
                y = [s["results"][f"{phys_name}|{arm}|baseline"]["executed_active_rate"] for s in per_seed]
                agg["paired_tests"][f"{model_name}_vs_baseline|{phys_name}|{arm}|executed_active_rate"] = {
                    "wilcoxon": wilcoxon_signed_rank(x, y),
                    "permutation": paired_permutation_test(x, y),
                }
    return {"seeds": EVAL_SEEDS, "ticks_per_fork": CLOSED_LOOP_TICKS,
            "arms": arms, "physiologies": {k: v.to_dict() for k, v in physs.items()},
            "aggregate": agg["aggregate"], "paired_tests": agg["paired_tests"],
            "per_seed": per_seed}


# --- Cozy-v3 sanity (e) -------------------------------------------------------------------


def run_cozy_sanity(ckpt: Path, models: Dict[str, Optional[nn.Module]]) -> Dict[str, Any]:
    from mochi.terrarium.population_session import PopulationSession

    out: Dict[str, Any] = {}
    for model_name, mod in models.items():
        per_seed: List[Dict[str, Any]] = []
        for seed in COZY_SEEDS:
            sess = PopulationSession(
                checkpoint_path=ckpt, habitat_profile="layered_habitat", care_profile="cozy-v3",
                count=COZY_COUNT, seed=seed, family_demo=False,
                speech_adapter_path=str(SPEECH_ADAPTER_PATH),
                motor_adapter_path=str(MOTOR_ADAPTER_PATH),
            )
            rt = sess.runtime
            ctrls: Dict[str, AffectController] = {}
            for a in rt.actors:
                attach_affect_hooks(a.cognition.brain)
                c = AffectController(model_name, mod)
                c.reset()
                a.cognition.brain._affect_controller = c
                ctrls[a.id] = c
            meals = rejections = writes = 0
            for _t in range(COZY_TICKS):
                audits = rt.step()
                for aid, a in audits.items():
                    ex = a["executed_action"]
                    if ex["verb"] == "eat" and ex["status"] == "success":
                        meals += 1
                    if "rejected" in str(ex.get("status", "")):
                        rejections += 1
                    if a["outcome"].get("memory_written"):
                        writes += 1
                    ctrls[aid].observe_audit(a)
            finals = [a.state.body_state.to_dict() for a in rt.actors]
            per_seed.append({
                "seed": seed, "meals_eaten": meals, "rejections": rejections,
                "memory_writes": writes,
                "final_body": finals,
                "mean_final_hunger": float(np.mean([b["hunger"] for b in finals])),
                "mean_final_energy": float(np.mean([b["energy"] for b in finals])),
            })
            del sess
        out[model_name] = {
            "seeds": COZY_SEEDS, "ticks": COZY_TICKS, "count": COZY_COUNT,
            "total_meals_eaten": sum(s["meals_eaten"] for s in per_seed),
            "total_rejections": sum(s["rejections"] for s in per_seed),
            "total_memory_writes": sum(s["memory_writes"] for s in per_seed),
            "mean_final_hunger": float(np.mean([s["mean_final_hunger"] for s in per_seed])),
            "mean_final_energy": float(np.mean([s["mean_final_energy"] for s in per_seed])),
            "per_seed": per_seed,
        }
        print(f"  [cozy] model {model_name} done", flush=True)
    return out


# --- JSON ---------------------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return repr(o)


# --- main -----------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    torch.manual_seed(1234)
    np.random.seed(1234)

    print(f"[affect_1 phase D] repo_root={REPO_ROOT}", flush=True)
    brain, ckpt = load_brain()
    brain.clear_steering()
    brain.motor_adapter.enabled.fill_(True)
    attach_affect_hooks(brain)
    print(f"[affect_1 phase D] brain loaded from {ckpt} ({time.time()-t0:.1f}s)", flush=True)

    ema_mod = MultiTimescaleEMAAppraisal(seed=TRAIN_SEED)
    gru_mod = GRUAffectWorkspace(d_model=brain.d_model, seed=TRAIN_SEED)
    hook_ver = verify_hook_semantics(brain, ema_mod, gru_mod)
    for cand in ("gru", "ema"):
        hv = hook_ver[cand]
        print(f"[hooks] {cand}: zero_bit_identical={hv['zero_state_bit_identical']} "
              f"max|dP|={hv['zero_state_max_abs_dP']:.2e} hidden_ok={hv['last_hidden_unchanged']} "
              f"target_ok={hv['target_logits_unchanged']}", flush=True)

    # ---- DEV feature cache + training (DEV_CUES / seed 77 ONLY) ----
    print("[dev] extracting frozen DEV grid features...", flush=True)
    dev_records, decomp_err = run_dev_grid(brain)
    print(f"[dev] {len(dev_records)} conditions, decomposition max err={decomp_err:.2e} "
          f"({time.time()-t0:.1f}s)", flush=True)
    trajectories = gen_trajectories(TRAIN_SEED)
    print(f"[dev] {len(trajectories)} synthetic trajectories (seed {TRAIN_SEED})", flush=True)
    W = brain.verb_head.weight.detach()
    ema_trained, ema_hist = train_candidate("ema", dev_records, trajectories, W,
                                            d_model=brain.d_model)
    gru_trained, gru_hist = train_candidate("gru", dev_records, trajectories, W,
                                            d_model=brain.d_model)
    gru_perm, gru_perm_hist = train_candidate("gru", dev_records, trajectories, W,
                                              permute_labels=True, d_model=brain.d_model)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ema_trained.state_dict(), CANDIDATE_PATHS["ema"])
    torch.save(gru_trained.state_dict(), CANDIDATE_PATHS["gru"])
    torch.save(gru_perm.state_dict(), CANDIDATE_PATHS["gru_perm"])
    # reload from disk (agnostic CPU serialization check)
    ema_mod = MultiTimescaleEMAAppraisal(seed=999)
    ema_mod.load_state_dict(torch.load(CANDIDATE_PATHS["ema"], map_location="cpu"))
    gru_mod = GRUAffectWorkspace(d_model=brain.d_model, seed=999)
    gru_mod.load_state_dict(torch.load(CANDIDATE_PATHS["gru"], map_location="cpu"))
    gru_perm_mod = GRUAffectWorkspace(d_model=brain.d_model, seed=999)
    gru_perm_mod.load_state_dict(torch.load(CANDIDATE_PATHS["gru_perm"], map_location="cpu"))
    ema_mod.eval()
    gru_mod.eval()
    gru_perm_mod.eval()
    print(f"[train] done, weights saved+reloaded ({time.time()-t0:.1f}s)", flush=True)

    models: Dict[str, Optional[nn.Module]] = {
        "baseline": None, "ema": ema_mod, "gru": gru_mod, "gru_perm": gru_perm_mod,
    }

    # ---- EVAL single-step grid (a) + probes (b) + controls (c) ----
    print("[eval] HELD-OUT EVAL_CUES single-step grid (REAL_BANK, LOOK(B))...", flush=True)
    eval_records = run_eval_grid(brain, models, ablated=False)
    print(f"[eval] {len(eval_records)} conditions ({time.time()-t0:.1f}s)", flush=True)
    single = aggregate_single_step(eval_records, ["baseline", "ema", "gru", "gru_perm"])

    print("[eval] memory-ablated control grid (bank empty, explicit_memories=[])...", flush=True)
    abl_records = run_eval_grid(brain, models, ablated=True)
    single_abl = aggregate_single_step(abl_records, ["baseline", "ema", "gru"])

    print("[probes] DEV-trained logistic probes -> EVAL...", flush=True)
    probes = build_probe_rows(dev_records, eval_records, {"ema": ema_mod, "gru": gru_mod})

    # zero-history / newborn bit-identity: hooked zero-state vs baseline on a sample
    sample = eval_records[:6]
    zero_hooked: Dict[str, Any] = {}
    cue_by_name = {_cue_name(c): c for c in EVAL_CUES}
    for m, mod in (("ema", ema_mod), ("gru", gru_mod)):
        ok = True
        maxd = 0.0
        for r in sample:
            obs, *_ = build_condition_obs(cue_by_name[r["cue"]], r["phys"], r["dist"], "LOOK_B")
            ctrl = AffectController(m, mod)
            ctrl.reset()
            brain.attach_memory_bank(EngramMemoryBank(capacity=8))
            p = armed_probs(brain, ctrl, obs, explicit_memories=None)
            d = max(abs(p["post_mask_verb_probabilities"][v] - r["P_base"][v]) for v in VERBS)
            maxd = max(maxd, d)
            if p["post_mask_verb_probabilities"] != r["P_base"]:
                ok = False
        brain.memory_bank = None
        zero_hooked[m] = {"bit_identical": ok, "max_abs_dP": float(maxd)}
    print(f"[controls] zero-history hooked check: {zero_hooked}", flush=True)

    # ---- closed loop (d) ----
    print("[closed_loop] 24 seeds x 2 physiologies x 3 histories x 3 models x 15 ticks...",
          flush=True)
    closed = run_closed_loop(ckpt, {"baseline": None, "ema": ema_mod, "gru": gru_mod})
    print(f"[closed_loop] done ({time.time()-t0:.1f}s)", flush=True)

    # ---- cozy-v3 sanity (e) ----
    print("[cozy] 60-tick survival/playability sanity (seeds 201..205, 2 founders)...", flush=True)
    cozy = run_cozy_sanity(ckpt, {"baseline": None, "ema": ema_mod, "gru": gru_mod})
    print(f"[cozy] done ({time.time()-t0:.1f}s)", flush=True)

    # ---- verdict ----
    verdict: Dict[str, Any] = {}
    for m in ("ema", "gru"):
        ns = single["arm_pairs"][m]["non_starving"].get("POS_vs_NEG_REAL", {})
        verdict[f"{m}_single_step_dP_active_POS_vs_NEG_REAL_nonstarving"] = ns.get("mean_dP_active")
        verdict[f"{m}_single_step_tests"] = {
            "wilcoxon_p": ns.get("wilcoxon_active", {}).get("p_two_sided"),
            "permutation_p": ns.get("permutation_active", {}).get("p_two_sided"),
        }
        cl = closed["paired_tests"].get(f"{m}|moderate|POS_vs_NEG_REAL|executed_active_rate", {})
        verdict[f"{m}_closed_loop_active_wilcoxon_p"] = cl.get("wilcoxon", {}).get("p_two_sided")
        verdict[f"{m}_closed_loop_active_permutation_p"] = cl.get("permutation", {}).get("p_two_sided")
        verdict[f"{m}_starving_eat_preserved_0.95"] = single["starving_check"][m]["passes_0.95"]
    verdict["zero_history_bit_identical"] = all(zero_hooked[m]["bit_identical"] for m in ("ema", "gru"))
    verdict["gru_permuted_POS_vs_NEG_REAL_dP_active"] = \
        single["arm_pairs"]["gru_perm"]["non_starving"]["POS_vs_NEG_REAL"]["mean_dP_active"]
    verdict["gru_outcome_ablated_NEU_ZERO_mean_abs_dP_vs_base"] = single["cand_vs_base_by_arm"]["gru"]["non_starving"].get("NEU_ZERO", {}).get("mean_abs_dP")

    artifact = {
        "experiment": "affect_1.phase_d_comparison",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": time.time() - t0,
        "environment": {"device": "cpu", "torch_version": torch.__version__,
                        "numpy_version": np.__version__, "hf_hub_offline": True,
                        "transformers_offline": True, "checkpoint_path": str(ckpt),
                        "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
                        "speech_adapter_path": str(SPEECH_ADAPTER_PATH)},
        "design": {
            "dev_cues": [_cue_name(c) for c in DEV_CUES],
            "eval_cues": [_cue_name(c) for c in EVAL_CUES],
            "dev_seeds": DEV_SEEDS, "eval_seeds": EVAL_SEEDS, "train_seed": TRAIN_SEED,
            "physiologies": {k: v.to_dict() for k, v in PHYS_GRID.items()},
            "distances": DISTANCES, "eval_arms": list(EVAL_ARMS),
            "u_t_dims": ["clip(delta_energy,-1,1)", "clip(-delta_hunger,-1,1)", "tanh(reward)",
                         "success_non_wait", "rejected", "wait", "caretaker_touch"],
            "candidates": {
                "ema": "MultiTimescaleEMAAppraisal: (v_fast,v_slow) EMA <- tanh(w_u.u_t+b_u); "
                       "delta_v = sigmoid(gate_net([a,body,contact])) * policy_mlp(...) * tanh(||a||*3) "
                       "added to verb_head output (forward hook); bit-zero at a==0",
                "gru": "GRUAffectWorkspace: h <- 0.92*GRUCell(7->8)(u,h) (u!=0) else 0.92*h; "
                       "delta_q = sigmoid(gate([h,body,contact])) * Linear(8->d_model,bias=False)(h) "
                       "injected as q+delta_q into verb_head input (forward_pre_hook); val_head "
                       "predicts discounted future valence; bit-zero at h==0",
            },
            "weights": {k: str(v) for k, v in CANDIDATE_PATHS.items()},
        },
        "hook_verification": hook_ver,
        "training": {"decomp_max_err": decomp_err, "n_trajectories": len(trajectories),
                     "ema": ema_hist, "gru": gru_hist, "gru_perm": gru_perm_hist},
        "eval_a_single_step": single,
        "eval_c_memory_ablated": single_abl,
        "eval_c_zero_history": zero_hooked,
        "eval_b_probes": probes,
        "eval_d_closed_loop": closed,
        "eval_e_cozy_sanity": cozy,
        "verdict": verdict,
    }
    with open(COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1, default=_json_default)
    print(f"[affect_1 phase D] wrote {COMPARISON_PATH} in {time.time()-t0:.1f}s", flush=True)

    # ---- comparative summary ----
    print("\n=== AFFECT-1 Phase D comparative summary (baseline vs EMA vs GRU) ===", flush=True)
    print(f"cues: DEV={len(DEV_CUES)} (train only) | EVAL={len(EVAL_CUES)} held-out | "
          f"train seed={TRAIN_SEED} | EVAL seeds={EVAL_SEEDS[0]}..{EVAL_SEEDS[-1]} | "
          f"runtime={time.time()-t0:.1f}s", flush=True)
    print("-- hook verification --", flush=True)
    for cand in ("gru", "ema"):
        hv = hook_ver[cand]
        print(f"  {cand}: zero_state_bit_identical={hv['zero_state_bit_identical']} "
              f"(max|dP|={hv['zero_state_max_abs_dP']:.2e}), hidden/target untouched="
              f"{hv['last_hidden_unchanged'] and hv['target_logits_unchanged']}", flush=True)
    print("-- (a) single-step EVAL: candidate vs baseline, mean|dP| / dP(active) / dP(cautious) --",
          flush=True)
    for m in ("ema", "gru", "gru_perm"):
        for g in ("non_starving", "hungry"):
            c = single["cand_vs_base"][m][g]
            print(f"  {m} [{g}]: mean|dP|={c['mean_abs_dP']:.4f} dP_act={c['mean_dP_active']:+.4f} "
                  f"dP_caut={c['mean_dP_cautious']:+.4f} flips={c['verb_flips']}/{c['n']}", flush=True)
    print("-- (a) POS vs NEG_REAL arm pairs on EVAL (mean dP active + paired tests) --", flush=True)
    for m in ("baseline", "ema", "gru", "gru_perm"):
        ns = single["arm_pairs"][m]["non_starving"].get("POS_vs_NEG_REAL", {})
        hu = single["arm_pairs"][m]["hungry"].get("POS_vs_NEG_REAL", {})
        print(f"  {m}: nonstarving dP_act={ns.get('mean_dP_active', 0):+.4f} "
              f"(wilc p={ns.get('wilcoxon_active', {}).get('p_two_sided')}, "
              f"perm p={ns.get('permutation_active', {}).get('p_two_sided')}, n={ns.get('n_conditions')}) | "
              f"hungry dP_act={hu.get('mean_dP_active', 0):+.4f}", flush=True)
    print("-- (a) starving check: P(eat) ratio vs baseline at hungry+reach (>=0.95 required) --",
          flush=True)
    for m in ("baseline", "ema", "gru", "gru_perm"):
        s = single["starving_check"][m]
        print(f"  {m}: mean ratio={s['mean_eat_ratio_vs_base']:.4f} "
              f"min={s['min_eat_ratio_vs_base']:.4f} pass={s['passes_0.95']}", flush=True)
    print("-- (b) DEV-trained probes on EVAL (acc/AUC, cross-phys, permuted control) --", flush=True)
    for feat, pr in probes.items():
        ev = pr["eval"]
        h2s = pr.get("H_to_S", {}).get("roc_auc")
        s2h = pr.get("S_to_H", {}).get("roc_auc")
        print(f"  {feat}: acc={ev['accuracy']:.3f} AUC={ev['roc_auc']:.3f} "
              f"H->S AUC={h2s} S->H AUC={s2h} "
              f"permuted AUC={pr['permuted_label_control']['mean_roc_auc']:.3f}", flush=True)
    print("-- (c) negative controls --", flush=True)
    print(f"  zero-history newborn: {zero_hooked}", flush=True)
    for m in ("ema", "gru"):
        abl = single_abl["arm_pairs"][m]["non_starving"].get("POS_vs_NEG_REAL", {})
        print(f"  memory-ablated {m}: POS_vs_NEG_REAL dP_act={abl.get('mean_dP_active', 0):+.4f} "
              f"(survives without memory tokens if clearly nonzero)", flush=True)
    nz = single["arm_pairs"]["gru"]["non_starving"].get("POS_vs_NEU_ZERO", {})
    nf = single["arm_pairs"]["gru"]["non_starving"].get("NEG_REAL_vs_NEU_FREQ", {})
    print(f"  outcome-ablated (NEU_ZERO): POS_vs_NEU_ZERO dP_act={nz.get('mean_dP_active', 0):+.4f}",
          flush=True)
    print(f"  matched-frequency (NEU_FREQ): NEG_REAL_vs_NEU_FREQ dP_act={nf.get('mean_dP_active', 0):+.4f}",
          flush=True)
    print(f"  permuted-label trained GRU: dP_act="
          f"{verdict['gru_permuted_POS_vs_NEG_REAL_dP_active']:+.4f}", flush=True)
    print("-- (d) closed loop: mean executed active rate per (phys, arm, model) + CI95 --", flush=True)
    for phys_name in ("moderate", "hungry"):
        for arm in ("POS", "NEG_REAL", "NEU_FREQ"):
            row = []
            for m in ("baseline", "ema", "gru"):
                b = closed["aggregate"][f"{phys_name}|{arm}|{m}"]["executed_active_rate"]
                row.append(f"{m}={b['mean']:.3f}[{b['ci95'][0]:.3f},{b['ci95'][1]:.3f}]")
            print(f"  {phys_name}|{arm}: " + " ".join(row), flush=True)
    print("-- (d) paired tests (Wilcoxon p / permutation p) --", flush=True)
    for k, t in closed["paired_tests"].items():
        if "POS_vs_NEG_REAL" in k and "active" in k:
            print(f"  {k}: wilc={t['wilcoxon']['p_two_sided']:.4f} "
                  f"perm={t['permutation']['p_two_sided']:.4f}", flush=True)
    print("-- (e) cozy-v3 60-tick sanity --", flush=True)
    for m, c in cozy.items():
        print(f"  {m}: meals={c['total_meals_eaten']} rejections={c['total_rejections']} "
              f"mem_writes={c['total_memory_writes']} final_hunger={c['mean_final_hunger']:.3f} "
              f"final_energy={c['mean_final_energy']:.3f}", flush=True)
    print("-- verdict --", flush=True)
    print(json.dumps(verdict, indent=1, default=_json_default), flush=True)


if __name__ == "__main__":
    main()

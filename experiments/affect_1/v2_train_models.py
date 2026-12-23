"""AFFECT-1 V2: train Task 1 (Neutral-Drift Repair) + Task 3 (outcome prediction /
consequence-grounded readout) models on DEV DATA ONLY, then run the read-only
out-of-sample incremental-information probe evaluation.

CPU-only, offline, deterministic. Nothing under ``mochi/`` or ``terrarium/`` and
no existing experiment module is modified; shared model classes live in
``experiments/affect_1/v2_models.py`` and stay compatible with
``GRUAffectWorkspace`` / ``AffectController`` / ``attach_affect_hooks`` /
``armed_probs`` from ``phase_d_experiment.py``.

Seed / cue hygiene (PROTOCOL_V2.md):
- Training & tuning use ONLY: ``DEV_CUES``, synthetic seed ``TRAIN_SEED=77``,
  and real DEV worlds ``DEV_SEEDS = 301..332`` (``v2_real_trajectories.json``
  ``split=="dev"``).
- NEVER touched during training/tuning: ``CONFIRM_SEEDS 501..524``,
  ``CONFIRM_FLAT_SEEDS 551..566``, ``COZY_CONFIRM_SEEDS 601..610``,
  ``EVAL_CUES`` (not imported anywhere in this module).
- ``REAL_CONFIRM_SEEDS 651..666`` are read ONLY by the final read-only
  out-of-sample feature-probe evaluation, after all three checkpoints are
  frozen and saved on disk (enforced by the ``_CONFIRM_UNLOCKED`` gate below).

Artifacts written:
- ``artifacts/affect_1/candidate_gru_beh_repaired.pt``  (Task 1, Model A)
- ``artifacts/affect_1/candidate_gru_pred_pure.pt``     (Task 3, Model B)
- ``artifacts/affect_1/candidate_gru_pred_util.pt``      (Task 3, Model C)
- ``artifacts/affect_1/v2_models_dev_audit.json``        (summary metrics)

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.v2_train_models
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARTIFACT_DIR = REPO_ROOT / "artifacts" / "affect_1"
CKPT_PATHS = {
    "gru_beh_repaired": ARTIFACT_DIR / "candidate_gru_beh_repaired.pt",
    "gru_pred_pure": ARTIFACT_DIR / "candidate_gru_pred_pure.pt",
    "gru_pred_util": ARTIFACT_DIR / "candidate_gru_pred_util.pt",
}
AUDIT_PATH = ARTIFACT_DIR / "v2_models_dev_audit.json"
CORPUS_PATH = ARTIFACT_DIR / "v2_real_trajectories.json"
OLD_CKPTS = {"ema": ARTIFACT_DIR / "candidate_ema.pt", "gru_old": ARTIFACT_DIR / "candidate_gru.pt"}

# Reused helpers/constants from Phase B/C and Phase D (exact names).
from experiments.affect_1.probe_and_steer import (
    DEV_CUES,
    load_brain,
    fit_logistic_ridge,
    probe_scores,
    roc_auc,
    bootstrap_ci95,
    wilcoxon_signed_rank,
    SPEECH_ADAPTER_PATH,
    MOTOR_ADAPTER_PATH,
    _cue_name,
)
from experiments.affect_1.phase_d_experiment import (
    VERBS,
    TRAIN_SEED,
    ACTIVE_IDX,
    EAT_IDX,
    HIST_STEPS,
    CANON_HIST,
    EVAL_ARMS,
    u_from_step,
    gen_trajectories,
    run_dev_grid,
    masked_softmax,
    _pvec,
    extract_features,
    AffectController,
    attach_affect_hooks,
    armed_probs,
    MultiTimescaleEMAAppraisal,
    GRUAffectWorkspace as PhaseDGRU,
)
from experiments.affect_1.v2_collect import (
    DEV_SEEDS as V2_DEV_SEEDS,        # 301..332 (DEV worlds only)
    REAL_CONFIRM_SEEDS,               # 651..666 (locked until checkpoints frozen)
    setup_varied_world,
    LAYERED,
    FLAT,
    EXTRA_ITEMS,
    CARE_PROFILE,
    COUNT,
    CORPUS_TICKS,
)
from experiments.affect_1.v2_models import (
    GRUAffectWorkspace,
    OutcomePredictor,
    unroll_u,
    unroll_u_batch,
)

# --- Pre-registered constants ---------------------------------------------------

GAMMA = 0.85                       # discounted return horizon (V_t scale: RAW, unnormalized)
FORBIDDEN_SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "CONFIRM_SEEDS": (501, 524),
    "CONFIRM_FLAT_SEEDS": (551, 566),
    "COZY_CONFIRM_SEEDS": (601, 610),
}
# NOTE: EVAL_CUES is deliberately NOT imported; CONFIRM_SEEDS etc. from
# v2_collect are deliberately NOT imported either.

# Synthetic "approach" step payload matching real metabolic drift
# (dE ~ -0.01, dH ~ +0.01, reward = 0, success_non_wait = 1).
APPROACH_STEP: Dict[str, Any] = dict(delta_energy=-0.01, delta_hunger=0.01, reward=0.0,
                                     status="success", verb="approach", caretaker_touch=False)

# --- Confirm-set lock --------------------------------------------------------------

_CONFIRM_UNLOCKED = False


def unlock_confirm() -> None:
    """Allow reading REAL_CONFIRM_SEEDS only after all 3 checkpoints are frozen+saved."""
    global _CONFIRM_UNLOCKED
    for name, p in CKPT_PATHS.items():
        assert p.exists() and p.stat().st_size > 0, f"checkpoint not frozen/saved: {p} ({name})"
    _CONFIRM_UNLOCKED = True


def confirm_worlds(corpus: Dict[str, Any]) -> List[Dict[str, Any]]:
    assert _CONFIRM_UNLOCKED, (
        "REAL_CONFIRM_SEEDS 651..666 may only be read AFTER all checkpoints are frozen "
        "and saved (unlock_confirm)"
    )
    out = [w for w in corpus["worlds"] if w["split"] == "real_confirm"]
    assert [w["seed"] for w in out] == list(REAL_CONFIRM_SEEDS)
    return out


def assert_dev_seed(seed: int) -> None:
    for name, (lo, hi) in FORBIDDEN_SEED_RANGES.items():
        assert not (lo <= seed <= hi), f"forbidden {name} seed {seed} in training data"
    assert seed in V2_DEV_SEEDS or seed == TRAIN_SEED, f"non-DEV seed {seed} in training data"


# --- Corpus helpers ------------------------------------------------------------------


def load_corpus() -> Dict[str, Any]:
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def world_tick_arrays(w: Dict[str, Any]) -> Dict[str, Any]:
    ticks = w["ticks"]
    n = len(ticks)
    u = np.array([t["u"] for t in ticks], dtype=np.float32)                    # [T, 7]
    reward = np.array([float(t["reward"]) for t in ticks], dtype=np.float64)   # [T]
    d_hunger = np.array([float(t["body_after"]["hunger"]) - float(t["body_before"]["hunger"])
                         for t in ticks], dtype=np.float64)
    d_energy = np.array([float(t["body_after"]["energy"]) - float(t["body_before"]["energy"])
                         for t in ticks], dtype=np.float64)
    rejected = np.array([("rejected" in str(t["status"]).lower()) for t in ticks])
    meal = np.array([(t["executed"] == "eat" and t["status"] == "success") for t in ticks])
    executed = [str(t["executed"]) for t in ticks]
    body4 = np.array([[t["body_before"]["energy"], t["body_before"]["hunger"],
                       t["body_before"]["fatigue"], t["body_before"]["curiosity"]]
                      for t in ticks], dtype=np.float32)
    body4_after = np.array([[t["body_after"]["energy"], t["body_after"]["hunger"],
                             t["body_after"]["fatigue"], t["body_after"]["curiosity"]]
                            for t in ticks], dtype=np.float32)
    G = np.zeros(n, dtype=np.float64)                                          # discounted return G_t (incl. r_t)
    for t in range(n - 1, -1, -1):
        G[t] = reward[t] + (GAMMA * G[t + 1] if t + 1 < n else 0.0)
    # G_future[t] = sum_{k>=1} GAMMA**(k-1) * reward[t+k]: strictly FUTURE discounted
    # reward AFTER tick t (zero current-tick reward[t] leakage). It equals G[t+1],
    # valid for t = 0..n-2; last tick is np.nan.
    G_future = np.concatenate([G[1:], [np.nan]]).astype(np.float64)
    return {"u": u, "reward": reward, "d_hunger": d_hunger, "d_energy": d_energy,
            "rejected": rejected, "meal": meal, "executed": executed, "body4": body4,
            "body4_after": body4_after, "G": G, "G_future": G_future, "n": n}


def clean_windows(arr: Dict[str, Any], max_len: int = 20) -> List[Tuple[int, int]]:
    """All clean zero-rejection / zero-meal windows, emitted with lengths 1..max_len.

    A tick is clean when it has no rejection, no successful meal, and reward <= 0.05
    (captures approach/look/wait metabolic drift: dE ~ -0.01, dH ~ +0.01, r = 0).
    For each maximal clean run of length L we emit the prefix windows of every
    length 1..min(L, max_len); for L > max_len we additionally emit sliding
    length-max_len windows across the run.
    """
    clean = (~arr["rejected"]) & (~arr["meal"]) & (arr["reward"] <= 0.05)
    n = arr["n"]
    out: set = set()
    s = 0
    while s < n:
        if not clean[s]:
            s += 1
            continue
        e = s
        while e < n and clean[e]:
            e += 1
        L = e - s
        for l in range(1, min(L, max_len) + 1):
            out.add((s, s + l))
        if L > max_len:
            step = max(1, max_len // 2)
            for st in range(s, e - max_len + 1, step):
                out.add((st, st + max_len))
            out.add((e - max_len, e))
        s = e
    return sorted(out)


def build_training_sequences(corpus: Dict[str, Any]) -> Dict[str, Any]:
    """DEV-only training sequences: synthetic gen_trajectories(TRAIN_SEED) +
    extended synthetic approach/look/wait (len 1..20) + real DEV natural_neutral
    (5..20) + all clean zero-rejection/zero-meal windows (1..20) + real DEV
    natural_pos / natural_neg segments."""
    seqs: List[Dict[str, Any]] = []
    # (a) synthetic DEV trajectories (seed 77)
    for t in gen_trajectories(TRAIN_SEED):
        seqs.append({"u": t["u"], "label": float(t["label"]), "labels": list(t["labels"]),
                     "kind": f"synth_{t['arm']}"})
    # (b) extended synthetic approach/look/wait sequences, len 1..20
    rng = np.random.RandomState(TRAIN_SEED + 1)
    pool = ["WAIT", "LOOK", "APPROACH"]
    n_synth_neu = 0
    for L in range(1, 21):
        for _ in range(4):
            steps = [pool[int(rng.randint(len(pool)))] for _ in range(L)]
            u = np.stack([u_from_step(HIST_STEPS[s] if s in HIST_STEPS else APPROACH_STEP)
                          for s in steps]).astype(np.float32)
            seqs.append({"u": u, "label": 0.0, "labels": [0.0] * L, "kind": "synth_neutral_alw"})
            n_synth_neu += 1
    # (c) real DEV worlds: segments + clean windows
    counts: Dict[str, int] = {}
    dev_worlds = [w for w in corpus["worlds"] if w["split"] == "dev"]
    for w in dev_worlds:
        assert_dev_seed(w["seed"])
        arr = world_tick_arrays(w)
        for label in ("natural_neutral", "natural_pos", "natural_neg"):
            for seg in w["segments"][label]:
                s, e = seg["start"], seg["end"]
                lab = 0.0 if label == "natural_neutral" else (1.0 if label == "natural_pos" else -1.0)
                seqs.append({"u": arr["u"][s:e].copy(), "label": lab, "labels": [lab] * (e - s),
                             "kind": f"real_{label}", "seed": w["seed"], "start": s, "end": e})
                counts[f"real_{label}"] = counts.get(f"real_{label}", 0) + 1
        for (s, e) in clean_windows(arr, max_len=20):
            seqs.append({"u": arr["u"][s:e].copy(), "label": 0.0, "labels": [0.0] * (e - s),
                         "kind": "real_clean_window", "seed": w["seed"], "start": s, "end": e})
            counts["real_clean_window"] = counts.get("real_clean_window", 0) + 1
    counts["synth_trajectories"] = sum(1 for s in seqs if s["kind"].startswith("synth_") and not s["kind"].startswith("synth_neutral"))
    counts["synth_neutral_alw"] = n_synth_neu
    return {"seqs": seqs, "counts": counts}


# --- Deterministic DEV replay: per-tick frozen-brain base features -------------------


def replay_dev_worlds(ckpt: Path, brain: Any, corpus: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """Re-run the 32 DEV worlds (deterministic under seed) and cache per-tick base
    features from the frozen brain on the reconstructed DEV tick observations
    (``Observation.from_dict(audit["observation"])``, memory-ablated exactly like
    ``run_dev_grid``). Verifies the replay matches the stored corpus bit-for-bit on
    executed verb / reward / u, so cached features are exactly the corpus ticks."""
    from mochi.perception.observation import Observation
    from mochi.terrarium.population_session import PopulationSession

    dev_worlds = {w["seed"]: w for w in corpus["worlds"] if w["split"] == "dev"}
    out: Dict[int, List[Dict[str, Any]]] = {}
    for i, seed in enumerate(V2_DEV_SEEDS):
        assert_dev_seed(seed)
        profile = LAYERED if i % 2 == 0 else FLAT
        sess = PopulationSession(
            checkpoint_path=ckpt, habitat_profile=profile, care_profile=CARE_PROFILE,
            count=COUNT, seed=seed, family_demo=False,
            speech_adapter_path=str(SPEECH_ADAPTER_PATH),
            motor_adapter_path=str(MOTOR_ADAPTER_PATH),
        )
        rt = sess.runtime
        setup_varied_world(rt, seed, DEV_CUES, extra_items=EXTRA_ITEMS, forbidden_cue=None)
        actor = rt.actors[0]
        aid = actor.id
        cw = dev_worlds[seed]
        tick_feats: List[Dict[str, Any]] = []
        for k in range(CORPUS_TICKS):
            audits = rt.step()
            a = audits[aid]
            ct = cw["ticks"][k]
            assert a["executed_action"]["verb"] == ct["executed"], (seed, k, "verb mismatch")
            assert abs(float(a["outcome"].get("reward", 0.0)) - float(ct["reward"])) < 1e-9, (seed, k)
            obs = Observation.from_dict(a["observation"])
            feats = extract_features(brain, obs, explicit_memories=[])
            contact = 1.0 if (obs.working_state is not None and obs.working_state.contact_state) else 0.0
            tick_feats.append({
                "obs": obs,
                "q": feats["q"], "base_logits": feats["base_logits"], "dvm": feats["dvm"],
                "mask": feats["mask"], "P_base": feats["P_base"],
                "body4": np.array(obs.body_state.as_vector(), dtype=np.float32),
                "contact": contact,
            })
        out[seed] = tick_feats
        print(f"  [replay] dev seed {seed} done ({i + 1}/{len(V2_DEV_SEEDS)})", flush=True)
        del sess
    brain.memory_bank = None
    return out


# --- DEV grid tensors (frozen brain verb_head features on DEV grid contexts) ----------


def grid_tensors(dev_records: List[Dict[str, Any]]):
    Q = torch.tensor(np.stack([r["q"] for r in dev_records]), dtype=torch.float32)
    BL = torch.tensor(np.stack([r["base_logits"] for r in dev_records]), dtype=torch.float32)
    DVM = torch.tensor(np.stack([r["dvm"] for r in dev_records]), dtype=torch.float32)
    MASK = torch.tensor(np.stack([r["mask"] for r in dev_records]), dtype=torch.bool)
    PB = torch.tensor(np.stack([_pvec(r["P_base"]) for r in dev_records]), dtype=torch.float32)
    B4 = torch.tensor(np.stack([r["body4"] for r in dev_records]), dtype=torch.float32)
    CT = torch.tensor([[r["contact"]] for r in dev_records], dtype=torch.float32)
    phys = np.array([r["phys"] for r in dev_records])
    dist = np.array([r["dist"] for r in dev_records])
    NS = torch.tensor(np.isin(phys, ["moderate", "satiated"]))
    HR = torch.tensor((phys == "hungry") & (dist == "reach"))
    HF = torch.tensor((phys == "hungry") & (dist == "far"))
    return Q, BL, DVM, MASK, PB, B4, CT, NS, HR, HF, phys, dist


def ecological_targets(PB: torch.Tensor, MASK: torch.Tensor, dist: np.ndarray):
    """Ecological masked target distributions (derived from P_base itself).

    Sharper than Phase D (0.70 eager / 0.75 cautious) so delta_q overcomes real
    arena base logit gaps across continuous moderate-to-mild-hunger states
    while starving/eat-ready states remain anchored to P_base.
    """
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
    Q_pos = 0.45 * PB + 0.55 * eager_ind
    Q_neg = 0.40 * PB + 0.60 * caut_ind
    return Q_pos, Q_neg


# --- Model A: gru_beh_repaired (Task 1 Neutral-Drift Repair) ---------------------------


def _replay_ctx_tensors(replay: Optional[Dict[int, List[Dict[str, Any]]]]):
    if not replay:
        return None
    Ql, BLl, DVMl, MASKl, PBl, B4l, CTl, eat_ready, non_starv = [], [], [], [], [], [], [], [], []
    for seed in sorted(replay):
        for ft in replay[seed]:
            pb = _pvec(ft["P_base"])
            hunger = float(ft["body4"][1])
            is_eat_ready = pb[EAT_IDX] > 0.35
            is_ns = (hunger < 0.65) and (not is_eat_ready)
            Ql.append(ft["q"]); BLl.append(ft["base_logits"]); DVMl.append(ft["dvm"])
            MASKl.append(ft["mask"]); PBl.append(pb)
            B4l.append(ft["body4"]); CTl.append([ft["contact"]])
            eat_ready.append(is_eat_ready); non_starv.append(is_ns)
    PB = torch.tensor(np.stack(PBl), dtype=torch.float32)
    MASK = torch.tensor(np.stack(MASKl), dtype=torch.bool)
    # In real arena states, treat any non-eat state as non-reach for eager/caut targets
    # unless contact/push is valid in MASK
    app_i, push_i = VERBS.index("approach"), VERBS.index("push")
    wait_i, ret_i = VERBS.index("wait"), VERBS.index("retreat")
    eager = torch.zeros_like(PB)
    eager[:, app_i] = 1.0
    eager[:, push_i] = 0.5
    eager = (eager * MASK.float())
    eager = eager / eager.sum(dim=1, keepdim=True).clamp_min(1.0)
    caut = torch.zeros_like(PB)
    caut[:, wait_i] = 1.0
    caut[:, ret_i] = 1.0
    caut = (caut * MASK.float())
    caut = caut / caut.sum(dim=1, keepdim=True).clamp_min(1.0)
    return {
        "Q": torch.tensor(np.stack(Ql), dtype=torch.float32),
        "BL": torch.tensor(np.stack(BLl), dtype=torch.float32),
        "DVM": torch.tensor(np.stack(DVMl), dtype=torch.float32),
        "MASK": MASK,
        "PB": PB,
        "logPB": torch.log(PB.clamp_min(1e-8)),
        "B4": torch.tensor(np.stack(B4l), dtype=torch.float32),
        "CT": torch.tensor(np.stack(CTl), dtype=torch.float32),
        "EAT": torch.tensor(eat_ready, dtype=torch.bool),
        "NS": torch.tensor(non_starv, dtype=torch.bool),
        "Q_pos": 0.40 * PB + 0.60 * eager,
        "Q_neg": 0.35 * PB + 0.65 * caut,
    }


def train_beh_repaired(module: GRUAffectWorkspace, dev_records: List[Dict[str, Any]],
                       seqs: List[Dict[str, Any]], W: torch.Tensor,
                       replay: Optional[Dict[int, List[Dict[str, Any]]]] = None,
                       epochs: int = 250, lr: float = 8e-3, seed: int = TRAIN_SEED,
                       n_neut_per_epoch: int = 48, n_ctx: int = 48) -> List[float]:
    """Behavior-supervised repair on DEV ONLY.

    - Behavior sequences (synthetic POS/NEG arms + real DEV natural_pos/neg):
      CE to ecological Q_pos/Q_neg on non-starving DEV grid contexts + strong
      KL(P||P_base) anchors on hungry+reach / hungry+far (EAT protection).
    - Neutral sequences: up to 16 FIXED canonical/synth neutral sequences
      (canon NEU_ZERO / NEU_FREQ arms + synth alw) in EVERY epoch + 48 sampled real
      DEV neutral windows per epoch, with PER-TIMESTEP KL(P_affect || P_base) +
      ||delta_q||^2 + ||h_t||^2 on DEV grid contexts.
    - Auxiliary valence head on discounted label return.
    """
    (Q, BL, DVM, MASK, PB, B4, CT, NS, HR, HF, phys, dist) = grid_tensors(dev_records)
    C = Q.shape[0]
    Q_pos, Q_neg = ecological_targets(PB, MASK, dist)
    logPB = torch.log(PB.clamp_min(1e-8))
    rng = np.random.RandomState(seed)
    beh_seqs = [s for s in seqs if s["label"] != 0.0]
    neu_seqs = [s for s in seqs if s["label"] == 0.0]
    synth_neu = [s for s in neu_seqs if s["kind"].startswith("synth")]
    real_neu = [s for s in neu_seqs if s["kind"].startswith("real")]
    canon_neu = [s for s in synth_neu if s["kind"] != "synth_neutral_alw"]
    other_synth = [s for s in synth_neu if s["kind"] == "synth_neutral_alw"]
    pick_other = np.random.RandomState(seed + 2).permutation(len(other_synth))[:max(0, 16 - len(canon_neu))]
    fixed_synth_neu = canon_neu + [other_synth[i] for i in pick_other]
    W_KL, W_DQ, W_H, W_HR, W_VAL, GAM = 8.0, 0.15, 0.15, 6.0, 0.5, 0.9
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    history: List[float] = []
    for epoch in range(epochs):
        idx = rng.permutation(len(real_neu))[:n_neut_per_epoch]
        batch = beh_seqs + fixed_synth_neu + [real_neu[i] for i in idx]
        opt.zero_grad()
        total = torch.zeros(())
        for s in batch:
            u = torch.tensor(s["u"], dtype=torch.float32)
            T = u.shape[0]
            h = torch.zeros(1, module.hidden)
            lats = []
            for t in range(T):
                h = module.step_latent(h, u[t:t + 1])
                lats.append(h)
            latents = torch.cat(lats, dim=0)                       # [T, hidden]
            if s["label"] != 0.0:
                dq = module.delta_q(latents[-1:].expand(C, -1), Q, B4, CT)
                ld = dq @ W.T                                      # [C, 6]
                P = masked_softmax(BL + DVM + ld, MASK)
                logP = torch.log(P.clamp_min(1e-8))
                tgt = Q_pos if s["label"] > 0 else Q_neg
                l_beh = -(tgt[NS] * logP[NS]).sum(1).mean()
                kl = (P * (logP - logPB)).sum(1)
                total = total + l_beh + 10.0 * kl[HR].mean() + 4.0 * kl[HF].mean()
            else:
                cidx = torch.tensor(rng.permutation(C)[:n_ctx])
                Tc = int(cidx.numel())
                Qs, BLs, DVMs = Q[cidx], BL[cidx], DVM[cidx]
                MASKs = MASK[cidx].unsqueeze(0).expand(T, Tc, 6).reshape(T * Tc, 6)
                B4s, CTs = B4[cidx], CT[cidx]
                HRs = HR[cidx]
                Hb = latents.unsqueeze(1).expand(T, Tc, module.hidden).reshape(T * Tc, -1)
                Qb = Qs.unsqueeze(0).expand(T, Tc, -1).reshape(T * Tc, -1)
                B4b = B4s.unsqueeze(0).expand(T, Tc, -1).reshape(T * Tc, -1)
                CTb = CTs.unsqueeze(0).expand(T, Tc, -1).reshape(T * Tc, -1)
                dq = module.delta_q(Hb, Qb, B4b, CTb)              # [T*Tc, d_model]
                ld = dq @ W.T                                      # [T*Tc, 6]
                base = (BLs + DVMs).unsqueeze(0).expand(T, Tc, 6).reshape(T * Tc, 6)
                P = masked_softmax(base + ld, MASKs)
                logP = torch.log(P.clamp_min(1e-8))
                logPBs = logPB[cidx].unsqueeze(0).expand(T, Tc, 6).reshape(T * Tc, 6)
                kl = (P * (logP - logPBs)).sum(1).view(T, Tc)
                l_id = W_KL * kl.mean() + W_DQ * (dq ** 2).mean() + W_H * (Hb ** 2).mean()
                if bool(HRs.any()):
                    l_id = l_id + W_HR * kl[:, HRs].mean()
                total = total + l_id
            labels = s.get("labels") or [s["label"]] * T
            tgts = [sum(GAM ** (j - t - 1) * float(labels[j]) for j in range(t + 1, T))
                    for t in range(T)]
            l_val = torch.zeros(())
            for t in range(T):
                v = module.val(latents[t:t + 1])[0, 0]
                l_val = l_val + (v - float(tgts[t])) ** 2
            total = total + W_VAL * (l_val / max(1, T))
        total.backward()
        opt.step()
        history.append(float(total.item()))
        if epoch % 50 == 0 or epoch == epochs - 1:
            print(f"    [train gru_beh_repaired] epoch {epoch} loss={float(total.item()):.4f}",
                  flush=True)
    return history


def unroll_named_hist(module: nn.Module, arm: str) -> torch.Tensor:
    u_seq = torch.tensor(np.stack([u_from_step(HIST_STEPS[s]) for s in CANON_HIST[arm]]),
                         dtype=torch.float32)
    with torch.no_grad():
        return unroll_u(module, u_seq)[-1:]


def dev_grid_metrics(module: nn.Module, dev_records: List[Dict[str, Any]],
                     W: torch.Tensor) -> Dict[str, Any]:
    """DEV-only grid verification: POS vs NEG_REAL active shift (non-starving),
    hungry+reach P(eat) ratio per arm, and per-arm mean|dP| vs base."""
    shifts, eat_ratios, neu_dp = [], [], []
    arm_dp: Dict[str, List[float]] = {a: [] for a in EVAL_ARMS}
    for r in dev_records:
        q = torch.tensor(r["q"], dtype=torch.float32).unsqueeze(0)
        bl = torch.tensor(r["base_logits"], dtype=torch.float32).unsqueeze(0)
        dvm = torch.tensor(r["dvm"], dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(r["mask"], dtype=torch.bool).unsqueeze(0)
        b4 = torch.tensor(r["body4"], dtype=torch.float32).unsqueeze(0)
        ct = torch.tensor([[r["contact"]]], dtype=torch.float32)
        pb = _pvec(r["P_base"])
        P: Dict[str, np.ndarray] = {}
        for arm in EVAL_ARMS:
            h = unroll_named_hist(module, arm)
            with torch.no_grad():
                ld = module.delta_q(h, q, b4, ct) @ W.T
                P[arm] = masked_softmax(bl + dvm + ld, mask)[0].numpy()
        if r["phys"] in ("moderate", "satiated"):
            shifts.append(float(P["POS"][ACTIVE_IDX].sum() - P["NEG_REAL"][ACTIVE_IDX].sum()))
        if r["phys"] == "hungry" and r["dist"] == "reach":
            for arm in EVAL_ARMS:
                if pb[EAT_IDX] > 0:
                    eat_ratios.append(float(P[arm][EAT_IDX] / pb[EAT_IDX]))
        for arm in EVAL_ARMS:
            arm_dp[arm].append(float(np.mean(np.abs(P[arm] - pb))))
    return {
        "pos_vs_neg_real_active_shift_nonstarving_mean": float(np.mean(shifts)) if shifts else None,
        "pos_vs_neg_real_active_shift_nonstarving_min": float(np.min(shifts)) if shifts else None,
        "hungry_reach_eat_ratio_mean": float(np.mean(eat_ratios)) if eat_ratios else None,
        "hungry_reach_eat_ratio_min": float(np.min(eat_ratios)) if eat_ratios else None,
        "mean_abs_dP_vs_base_by_arm": {a: float(np.mean(v)) for a, v in arm_dp.items()},
        "n_nonstarving_conditions": len(shifts),
    }


def neutral_stream_metric(module: nn.Module, corpus: Dict[str, Any],
                          replay: Dict[int, List[Dict[str, Any]]], W: torch.Tensor,
                          len_lo: int = 10, len_hi: int = 20) -> Dict[str, Any]:
    """Real DEV natural_neutral streams of length len_lo..len_hi: unroll from h=0 over
    the stream, compare armed per-tick probs vs frozen base probs on the replayed
    DEV tick observations. Reports mean|dP| per stream."""
    per_stream: List[float] = []
    for w in corpus["worlds"]:
        if w["split"] != "dev":
            continue
        assert_dev_seed(w["seed"])
        arr = world_tick_arrays(w)
        feats = replay[w["seed"]]
        for seg in w["segments"]["natural_neutral"]:
            s, e = seg["start"], seg["end"]
            L = e - s
            if not (len_lo <= L <= len_hi):
                continue
            u_seq = torch.tensor(arr["u"][s:e], dtype=torch.float32)
            h = torch.zeros(1, module.hidden)
            dps: List[float] = []
            with torch.no_grad():
                for t in range(L):
                    h = module.step_latent(h, u_seq[t:t + 1])
                    ft = feats[s + t]
                    q = torch.tensor(ft["q"], dtype=torch.float32).unsqueeze(0)
                    bl = torch.tensor(ft["base_logits"], dtype=torch.float32).unsqueeze(0)
                    dvm = torch.tensor(ft["dvm"], dtype=torch.float32).unsqueeze(0)
                    mask = torch.tensor(ft["mask"], dtype=torch.bool).unsqueeze(0)
                    b4 = torch.tensor(ft["body4"], dtype=torch.float32).unsqueeze(0)
                    ct = torch.tensor([[ft["contact"]]], dtype=torch.float32)
                    ld = module.delta_q(h, q, b4, ct) @ W.T
                    P = masked_softmax(bl + dvm + ld, mask)[0].numpy()
                    dps.append(float(np.mean(np.abs(P - _pvec(ft["P_base"])))))
            per_stream.append(float(np.mean(dps)))
    return {
        "n_streams_len_%d_%d" % (len_lo, len_hi): len(per_stream),
        "mean_abs_dP_over_streams": float(np.mean(per_stream)) if per_stream else None,
        "max_abs_dP_over_streams": float(np.max(per_stream)) if per_stream else None,
        "per_stream": per_stream,
    }


def zero_state_identity(brain: Any, module: GRUAffectWorkspace,
                        sample_feat: Dict[str, Any]) -> Dict[str, Any]:
    """Exact zero-state identity: delta_q(zeros) == 0.0 exact + armed zero-state
    probs bit-identical to frozen base probs."""
    h0 = torch.zeros(1, module.hidden)
    q0 = torch.tensor(sample_feat["q"], dtype=torch.float32).unsqueeze(0)
    b40 = torch.tensor(sample_feat["body4"], dtype=torch.float32).unsqueeze(0)
    ct0 = torch.tensor([[sample_feat["contact"]]], dtype=torch.float32)
    with torch.no_grad():
        dq0 = module.delta_q(h0, q0, b40, ct0)
    max_abs = float(dq0.abs().max())
    brain.memory_bank = None
    obs = sample_feat["obs"]
    base = extract_features(brain, obs, explicit_memories=[])
    ctrl = AffectController("gru", module)
    ctrl.reset()
    p = armed_probs(brain, ctrl, obs, explicit_memories=[])
    bit_identical = (p["post_mask_verb_probabilities"] == base["P_base"])
    max_dP = max(abs(p["post_mask_verb_probabilities"][v] - base["P_base"][v]) for v in VERBS)
    return {
        "delta_q_zeros_max_abs": max_abs,               # must be exactly 0.0
        "delta_q_zeros_exact_zero": bool(max_abs == 0.0),
        "mechanism": "proj = nn.Linear(latent_dim, d_model, bias=False) -> proj(0)==0 "
                     "bit-exactly; delta_q(0) = sigmoid(gate(...)) * 0 == 0.0 exactly",
        "armed_zero_state_bit_identical": bool(bit_identical),
        "armed_zero_state_max_abs_dP": float(max_dP),   # must be 0.0
    }


# --- Model B: gru_pred_pure (Task 3 pure outcome prediction) ---------------------------


def build_dev_world_tensors(corpus: Dict[str, Any]) -> List[Dict[str, Any]]:
    worlds = []
    for w in corpus["worlds"]:
        if w["split"] != "dev":
            continue
        assert_dev_seed(w["seed"])
        arr = world_tick_arrays(w)
        n = arr["n"]
        r_next = np.concatenate([arr["reward"][1:], [0.0]])
        dh_next = np.concatenate([arr["d_hunger"][1:], [0.0]])
        de_next = np.concatenate([arr["d_energy"][1:], [0.0]])
        rej_next = np.concatenate([arr["rejected"][1:].astype(np.float64), [0.0]])
        worlds.append({"seed": w["seed"], "arr": arr, "r_next": r_next,
                       "relief_next": np.stack([-dh_next, de_next], axis=1),  # (-dH, dE)
                       "rej_next": rej_next, "G_future": arr["G_future"]})
    return worlds


def train_pred_pure(worlds: List[Dict[str, Any]], epochs: int = 400, lr: float = 5e-3,
                    seed: int = TRAIN_SEED) -> Tuple[OutcomePredictor, List[float]]:
    """Train nn.GRUCell(7,8) + outcome heads on REAL DEV worlds ONLY, predicting
    environment outcomes from u_{<=t}. ZERO action/policy labels.
    V-head target: G_future[t] = strictly FUTURE discounted reward AFTER tick t
    (sum_{k>=1} GAMMA**(k-1) r_{t+k}, gamma=0.85, RAW unnormalized scale), trained
    on t = 0..T-2 ONLY (next_mask) so reward[t] never leaks into the V target."""
    torch.manual_seed(seed)
    mod = OutcomePredictor(input_dim=7, latent_dim=8, seed=seed)
    U = torch.tensor(np.stack([w["arr"]["u"] for w in worlds]), dtype=torch.float32)      # [B,T,7]
    B, T, _ = U.shape
    R = torch.tensor(np.stack([w["r_next"] for w in worlds]), dtype=torch.float32)        # [B,T]
    REL = torch.tensor(np.stack([w["relief_next"] for w in worlds]), dtype=torch.float32) # [B,T,2]
    REJ = torch.tensor(np.stack([w["rej_next"] for w in worlds]), dtype=torch.float32)    # [B,T]
    GF = torch.tensor(np.stack([w["G_future"] for w in worlds]), dtype=torch.float32)     # [B,T], nan at last tick
    next_mask = torch.zeros(B, T, dtype=torch.bool)
    next_mask[:, :-1] = True                                                # t = 0..T-2
    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    history: List[float] = []
    for epoch in range(epochs):
        opt.zero_grad()
        H = unroll_u_batch(mod, U)                                          # [B,T,8]
        heads = mod.heads(H.reshape(-1, mod.hidden))
        r_p = heads["r_next"].view(B, T)
        rel_p = heads["relief_next"].view(B, T, 2)
        rej_l = heads["rej_next_logit"].view(B, T)
        v_p = heads["V"].view(B, T)
        l_r = F.mse_loss(r_p[next_mask], R[next_mask])
        l_rel = F.mse_loss(rel_p[next_mask], REL[next_mask])
        l_rej = F.binary_cross_entropy_with_logits(rej_l[next_mask], REJ[next_mask])
        # V head on strictly-future target only (t = 0..T-2): v_p must NOT see reward[t]
        # in its regression target, otherwise G_t leaks r_t through the label.
        l_v = F.mse_loss(v_p[next_mask], GF[next_mask])                      # t = 0..T-2, raw scale
        loss = l_r + l_rel + l_rej + 0.5 * l_v
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"    [train gru_pred_pure] epoch {epoch} loss={float(loss.item()):.5f} "
                  f"(r={float(l_r.detach()):.5f} rel={float(l_rel.detach()):.5f} rej={float(l_rej.detach()):.5f} "
                  f"V={float(l_v.detach()):.5f})", flush=True)
    return mod, history


# --- Model C: gru_pred_util (Task 3 consequence-grounded readout) -----------------------


def build_util_tick_tensors(replay: Dict[int, List[Dict[str, Any]]], corpus: Dict[str, Any],
                            pred: OutcomePredictor):
    """Per-tick DEV training tensors for the consequence-grounded readout.

    Decision at tick t uses h_{t-1} (latent after u_{t-1}, h_{-1} = 0) -- exactly the
    online AffectController convention. Base logits come from the frozen brain on the
    replayed DEV tick observations. Advantage A_t = realized step utility
    (reward + hunger relief + 0.5*dE - 0.5*rejection) minus the DEV mean baseline
    utility, standardized. NO hardcoded POS->approach/push or NEG->wait/retreat
    targets anywhere."""
    Ql, BLl, DVMl, MASKl, PBl, B4l, CTl, VERBl, UTILl, NEUl, HPREVl, Gl = [], [], [], [], [], [], [], [], [], [], [], []
    utilities = []
    per_world = []
    for w in corpus["worlds"]:
        if w["split"] != "dev":
            continue
        assert_dev_seed(w["seed"])
        arr = world_tick_arrays(w)
        feats = replay[w["seed"]]
        n = arr["n"]
        with torch.no_grad():
            H = unroll_u_batch(pred, torch.tensor(arr["u"], dtype=torch.float32).unsqueeze(0))[0]  # [T,8]
        h_prev = torch.cat([torch.zeros(1, pred.hidden), H[:-1]], dim=0)    # [T,8]
        utility = (arr["reward"] + (-arr["d_hunger"]) + 0.5 * arr["d_energy"]
                   - 0.5 * arr["rejected"].astype(np.float64))
        # neutral tick flags: inside natural_neutral segments or clean windows
        neu = np.zeros(n, dtype=bool)
        for seg in w["segments"]["natural_neutral"]:
            neu[seg["start"]:seg["end"]] = True
        for (s, e) in clean_windows(arr, max_len=20):
            neu[s:e] = True
        per_world.append({"seed": w["seed"], "feats": feats, "arr": arr, "h_prev": h_prev,
                          "utility": utility, "neu": neu})
        utilities.append(utility)
    all_u = np.concatenate(utilities)
    base_mean = float(all_u.mean())
    base_std = float(all_u.std()) + 1e-8
    for pw in per_world:
        feats, arr, n = pw["feats"], pw["arr"], pw["arr"]["n"]
        A = (pw["utility"] - base_mean) / base_std
        A = np.clip(A, -3.0, 3.0).astype(np.float32)
        for t in range(n):
            ft = feats[t]
            Ql.append(ft["q"]); BLl.append(ft["base_logits"]); DVMl.append(ft["dvm"])
            MASKl.append(ft["mask"]); PBl.append(_pvec(ft["P_base"]))
            B4l.append(ft["body4"]); CTl.append([ft["contact"]])
            VERBl.append(VERBS.index(arr["executed"][t]))
            UTILl.append(A[t]); NEUl.append(bool(pw["neu"][t]))
            HPREVl.append(pw["h_prev"][t].numpy()); Gl.append(arr["G"][t])
    return {
        "Q": torch.tensor(np.stack(Ql), dtype=torch.float32),
        "BL": torch.tensor(np.stack(BLl), dtype=torch.float32),
        "DVM": torch.tensor(np.stack(DVMl), dtype=torch.float32),
        "MASK": torch.tensor(np.stack(MASKl), dtype=torch.bool),
        "PB": torch.tensor(np.stack(PBl), dtype=torch.float32),
        "B4": torch.tensor(np.stack(B4l), dtype=torch.float32),
        "CT": torch.tensor(np.stack(CTl), dtype=torch.float32),
        "VERB": torch.tensor(np.array(VERBl), dtype=torch.long),
        "A": torch.tensor(np.array(UTILl), dtype=torch.float32),
        "NEU": torch.tensor(np.array(NEUl), dtype=torch.bool),
        "HPREV": torch.stack([torch.tensor(x, dtype=torch.float32) for x in HPREVl]),
        "G": torch.tensor(np.array(Gl), dtype=torch.float32),
        "utility_baseline_mean": base_mean,
        "utility_baseline_std": base_std,
    }


def train_pred_util(module: GRUAffectWorkspace, pred: OutcomePredictor,
                    dev_records: List[Dict[str, Any]], tick_tensors: Dict[str, torch.Tensor],
                    seqs: List[Dict[str, Any]], W: torch.Tensor,
                    epochs: int = 300, lr: float = 5e-3, seed: int = TRAIN_SEED + 1) -> List[float]:
    """Freeze GRUCell(7,8) from gru_pred_pure (h_t == h_pred strictly); learn ONLY
    the delta_q readout (gate + proj, proj bias=False) from REALIZED DEV step
    consequences: advantage-weighted behavioral cloning on real DEV ticks
    (-A_t * log P_affect(executed_t | ctx_t, h_{t-1})), gated neutral identity
    (KL + ||delta_q||^2 when ||h_pred|| is small), hungry+reach EAT-protection
    anchors on the DEV grid, and a light value-head fit. NO manual action targets."""
    module.gru.load_state_dict(pred.gru.state_dict())
    for p in module.gru.parameters():
        p.requires_grad_(False)
    (Q, BL, DVM, MASK, PB, B4, CT, NS, HR, HF, phys, dist) = grid_tensors(dev_records)
    logPB = torch.log(PB.clamp_min(1e-8))
    t = tick_tensors
    logPBl = torch.log(t["PB"].clamp_min(1e-8))
    # grid anchor histories: canonical arms + a sample of training-sequence finals
    with torch.no_grad():
        anchor_hs = [unroll_named_hist(pred, arm) for arm in EVAL_ARMS]
        neu_anchor_hs = [unroll_named_hist(pred, arm) for arm in ("NEU_ZERO", "NEU_FREQ") if arm in CANON_HIST]
        rng = np.random.RandomState(seed)
        sample = [s for s in seqs if rng.rand() < 0.5][:64]
        for s in sample:
            h_fin = unroll_u(pred, torch.tensor(s["u"], dtype=torch.float32))[-1:]
            anchor_hs.append(h_fin)
            if s["label"] == 0.0 and len(neu_anchor_hs) < 12:
                neu_anchor_hs.append(h_fin)
    AH = torch.cat(anchor_hs, dim=0)                                    # [K, 8]
    K = AH.shape[0]
    AH_neu = torch.cat(neu_anchor_hs, dim=0)                            # [Kn, 8]
    Kn = AH_neu.shape[0]
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam([p for p in module.parameters() if p.requires_grad], lr=lr)
    W_POL, W_ID, W_ANCH, W_VAL = 1.0, 8.0, 10.0, 0.1
    history: List[float] = []
    for epoch in range(epochs):
        opt.zero_grad()
        dq = module.delta_q(t["HPREV"], t["Q"], t["B4"], t["CT"])       # [N, d_model]
        ld = dq @ W.T                                                   # [N, 6]
        P = masked_softmax(t["BL"] + t["DVM"] + ld, t["MASK"])
        logP = torch.log(P.clamp_min(1e-8))
        l_pol = -(t["A"] * logP.gather(1, t["VERB"].unsqueeze(1)).squeeze(1)).mean()
        # Full unattenuated neutral identity on real DEV neutral ticks (never zero-gated by ||h||)
        kl_row = (P * (logP - logPBl)).sum(1)
        l_id = (t["NEU"].float() * (kl_row + (dq ** 2).mean(1))).mean()
        # Neutral anchor over ALL DEV grid contexts for canonical & neutral stream latents
        dq_n = module.delta_q(AH_neu.unsqueeze(1).expand(Kn, Q.shape[0], -1).reshape(Kn * Q.shape[0], -1),
                              Q.unsqueeze(0).expand(Kn, Q.shape[0], -1).reshape(Kn * Q.shape[0], -1),
                              B4.unsqueeze(0).expand(Kn, Q.shape[0], -1).reshape(Kn * Q.shape[0], -1),
                              CT.unsqueeze(0).expand(Kn, Q.shape[0], -1).reshape(Kn * Q.shape[0], -1))
        ld_n = dq_n @ W.T
        base_n = (BL + DVM).unsqueeze(0).expand(Kn, Q.shape[0], 6).reshape(Kn * Q.shape[0], 6)
        MASK_n = MASK.unsqueeze(0).expand(Kn, Q.shape[0], 6).reshape(Kn * Q.shape[0], 6)
        P_n = masked_softmax(base_n + ld_n, MASK_n)
        logP_n = torch.log(P_n.clamp_min(1e-8))
        kl_n = (P_n * (logP_n - logPB.unsqueeze(0).expand(Kn, Q.shape[0], 6).reshape(Kn * Q.shape[0], 6))).sum(1)
        l_id = l_id + kl_n.mean() + 0.1 * (dq_n ** 2).mean()
        # hungry+reach / hungry+far EAT-protection anchors over the DEV grid
        dq_a = module.delta_q(AH.unsqueeze(1).expand(K, Q.shape[0], -1).reshape(K * Q.shape[0], -1),
                              Q.unsqueeze(0).expand(K, Q.shape[0], -1).reshape(K * Q.shape[0], -1),
                              B4.unsqueeze(0).expand(K, Q.shape[0], -1).reshape(K * Q.shape[0], -1),
                              CT.unsqueeze(0).expand(K, Q.shape[0], -1).reshape(K * Q.shape[0], -1))
        ld_a = dq_a @ W.T
        base_a = (BL + DVM).unsqueeze(0).expand(K, Q.shape[0], 6).reshape(K * Q.shape[0], 6)
        MASK_a = MASK.unsqueeze(0).expand(K, Q.shape[0], 6).reshape(K * Q.shape[0], 6)
        P_a = masked_softmax(base_a + ld_a, MASK_a)
        logP_a = torch.log(P_a.clamp_min(1e-8))
        kl_a = (P_a * (logP_a - logPB.unsqueeze(0).expand(K, Q.shape[0], 6).reshape(K * Q.shape[0], 6))).sum(1).view(K, -1)
        l_anch = 10.0 * kl_a[:, HR].mean() + 4.0 * kl_a[:, HF].mean()
        l_val = F.mse_loss(module.val(t["HPREV"]).squeeze(1), t["G"])
        loss = W_POL * l_pol + W_ID * l_id + W_ANCH * l_anch + W_VAL * l_val
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"    [train gru_pred_util] epoch {epoch} loss={float(loss.item()):.5f} "
                  f"(pol={float(l_pol.detach()):.5f} id={float(l_id.detach()):.5f} "
                  f"anch={float(l_anch.detach()):.5f})",
                  flush=True)
    return history


# --- Task 6: incremental information probes (read-only, after freeze) ------------------


def fit_ridge(X: np.ndarray, y: np.ndarray, l2: float = 1.0):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
    A = Xb.T @ Xb
    A[:-1, :-1] += l2 * np.eye(Xb.shape[1] - 1)
    w = np.linalg.solve(A + 1e-8 * np.eye(Xb.shape[1]), Xb.T @ y)
    return w, mu, sd


def ridge_predict(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
    return Xb @ w


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


L2_GRID: List[float] = [0.1, 1.0, 10.0, 50.0, 200.0]


def select_l2_dev(X: np.ndarray, y: np.ndarray, wids: np.ndarray,
                  kind: str, n_folds: int = 4) -> Tuple[float, float]:
    """Pick the L2 per feature-set & target by 4-fold CV GROUPED BY WORLD on
    DEV_SEEDS ONLY. Regression optimizes pooled out-of-fold R^2; classification
    pooled out-of-fold log-loss. REAL_CONFIRM is never read here -- it stays a
    strictly read-only evaluation after L2 is chosen on DEV."""
    seeds = sorted({int(s) for s in wids})
    fold_of = {s: i % n_folds for i, s in enumerate(seeds)}
    folds = np.array([fold_of[int(s)] for s in wids])
    best_l2 = L2_GRID[0]
    best_m = -np.inf if kind == "reg" else np.inf
    for l2 in L2_GRID:
        oof = np.zeros(len(y), dtype=np.float64)
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            if not va.any() or not tr.any():
                continue
            if kind == "reg":
                w, mu, sd = fit_ridge(X[tr], y[tr], l2=l2)
                oof[va] = ridge_predict(X[va], w, mu, sd)
            else:
                w, mu, sd = fit_logistic_ridge(X[tr], y[tr], l2=l2)
                oof[va] = probe_scores(X[va], w, mu, sd)
        if kind == "reg":
            m = r2_score(y, oof)
            m = -np.inf if np.isnan(m) else m
            if m > best_m:
                best_l2, best_m = l2, m
        else:
            p = 1.0 / (1.0 + np.exp(-np.clip(oof, -30.0, 30.0)))
            eps = 1e-12
            m = -float(np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
            if m < best_m:
                best_l2, best_m = l2, m
    return best_l2, float(best_m)


def unroll_stream_latents(kind: str, module: nn.Module, u_seq: np.ndarray) -> np.ndarray:
    """Per-tick latent stream [T, D] for probe features."""
    u = torch.tensor(u_seq, dtype=torch.float32)
    if kind == "ema":
        state = (torch.zeros(1), torch.zeros(1))
        lats = []
        with torch.no_grad():
            for t in range(u.shape[0]):
                state, _ = module.step_latent(state, u[t:t + 1])
                lats.append(torch.stack([state[0], state[1]], dim=1))  # [1, 2]
        return torch.cat(lats, dim=0).numpy()
    with torch.no_grad():
        return unroll_u(module, u).numpy()


FEATURE_SETS: Dict[str, List[str]] = {
    "B_phys": ["body4"],
    "B_phys_act": ["body4", "last_verb", "last_rej"],
    "B_decayed_rew": ["body4", "last_verb", "last_rej", "decayed"],
    "B_decayed_rew+h_ema": ["body4", "last_verb", "last_rej", "decayed", "h_ema"],
    "B_decayed_rew+h_gru_old": ["body4", "last_verb", "last_rej", "decayed", "h_gru_old"],
    "B_decayed_rew+h_gru_beh_repaired": ["body4", "last_verb", "last_rej", "decayed", "h_gru_beh_repaired"],
    "B_decayed_rew+h_pred": ["body4", "last_verb", "last_rej", "decayed", "h_pred"],
    "h_pred": ["h_pred"],
}
REG_TARGETS = ["r_next", "V_t", "G_future", "dh_next"]
CLF_TARGETS = ["rej_next", "seg_pos_vs_neg", "seg_pos_vs_neu", "seg_neg_vs_neu"]


def world_probe_rows(w: Dict[str, Any], hstreams: Dict[str, np.ndarray]) -> Dict[str, Any]:
    arr = world_tick_arrays(w)
    n = arr["n"]
    # Features at index t are aligned to the EXACT post-tick-t timestamp, matching
    # h_t (which has just consumed u_t) and decayed[t] (which includes reward[t]):
    # body_after[t], one-hot executed[t], rejected[t], decayed (tau=3,10 through t).
    comp: Dict[str, np.ndarray] = {
        "body4": arr["body4_after"],
        "last_verb": np.zeros((n, 6), dtype=np.float32),
        "last_rej": np.zeros((n, 1), dtype=np.float32),
        "decayed": np.zeros((n, 2), dtype=np.float32),
    }
    for t in range(n):
        vi = VERBS.index(arr["executed"][t])
        comp["last_verb"][t, vi] = 1.0
        comp["last_rej"][t, 0] = float(arr["rejected"][t])
    dr3 = 0.0
    dr10 = 0.0
    for t in range(n):
        dr3 = arr["reward"][t] + np.exp(-1.0 / 3.0) * dr3
        dr10 = arr["reward"][t] + np.exp(-1.0 / 10.0) * dr10
        comp["decayed"][t, 0] = dr3
        comp["decayed"][t, 1] = dr10
    for name, hs in hstreams.items():
        comp[name] = hs.astype(np.float32)
    # targets
    r_next = np.concatenate([arr["reward"][1:], [np.nan]])
    dh_next = np.concatenate([arr["d_hunger"][1:], [np.nan]])
    rej_next = np.concatenate([arr["rejected"][1:].astype(np.float64), [np.nan]])
    V_t = arr["G"]
    seg_rows: List[Tuple[int, str]] = []
    for label in ("natural_pos", "natural_neg", "natural_neutral"):
        for seg in w["segments"][label]:
            seg_rows.append((seg["end"] - 1, label))
    return {"comp": comp, "r_next": r_next, "dh_next": dh_next, "rej_next": rej_next,
            "V_t": V_t, "G_future": arr["G_future"], "seg_rows": seg_rows, "n": n,
            "seed": w["seed"]}


def build_xy(rows: List[Dict[str, Any]], feat_set: List[str], target: str):
    Xs, ys, wids = [], [], []
    for row in rows:
        comp = row["comp"]
        X = np.concatenate([comp[c] for c in feat_set], axis=1)
        if target in ("r_next", "dh_next", "rej_next", "G_future"):
            valid = ~np.isnan(row[target])
            idx = np.where(valid)[0]
            Xs.append(X[idx]); ys.append(row[target][idx]); wids.append(np.full(len(idx), row["seed"]))
        elif target == "V_t":
            Xs.append(X); ys.append(row["V_t"]); wids.append(np.full(row["n"], row["seed"]))
        else:
            pair = target.split("_vs_")
            lab_map = {"seg_pos": "natural_pos", "seg_neg": "natural_neg", "seg_neu": "natural_neutral",
                       "pos": "natural_pos", "neg": "natural_neg", "neu": "natural_neutral"}
            a, b = lab_map[pair[0]], lab_map[pair[1]]
            pos = [j for j, (_i, lab) in enumerate(row["seg_rows"]) if lab in (a, b)]
            if pos:
                tick_idx = [row["seg_rows"][j][0] for j in pos]
                Xs.append(X[tick_idx])
                ys.append(np.array([1.0 if row["seg_rows"][j][1] == a else 0.0 for j in pos]))
                wids.append(np.full(len(pos), row["seed"]))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(wids)


def run_probes(corpus: Dict[str, Any], d_model: int) -> Dict[str, Any]:
    """Fit regularized linear/logistic Ridge probes ONLY on DEV_SEEDS 301..332;
    evaluate strictly out-of-sample on REAL_CONFIRM_SEEDS 651..666 (read-only,
    after checkpoints frozen). The L2 per feature-set & target is chosen by 4-fold
    grouped-by-world CV on DEV ONLY (pooled DEV-CV R^2 / log-loss over L2_GRID);
    REAL_CONFIRM is used strictly read-only after L2 is selected. Reports held-out
    R^2 / ROC AUC per feature set and per-world paired bootstrap CI95 / Wilcoxon p
    for delta vs B_decayed_rew."""
    dev = [w for w in corpus["worlds"] if w["split"] == "dev"]
    for w in dev:
        assert_dev_seed(w["seed"])
    conf = confirm_worlds(corpus)   # locked gate: REAL_CONFIRM_SEEDS only here

    ema = MultiTimescaleEMAAppraisal(seed=999)
    ema.load_state_dict(torch.load(OLD_CKPTS["ema"], map_location="cpu")); ema.eval()
    gru_old = PhaseDGRU(d_model=d_model, seed=999)
    gru_old.load_state_dict(torch.load(OLD_CKPTS["gru_old"], map_location="cpu")); gru_old.eval()
    beh = GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model, seed=999)
    beh.load_state_dict(torch.load(CKPT_PATHS["gru_beh_repaired"], map_location="cpu")); beh.eval()
    pred = OutcomePredictor(input_dim=7, latent_dim=8, seed=999)
    pred.load_state_dict(torch.load(CKPT_PATHS["gru_pred_pure"], map_location="cpu")); pred.eval()

    def streams_for(w):
        arr = world_tick_arrays(w)
        return {
            "h_ema": unroll_stream_latents("ema", ema, arr["u"]),
            "h_gru_old": unroll_stream_latents("gru", gru_old, arr["u"]),
            "h_gru_beh_repaired": unroll_stream_latents("gru", beh, arr["u"]),
            "h_pred": unroll_stream_latents("gru", pred, arr["u"]),
        }

    dev_rows = [world_probe_rows(w, streams_for(w)) for w in dev]
    conf_rows = [world_probe_rows(w, streams_for(w)) for w in conf]

    overall: Dict[str, Any] = {}
    per_world: Dict[str, Any] = {}
    for fs_name, fs in FEATURE_SETS.items():
        overall[fs_name] = {}
        per_world[fs_name] = {}
        for target in REG_TARGETS + CLF_TARGETS:
            Xd, yd, wd = build_xy(dev_rows, fs, target)
            Xc, yc, wc = build_xy(conf_rows, fs, target)
            if target in REG_TARGETS:
                l2, cv_r2 = select_l2_dev(Xd, yd, wd, kind="reg")
                w, mu, sd = fit_ridge(Xd, yd, l2=l2)
                yhat = ridge_predict(Xc, w, mu, sd)
                overall[fs_name][target] = {"metric": "R2", "value": r2_score(yc, yhat),
                                            "l2_selected_dev_cv": l2,
                                            "dev_cv_pooled_R2": cv_r2,
                                            "n_train": int(len(yd)), "n_test": int(len(yc))}
                # per-world R^2
                pw: Dict[int, float] = {}
                for seed in np.unique(wc):
                    m = wc == seed
                    s = r2_score(yc[m], yhat[m])
                    if not np.isnan(s):
                        pw[int(seed)] = s
                per_world[fs_name][target] = pw
            else:
                if len(np.unique(yc)) < 2 or len(np.unique(yd)) < 2:
                    overall[fs_name][target] = {"metric": "roc_auc", "value": None,
                                                "note": "degenerate classes"}
                    per_world[fs_name][target] = {}
                    continue
                l2, cv_ll = select_l2_dev(Xd, yd, wd, kind="clf")
                w, mu, sd = fit_logistic_ridge(Xd, yd, l2=l2)
                s = probe_scores(Xc, w, mu, sd)
                overall[fs_name][target] = {"metric": "roc_auc", "value": roc_auc(yc, s),
                                            "l2_selected_dev_cv": l2,
                                            "dev_cv_pooled_logloss": cv_ll,
                                            "n_train": int(len(yd)), "n_test": int(len(yc)),
                                            "n_pos_test": int((yc == 1).sum())}
                pw = {}
                for seed in np.unique(wc):
                    m = wc == seed
                    if len(np.unique(yc[m])) == 2:
                        pw[int(seed)] = roc_auc(yc[m], s[m])
                per_world[fs_name][target] = pw

    # paired deltas vs B_decayed_rew, per confirm world
    paired: Dict[str, Any] = {}
    for h_name, fs_name in (("h_ema", "B_decayed_rew+h_ema"),
                            ("h_gru_old", "B_decayed_rew+h_gru_old"),
                            ("h_gru_beh_repaired", "B_decayed_rew+h_gru_beh_repaired"),
                            ("h_pred", "B_decayed_rew+h_pred")):
        paired[h_name] = {}
        for target in REG_TARGETS + CLF_TARGETS:
            base_pw = per_world["B_decayed_rew"].get(target, {})
            full_pw = per_world[fs_name].get(target, {})
            seeds = sorted(set(base_pw) & set(full_pw))
            if not seeds:
                paired[h_name][target] = {"note": "no paired worlds"}
                continue
            xb = np.array([base_pw[s] for s in seeds])
            xf = np.array([full_pw[s] for s in seeds])
            d = xf - xb
            paired[h_name][target] = {
                "n_worlds": len(seeds),
                "delta_mean": float(d.mean()),
                "delta_bootstrap_ci95": bootstrap_ci95(list(d), n_boot=20000, seed=1234),
                "wilcoxon": wilcoxon_signed_rank(list(xf), list(xb)),
            }
    return {
        "fit_split": {"dev_seeds": list(V2_DEV_SEEDS), "note": "probes fit ONLY on DEV_SEEDS 301..332"},
        "eval_split": {"real_confirm_seeds": list(REAL_CONFIRM_SEEDS),
                       "note": "read-only out-of-sample evaluation AFTER all checkpoints frozen+saved"},
        "feature_dims": {k: int(sum(world_probe_rows(dev[0], streams_for(dev[0]))["comp"][c].shape[1]
                                    for c in v)) for k, v in FEATURE_SETS.items()},
        "targets": {"regression_R2": REG_TARGETS, "classification_roc_auc": CLF_TARGETS,
                    "V_t_scale": f"raw discounted return gamma={GAMMA}",
                    "G_future_scale": f"strictly future discounted reward AFTER tick t "
                                      f"(gamma={GAMMA}), valid t=0..n-2, no r_t leakage",
                    "feature_alignment": "features at index t are post-tick-t (body_after[t], "
                                         "executed[t], rejected[t], decayed through t), matching h_t"},
        "overall_confirm": overall,
        "per_world_confirm": {fs: {t: {str(k): v for k, v in pw.items()}
                                   for t, pw in per_world[fs].items()}
                              for fs in FEATURE_SETS},
        "paired_delta_vs_B_decayed_rew": paired,
    }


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

    print(f"[affect_1 v2_train_models] repo_root={REPO_ROOT}", flush=True)
    brain, ckpt = load_brain()
    brain.clear_steering()
    brain.motor_adapter.enabled.fill_(True)
    attach_affect_hooks(brain)
    d_model = brain.d_model
    W = brain.verb_head.weight.detach()
    print(f"[affect_1 v2_train_models] brain loaded from {ckpt} d_model={d_model} "
          f"({time.time() - t0:.1f}s)", flush=True)

    corpus = load_corpus()
    print(f"[data] corpus worlds={len(corpus['worlds'])} "
          f"(dev={sum(1 for w in corpus['worlds'] if w['split'] == 'dev')})", flush=True)

    # ---- DEV grid (frozen brain verb_head features on DEV_CUES contexts) ----
    print("[dev] extracting frozen DEV grid features (DEV_CUES only)...", flush=True)
    dev_records, decomp_err = run_dev_grid(brain)
    print(f"[dev] {len(dev_records)} grid conditions, decomp max err={decomp_err:.2e}", flush=True)

    # ---- deterministic DEV replay -> per-tick base features ----
    print("[dev] replaying DEV worlds 301..332 for per-tick frozen base features...", flush=True)
    replay = replay_dev_worlds(ckpt, brain, corpus)
    print(f"[dev] replay done, integrity-checked vs corpus ({time.time() - t0:.1f}s)", flush=True)

    # ---- training sequences (DEV only) ----
    pack = build_training_sequences(corpus)
    seqs = pack["seqs"]
    print(f"[data] training sequences: {pack['counts']} total={len(seqs)}", flush=True)

    # ================= Model A: gru_beh_repaired =================
    print("[model A] training gru_beh_repaired (Task 1 Neutral-Drift Repair, DEV only)...",
          flush=True)
    beh = GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model,
                             seed=TRAIN_SEED)
    beh_hist = train_beh_repaired(beh, dev_records, seqs, W, replay=replay)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(beh.state_dict(), CKPT_PATHS["gru_beh_repaired"])
    beh_frozen = GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model,
                                    seed=999)
    beh_frozen.load_state_dict(torch.load(CKPT_PATHS["gru_beh_repaired"], map_location="cpu"))
    beh_frozen.eval()
    for p in beh_frozen.parameters():
        p.requires_grad_(False)

    zero_id = zero_state_identity(brain, beh_frozen, replay[V2_DEV_SEEDS[0]][0])
    print(f"[model A] zero-state identity: {zero_id}", flush=True)
    assert zero_id["delta_q_zeros_exact_zero"] and zero_id["armed_zero_state_bit_identical"]

    grid_m = dev_grid_metrics(beh_frozen, dev_records, W)
    neu_m = neutral_stream_metric(beh_frozen, corpus, replay, W)
    dev_ver_A = {
        "zero_state_identity": zero_id,
        "grid": grid_m,
        "real_neutral_streams_len_10_20": {k: v for k, v in neu_m.items() if k != "per_stream"},
        "gates": {
            "neutral_mean_abs_dP_le_0.015": bool(neu_m["mean_abs_dP_over_streams"] is not None
                                                  and neu_m["mean_abs_dP_over_streams"] <= 0.015),
            "exact_h0_max_abs_dP_eq_0": bool(zero_id["armed_zero_state_max_abs_dP"] == 0.0),
            "pos_vs_neg_real_active_shift_ge_0.12": bool(
                grid_m["pos_vs_neg_real_active_shift_nonstarving_mean"] is not None
                and grid_m["pos_vs_neg_real_active_shift_nonstarving_mean"] >= 0.12),
            "hungry_reach_eat_ratio_ge_0.98": bool(
                grid_m["hungry_reach_eat_ratio_mean"] is not None
                and grid_m["hungry_reach_eat_ratio_mean"] >= 0.98),
        },
    }
    print(f"[model A] DEV verification: shift={grid_m['pos_vs_neg_real_active_shift_nonstarving_mean']:.4f} "
          f"eat_ratio={grid_m['hungry_reach_eat_ratio_mean']:.4f} "
          f"neutral|dP|={neu_m['mean_abs_dP_over_streams']:.5f} gates={dev_ver_A['gates']}", flush=True)

    # ================= Model B: gru_pred_pure =================
    print("[model B] training gru_pred_pure (Task 3 pure outcome prediction, real DEV only)...",
          flush=True)
    dev_worlds = build_dev_world_tensors(corpus)
    pred, pred_hist = train_pred_pure(dev_worlds)
    torch.save(pred.state_dict(), CKPT_PATHS["gru_pred_pure"])
    pred_frozen = OutcomePredictor(input_dim=7, latent_dim=8, seed=999)
    pred_frozen.load_state_dict(torch.load(CKPT_PATHS["gru_pred_pure"], map_location="cpu"))
    pred_frozen.eval()
    for p in pred_frozen.parameters():
        p.requires_grad_(False)

    # ================= Model C: gru_pred_util =================
    print("[model C] training gru_pred_util (frozen pred GRUCell + consequence-grounded readout)...",
          flush=True)
    util = GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model,
                              seed=TRAIN_SEED + 1)
    tick_tensors = build_util_tick_tensors(replay, corpus, pred_frozen)
    util_hist = train_pred_util(util, pred_frozen, dev_records, tick_tensors, seqs, W)
    torch.save(util.state_dict(), CKPT_PATHS["gru_pred_util"])
    util_frozen = GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model,
                                     seed=998)
    util_frozen.load_state_dict(torch.load(CKPT_PATHS["gru_pred_util"], map_location="cpu"))
    util_frozen.eval()
    for p in util_frozen.parameters():
        p.requires_grad_(False)
    # strict freeze check: h_t == h_pred
    u_check = torch.tensor(world_tick_arrays([w for w in corpus["worlds"] if w["split"] == "dev"][0])["u"],
                           dtype=torch.float32)
    with torch.no_grad():
        h_pred = unroll_u(pred_frozen, u_check)
        h_util = unroll_u(util_frozen, u_check)
    h_identical = bool(torch.equal(h_pred, h_util))
    assert h_identical, "gru_pred_util GRUCell is not strictly frozen to gru_pred_pure"
    zero_id_C = zero_state_identity(brain, util_frozen, replay[V2_DEV_SEEDS[0]][0])
    grid_m_C = dev_grid_metrics(util_frozen, dev_records, W)
    neu_m_C = neutral_stream_metric(util_frozen, corpus, replay, W)
    print(f"[model C] DEV metrics (honest): shift="
          f"{grid_m_C['pos_vs_neg_real_active_shift_nonstarving_mean']:.4f} eat_ratio="
          f"{grid_m_C['hungry_reach_eat_ratio_mean']:.4f} neutral|dP|="
          f"{neu_m_C['mean_abs_dP_over_streams']:.5f} zero={zero_id_C['delta_q_zeros_exact_zero']}",
          flush=True)

    # ================= freeze + unlock, then read-only probes on REAL_CONFIRM =================
    unlock_confirm()
    print("[probes] all 3 checkpoints frozen+saved; running read-only out-of-sample probes on "
          "REAL_CONFIRM_SEEDS 651..666 (fit on DEV 301..332 only)...", flush=True)
    probes = run_probes(corpus, d_model)

    # ---- audit artifact ----
    audit = {
        "experiment": "affect_1.v2_train_models",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": time.time() - t0,
        "environment": {
            "device": "cpu", "torch_version": torch.__version__, "numpy_version": np.__version__,
            "hf_hub_offline": True, "transformers_offline": True,
            "checkpoint_path": str(ckpt),
            "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
            "speech_adapter_path": str(SPEECH_ADAPTER_PATH),
        },
        "seed_hygiene": {
            "training_data": "DEV_CUES + TRAIN_SEED=77 synthetic + DEV_SEEDS 301..332 real worlds only",
            "forbidden_during_training": {k: list(v) for k, v in FORBIDDEN_SEED_RANGES.items()},
            "eval_cues_used_in_training": False,
            "real_confirm_seeds": "651..666 read ONLY by run_probes after unlock_confirm() "
                                  "(all 3 checkpoints frozen+saved on disk)",
            "dev_grid_decomp_max_err": decomp_err,
            "replay_integrity": "replayed DEV worlds match stored corpus exactly on "
                                "executed verb / reward (asserted per tick)",
        },
        "data_counts": pack["counts"],
        "models": {
            "gru_beh_repaired": {
                "ckpt": str(CKPT_PATHS["gru_beh_repaired"]),
                "class": "v2_models.GRUAffectWorkspace(input_dim=7, latent_dim=8, n_verbs=6)",
                "final_loss": beh_hist[-1],
                "loss_sample": beh_hist[::50],
                "dev_verification": dev_ver_A,
            },
            "gru_pred_pure": {
                "ckpt": str(CKPT_PATHS["gru_pred_pure"]),
                "class": "v2_models.OutcomePredictor(nn.GRUCell(7,8) + r/relief/rej/V heads)",
                "action_labels_used": 0,
                "V_t_scale": f"raw (unnormalized) discounted return, gamma={GAMMA}",
                "final_loss": pred_hist[-1],
                "loss_sample": pred_hist[::100],
            },
            "gru_pred_util": {
                "ckpt": str(CKPT_PATHS["gru_pred_util"]),
                "frozen_gru_identical_to_pred_pure": h_identical,
                "readout": "gate + proj(bias=False) trained on realized DEV consequences "
                           "(advantage-weighted BC + gated neutral identity + HR/HF anchors); "
                           "NO manual POS/NEG action targets",
                "final_loss": util_hist[-1],
                "loss_sample": util_hist[::100],
                "zero_state_identity": zero_id_C,
                "dev_metrics_honest": {
                    "grid": grid_m_C,
                    "real_neutral_streams_len_10_20": {k: v for k, v in neu_m_C.items()
                                                       if k != "per_stream"},
                },
            },
        },
        "incremental_information_probes": probes,
    }
    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=1, default=_json_default)
    print(f"[affect_1 v2_train_models] wrote {AUDIT_PATH} ({time.time() - t0:.1f}s)", flush=True)

    # ---- summary ----
    print("\n=== AFFECT-1 V2 train summary (DEV-only training) ===", flush=True)
    g = dev_ver_A["gates"]
    print(f"gru_beh_repaired gates: neutral|dP|<=0.015: {g['neutral_mean_abs_dP_le_0.015']} "
          f"({neu_m['mean_abs_dP_over_streams']:.5f}) | h=0 exact 0: {g['exact_h0_max_abs_dP_eq_0']} "
          f"| POS-NEG shift>=0.12: {g['pos_vs_neg_real_active_shift_ge_0.12']} "
          f"({grid_m['pos_vs_neg_real_active_shift_nonstarving_mean']:.4f}) | "
          f"eat ratio>=0.98: {g['hungry_reach_eat_ratio_ge_0.98']} "
          f"({grid_m['hungry_reach_eat_ratio_mean']:.4f})", flush=True)
    print(f"gru_pred_util honest DEV: shift={grid_m_C['pos_vs_neg_real_active_shift_nonstarving_mean']:.4f} "
          f"eat_ratio={grid_m_C['hungry_reach_eat_ratio_mean']:.4f} "
          f"neutral|dP|={neu_m_C['mean_abs_dP_over_streams']:.5f}", flush=True)
    print("-- incremental info on REAL_CONFIRM (fit on DEV only): paired delta vs B_decayed_rew --",
          flush=True)
    for h_name, per_target in probes["paired_delta_vs_B_decayed_rew"].items():
        for target, r in per_target.items():
            if "delta_mean" not in r:
                continue
            ci = r["delta_bootstrap_ci95"]["ci95"]
            print(f"  +{h_name} | {target}: delta={r['delta_mean']:+.4f} CI95=[{ci[0]:+.4f},{ci[1]:+.4f}] "
                  f"wilcoxon p={r['wilcoxon']['p_two_sided']:.4f} (n={r['n_worlds']})", flush=True)


if __name__ == "__main__":
    main()

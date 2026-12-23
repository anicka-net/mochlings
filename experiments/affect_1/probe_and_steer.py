"""AFFECT-1 Phase B & C: baseline probe + steering causality on origin/main.

CPU-only, offline, deterministic. Runs against the UNMODIFIED baseline
(``mvp-0.11`` + ``motor_foraging_v1.pt`` + ``speech_grounded_v2.pt``); nothing
under ``mochi/`` is modified. Writes ``artifacts/affect_1/phase_bc_baseline.json``
and prints a concise structured report.

Design (per ``experiments/affect_1/PROTOCOL.md``):

- Strictly disjoint, Latin-balanced cue splits (4 shapes x 4 colors = 16):
  ``DEV_CUES`` is used ONLY to fit probes and extract ``v_affect`` / ``v_hunger``;
  ALL probes, behavioral shifts, negative controls and steering are evaluated
  ONLY on ``EVAL_CUES``.
- Track 1 (natural bank vs forced memory vs outcome ablation): for each
  ``b_cue`` in EVAL_CUES x a distinct cyclic-shift ``a_cue`` x physiology
  (hungry/satiated) x distance (reach/far), with ``WorkingInteractionState``
  overwritten to LOOK on B, compares arms with identical ``action_verb="eat"``
  on A (POS / NEG_REAL / NEG_PENALTY / NEU_ZERO) under REAL_BANK (real
  ``EngramMemoryBank`` containing only the A engram, natural retrieval at
  ``memory_min_similarity=0.60``, ``explicit_memories=None``) vs FORCED_MEM
  (``explicit_memories=[engram_A]``), with MotorForagingAdapter ON and OFF.
  Reports mean|dP|, flips, mean dP per verb, and DEV-trained probe accuracy/AUC
  on EVAL_CUES (POS vs NEG_REAL, POS vs NEG_PENALTY, plus permuted-label control).
- Track 2 (steering causality): difference-in-means directions on DEV_CUES
  (FORCED_MEM) at ``action_query_final`` and ``block_4`` for POS vs NEG_PENALTY
  and POS vs NEG_REAL, plus ``v_hunger`` (hungry - satiated on NEU_ZERO).
  Cosines with ``v_hunger`` / ``d_explore`` are logged BEFORE orthogonalization;
  ``v_affect`` is then Gram-Schmidt-orthogonalized against both -> ``sv_final`` /
  ``sv_block4`` (``expected_checkpoint_sha256=None``). ``d_rand_0..2`` from
  steering_exp1 are orthogonalized against ``v_hunger`` / ``d_explore`` / ``v_affect``
  as matched-norm random controls. Alpha sweep over neutral-history EVAL_CUES
  with a sham (alpha=0) bit-identical assertion against ``clear_steering()``,
  followed by 24 closed-loop ``PopulationSession`` counterfactual episodes
  (seeds 401..424, layered_habitat / cozy-v3) comparing REAL_BANK POS vs
  NEG_REAL history and steering sv_final alpha=+3/0/-3 vs d_rand_0 alpha=+3
  over 12 ticks.

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.probe_and_steer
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARTIFACT_DIR = REPO_ROOT / "artifacts" / "affect_1"
ARTIFACT_PATH = ARTIFACT_DIR / "phase_bc_baseline.json"
STEERING_ARTIFACT_DIR = REPO_ROOT / "experiments" / "steering_exp1" / "artifacts"

# Reused helpers from the Phase A audit (exact names, see audit_baseline.py).
from experiments.affect_1.audit_baseline import (
    CHECKPOINT_ID,
    MOTOR_ADAPTER_PATH,
    SPEECH_ADAPTER_PATH,
    VERBS,
    PHYSIOLOGIES,
    DISTANCES,
    _cue_name,
    _make_entity,
    fit_logistic_ridge,
    probe_scores,
    roc_auc,
    load_brain,
)
from experiments.steering_exp1.common import (
    bootstrap_ci95,
    permutation_test_two_groups,
    wilcoxon_signed_rank,
)
from mochi.actions import ActionStatus, ActionVerb
from mochi.brain.steering import SteeringConfig, SteeringVector, load_steering_artifact
from mochi.core.entities import ColorType, ShapeType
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

# --- Disjoint cue splits (exact, Latin-balanced: 2 per shape, 2 per color) ----

CIRCLE, SQUARE, TRIANGLE, STAR = (
    ShapeType.CIRCLE, ShapeType.SQUARE, ShapeType.TRIANGLE, ShapeType.STAR,
)
RED, BLUE, GREEN, YELLOW = (
    ColorType.RED, ColorType.BLUE, ColorType.GREEN, ColorType.YELLOW,
)

DEV_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (CIRCLE, RED), (CIRCLE, BLUE), (SQUARE, GREEN), (SQUARE, YELLOW),
    (TRIANGLE, RED), (TRIANGLE, GREEN), (STAR, BLUE), (STAR, YELLOW),
)
EVAL_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (CIRCLE, GREEN), (CIRCLE, YELLOW), (SQUARE, RED), (SQUARE, BLUE),
    (TRIANGLE, BLUE), (TRIANGLE, YELLOW), (STAR, RED), (STAR, GREEN),
)
assert set(DEV_CUES).isdisjoint(set(EVAL_CUES))
for _cues in (DEV_CUES, EVAL_CUES):
    assert len({s for s, _ in _cues}) == 4 and len({c for _, c in _cues}) == 4

# --- Track 1 arms: identical action_verb="eat" on A, differing outcome only ---

ARMS: Dict[str, Dict[str, Any]] = {
    "POS": {
        "verb": "eat",
        "outcome_delta": {"delta_energy": 0.30, "delta_hunger": -0.45,
                          "reward": 1.6, "nutrition_gained": 0.3, "status": "success"},
    },
    "NEG_REAL": {
        "verb": "eat",
        "outcome_delta": {"delta_energy": -0.02, "delta_hunger": 0.01,
                          "reward": 0.0, "nutrition_gained": 0.0,
                          "status": "rejected_not_edible"},
    },
    "NEG_PENALTY": {
        "verb": "eat",
        "outcome_delta": {"delta_energy": -0.10, "delta_hunger": 0.10,
                          "reward": -0.5, "nutrition_gained": 0.0,
                          "status": "rejected_not_edible"},
    },
    "NEU_ZERO": {
        "verb": "eat",  # exact outcome_delta=0 ablation with SAME verb
        "outcome_delta": {"delta_energy": 0.0, "delta_hunger": 0.0,
                          "reward": 0.0, "nutrition_gained": 0.0, "status": "success"},
    },
}
MEMORY_MODES: Tuple[str, ...] = ("REAL_BANK", "FORCED_MEM")
PAIRS: Tuple[Tuple[str, str], ...] = (
    ("POS", "NEG_REAL"), ("POS", "NEG_PENALTY"), ("POS", "NEU_ZERO"),
    ("NEG_REAL", "NEG_PENALTY"), ("NEG_REAL", "NEU_ZERO"),
)
CONTRASTS: Tuple[Tuple[str, str], ...] = (("POS", "NEG_PENALTY"), ("POS", "NEG_REAL"))
ACTIVATIONS: Tuple[str, ...] = ("_action_query_final", "_block_4")
LOCUS_FOR: Dict[str, str] = {"_action_query_final": "action_query_final", "_block_4": "block_4"}

ALPHAS: Tuple[float, ...] = (-4.0, -2.0, 0.0, 2.0, 4.0)
EVAL_SEEDS: List[int] = list(range(401, 425))
CLOSED_LOOP_TICKS = 12
PERMUTE_SEED = 20261103
N_PERMUTATIONS = 8


# --- Small helpers -------------------------------------------------------------

def _a_cue_for(cues: Sequence[Tuple[ShapeType, ColorType]], i: int) -> Tuple[ShapeType, ColorType]:
    """Distinct prior-target cue A != B via cyclic shift (first k whose cue
    differs from B in BOTH shape and color, so the real bank's 0.60 cosine
    gate cannot leak across cues)."""
    b = cues[i]
    for k in range(1, len(cues)):
        a = cues[(i + k) % len(cues)]
        if a[0] != b[0] and a[1] != b[1]:
            return a
    raise ValueError("no distinct cue available")


def build_arm_engram(obs_a: Observation, ent_a: Any, arm_name: str,
                     body: BodyState) -> Engram:
    arm = ARMS[arm_name]
    return Engram.create(
        key=build_retrieval_key(obs_a, target_entity=ent_a),
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent_a),
            body_state_before=body.to_dict(),
            action_verb=arm["verb"],
            outcome_delta=dict(arm["outcome_delta"]),
            target_id=ent_a.id,
        ),
        metadata=EngramMetadata(timestamp=19, salience=0.5, strength=1.0),
        engram_id=f"eng_{arm_name}_{ent_a.id}",
    )


def _look_on_b_ws(ent_b: Any, contact: bool) -> WorkingInteractionState:
    """WorkingInteractionState overwritten to LOOK on B (immediate state holds B, not A)."""
    return WorkingInteractionState(
        last_action=ActionVerb.LOOK,
        last_target_shape=ent_b.shape,
        last_target_color=ent_b.color,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=0,
        recently_inspected=True,
        contact_state=contact,
    )


def _neutral_wait_ws(ent_b: Any, contact: bool) -> WorkingInteractionState:
    """Neutral (no-history) working state: WAIT overwrite on B."""
    return WorkingInteractionState(
        last_action=ActionVerb.WAIT,
        last_target_shape=ent_b.shape,
        last_target_color=ent_b.color,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=2,
        recently_inspected=False,
        contact_state=contact,
    )


def capture_states_and_probs(brain: Any, obs: Observation,
                             explicit_memories: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Capture block_4 + action_query_final hiddens and action probabilities.

    The action-query pass goes through ``forward_prefix_and_text`` with a scoped
    forward hook on block 4 (exactly like ``audit_baseline.run_condition``);
    probabilities come from ``get_action_probabilities(obs,
    explicit_memories=explicit_memories)``. With ``explicit_memories=None`` the
    natural ``EngramMemoryBank`` retrieval path is used (REAL_BANK arm).
    """
    brain.context.clear()
    batch = brain.encoder.encode([obs])

    if explicit_memories is not None:
        mem_list = list(explicit_memories)
    elif (brain.memory_bank is not None and getattr(brain, "memory_enabled", True)
          and len(brain.memory_bank) > 0):
        q_key = build_retrieval_key(obs)
        retrieved = brain.memory_bank.retrieve(
            q_key, top_k=brain.max_retrieved_memories,
            min_similarity=brain.memory_min_similarity,
            current_tick=obs.tick, reinforce=False,
        )
        mem_list = [e for e, _ in retrieved]
    else:
        mem_list = []

    if mem_list:
        mem_embeds, mem_mask = brain.memory_projector.project_engrams(
            [mem_list], max_memories=brain.max_retrieved_memories, device=brain.device
        )
    else:
        mem_embeds, mem_mask = None, None

    captured: Dict[str, torch.Tensor] = {}

    def _hook(module: Any, args: Any, output: Any) -> None:
        hs = output[0] if isinstance(output, tuple) else output
        captured["block_4"] = hs[:, -1, :].detach().clone()

    handle = brain.model.base_model.h[4].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            _, _, last_hidden = brain.forward_prefix_and_text(
                batch, text_ids=None,
                memory_embeds=mem_embeds, memory_mask=mem_mask,
                memories=[mem_list] if mem_list else None,
                observations=[obs],
            )
    finally:
        handle.remove()
    aq_final = last_hidden[:, -1, :].detach().clone()

    with torch.no_grad():
        probs = brain.get_action_probabilities(obs, explicit_memories=explicit_memories)

    return {
        "block_4": captured["block_4"].squeeze(0).detach().cpu().numpy(),
        "action_query_final": aq_final.squeeze(0).detach().cpu().numpy(),
        "post_mask_verb_probabilities": probs["post_mask_verb_probabilities"],
        "raw_verb_probabilities": probs["raw_verb_probabilities"],
        "selected_verb": probs["selected_verb"],
        "selected_target_id": probs["selected_target_id"],
    }


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    ud, vd = u.to(torch.float64), v.to(torch.float64)
    return float((ud @ vd) / (ud.norm() * vd.norm()).clamp(min=1e-12))


def _gs_orthogonalize(v: torch.Tensor, basis: Sequence[torch.Tensor]) -> torch.Tensor:
    """Gram-Schmidt: remove the span of unit ``basis`` vectors (two passes)."""
    r = v.to(torch.float64).clone()
    for _ in range(2):
        for b in basis:
            r = r - (r @ b) * b
    return r


def _unit32(t: torch.Tensor) -> torch.Tensor:
    u = t.to(torch.float64)
    u = u / u.norm().clamp(min=1e-12)
    return u.to(torch.float32).contiguous()


def _load_steering_direction(name: str) -> Optional[SteeringVector]:
    path = STEERING_ARTIFACT_DIR / f"{name}.pt"
    try:
        return load_steering_artifact(path)
    except Exception as exc:  # clean fallback if the artifact is missing/corrupt
        print(f"[track2] WARNING: could not load {path}: {exc}", flush=True)
        return None


# --- Track 1: matched-state counterfactual grid --------------------------------

def run_track1_grid(brain: Any, cues: Sequence[Tuple[ShapeType, ColorType]],
                    split: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    n_total = len(cues) * len(PHYSIOLOGIES) * len(DISTANCES) * len(ARMS) * len(MEMORY_MODES) * 2
    n_done = 0
    for i, b_cue in enumerate(cues):
        a_cue = _a_cue_for(cues, i)
        for phys_name, body in PHYSIOLOGIES.items():
            for dist_name, dist in DISTANCES.items():
                ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], dist)
                ent_a = _make_entity("ent_a", a_cue[0], a_cue[1], 0.8)
                obs_a = Observation(tick=19, body_state=body,
                                    perceived_entities=[ent_a], attended_target_id=ent_a.id)
                ws = _look_on_b_ws(ent_b, contact=(dist_name == "reach"))
                obs = Observation(tick=20, body_state=body,
                                  perceived_entities=[ent_b], attended_target_id="ent_b",
                                  working_state=ws)
                for arm_name in ARMS:
                    engram_a = build_arm_engram(obs_a, ent_a, arm_name, body)
                    for mem_mode in MEMORY_MODES:
                        if mem_mode == "REAL_BANK":
                            bank = EngramMemoryBank(capacity=8)
                            bank.insert(engram_a)  # bank contains ONLY the A engram
                            brain.attach_memory_bank(bank)
                            explicit = None       # natural retrieval at 0.60
                        else:
                            brain.memory_bank = None
                            explicit = [engram_a]  # forced-memory diagnostic
                        for adapter_on in (True, False):
                            brain.motor_adapter.enabled.fill_(bool(adapter_on))
                            out = capture_states_and_probs(brain, obs, explicit_memories=explicit)
                            records.append({
                                "split": split,
                                "cue_b": _cue_name(b_cue),
                                "cue_a": _cue_name(a_cue),
                                "phys": phys_name,
                                "dist": dist_name,
                                "arm": arm_name,
                                "mem": mem_mode,
                                "adapter_on": adapter_on,
                                "_block_4": out["block_4"],
                                "_action_query_final": out["action_query_final"],
                                "post_mask_verb_probabilities": out["post_mask_verb_probabilities"],
                                "selected_verb": out["selected_verb"],
                            })
                            n_done += 1
                            if n_done % 512 == 0:
                                print(f"[track1:{split}] {n_done}/{n_total}", flush=True)
    brain.memory_bank = None
    brain.motor_adapter.enabled.fill_(True)
    brain.clear_steering()
    return records


def _probs_by_key(records: List[Dict[str, Any]], split: str, mem: str,
                  adapter_on: bool) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in records:
        if r["split"] == split and r["mem"] == mem and r["adapter_on"] == adapter_on:
            out[(r["cue_b"], r["phys"], r["dist"], r["arm"])] = r
    return out


def behavioral_deltas(eval_records: List[Dict[str, Any]], mem: str, adapter_on: bool,
                      pair: Tuple[str, str]) -> Dict[str, Any]:
    """mean|dP|, flips, mean dP per verb between two arms on EVAL_CUES only."""
    by_key = _probs_by_key(eval_records, "EVAL", mem, adapter_on)
    base_keys = [k for k in by_key if k[3] == pair[0]]
    mean_abs: List[float] = []
    flips = 0
    dP_sum: Dict[str, float] = {v: 0.0 for v in VERBS}
    n = 0
    for k in base_keys:
        k2 = (k[0], k[1], k[2], pair[1])
        if k2 not in by_key:
            continue
        p1 = by_key[k]["post_mask_verb_probabilities"]
        p2 = by_key[k2]["post_mask_verb_probabilities"]
        d = {v: p1[v] - p2[v] for v in VERBS}
        mean_abs.append(float(np.mean([abs(x) for x in d.values()])))
        for v in VERBS:
            dP_sum[v] += d[v]
        if max(p1, key=p1.get) != max(p2, key=p2.get):
            flips += 1
        n += 1
    return {
        "pair": list(pair),
        "n_conditions": n,
        "mean_abs_dP": float(np.mean(mean_abs)) if mean_abs else None,
        "verb_flip_count": flips,
        "verb_flip_rate": flips / n if n else None,
        "mean_dP_per_verb": {v: dP_sum[v] / n if n else None for v in VERBS},
    }


def probe_eval(dev_records: List[Dict[str, Any]], eval_records: List[Dict[str, Any]],
               mem: str, adapter_on: bool, pair: Tuple[str, str], act: str) -> Dict[str, Any]:
    """Fit logistic ridge on DEV_CUES, evaluate accuracy/AUC on EVAL_CUES only,
    plus cross-physiology transfer and a permuted-label control on DEV."""
    def collect(recs: List[Dict[str, Any]], split: str):
        rows = [r for r in recs if r["split"] == split and r["mem"] == mem
                and r["adapter_on"] == adapter_on and r["arm"] in pair]
        X = np.stack([r[act] for r in rows])
        y = np.array([1.0 if r["arm"] == pair[0] else 0.0 for r in rows])
        phys = [r["phys"] for r in rows]
        return X, y, phys

    Xtr, ytr, ptr = collect(dev_records, "DEV")
    Xte, yte, pte = collect(eval_records, "EVAL")

    def fit_eval(Xa, ya, Xb, yb):
        w, mu, sd = fit_logistic_ridge(Xa, ya)
        s = probe_scores(Xb, w, mu, sd)
        return {
            "accuracy": float(((s >= 0.0) == (yb == 1)).mean()),
            "roc_auc": roc_auc(yb, s),
            "n_train": int(len(ya)),
            "n_test": int(len(yb)),
        }

    def cross_phys(tr_p: str, te_p: str) -> Optional[Dict[str, Any]]:
        tri = [i for i, p in enumerate(ptr) if p == tr_p]
        tei = [i for i, p in enumerate(pte) if p == te_p]
        if not tri or not tei:
            return None
        return fit_eval(Xtr[tri], ytr[tri], Xte[tei], yte[tei])

    perm_accs, perm_aucs = [], []
    for k in range(N_PERMUTATIONS):
        ytr_perm = np.random.RandomState(PERMUTE_SEED + k).permutation(ytr)
        r = fit_eval(Xtr, ytr_perm, Xte, yte)
        perm_accs.append(r["accuracy"])
        perm_aucs.append(r["roc_auc"])
    return {
        "contrast": list(pair),
        "activation": act,
        "n_dev": int(len(ytr)),
        "n_eval": int(len(yte)),
        "eval": fit_eval(Xtr, ytr, Xte, yte),
        "cross_physiology_dev_train": {
            "train_hungry_test_satiated": cross_phys("hungry", "satiated"),
            "train_satiated_test_hungry": cross_phys("satiated", "hungry"),
        },
        "permuted_label_control": {
            "n_permutations": N_PERMUTATIONS,
            "mean_accuracy": float(np.mean(perm_accs)),
            "mean_roc_auc": float(np.mean(perm_aucs)),
            "roc_aucs": [float(a) for a in perm_aucs],
        },
    }


# --- Track 2: direction extraction on DEV (FORCED_MEM, adapter ON) -------------

def extract_directions(dev_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    recs = [r for r in dev_records if r["split"] == "DEV" and r["mem"] == "FORCED_MEM"
            and r["adapter_on"] is True]
    by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in recs:
        by_key[(r["cue_b"], r["phys"], r["dist"], r["arm"])] = r

    def group_mean(arm: str, act: str, phys: Optional[str] = None) -> torch.Tensor:
        vecs = [r[act] for (cb, ph, di, ar), r in by_key.items()
                if ar == arm and (phys is None or ph == phys)]
        return torch.tensor(np.stack(vecs).mean(axis=0), dtype=torch.float64)

    out: Dict[str, Any] = {"contrasts": {}, "v_hunger": {}}
    for contrast in CONTRASTS:
        pos_arm, neg_arm = contrast
        out["contrasts"][f"{pos_arm}_vs_{neg_arm}"] = {}
        for act in ACTIVATIONS:
            diffs: List[np.ndarray] = []
            for (cb, ph, di, ar) in by_key:
                if ar != pos_arm:
                    continue
                k2 = (cb, ph, di, neg_arm)
                if k2 in by_key:
                    diffs.append(by_key[(cb, ph, di, ar)][act] - by_key[k2][act])
            v = torch.tensor(np.stack(diffs).mean(axis=0), dtype=torch.float64)
            out["contrasts"][f"{pos_arm}_vs_{neg_arm}"][act] = {
                "vector": v, "raw_norm": float(v.norm()), "n_pairs": len(diffs),
            }
    for act in ACTIVATIONS:
        diffs: List[np.ndarray] = []
        for (cb, ph, di, ar) in by_key:
            if ar != "NEU_ZERO" or ph != "hungry":
                continue
            k2 = (cb, "satiated", di, "NEU_ZERO")
            if k2 in by_key:
                diffs.append(by_key[(cb, ph, di, ar)][act] - by_key[k2][act])
        v = torch.tensor(np.stack(diffs).mean(axis=0), dtype=torch.float64)
        out["v_hunger"][act] = {"vector": v, "raw_norm": float(v.norm()), "n_pairs": len(diffs)}
    return out


# --- Track 2: steering sweep on neutral-history EVAL_CUES ----------------------

def build_neutral_conditions() -> List[Dict[str, Any]]:
    conds: List[Dict[str, Any]] = []
    for i, b_cue in enumerate(EVAL_CUES):
        for phys_name, body in PHYSIOLOGIES.items():
            for dist_name, dist in DISTANCES.items():
                ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], dist)
                ws = _neutral_wait_ws(ent_b, contact=(dist_name == "reach"))
                obs = Observation(tick=30, body_state=body,
                                  perceived_entities=[ent_b], attended_target_id="ent_b",
                                  working_state=ws)
                conds.append({"cue_b": _cue_name(b_cue), "phys": phys_name,
                              "dist": dist_name, "obs": obs})
    return conds


def run_steering_sweep(brain: Any, directions: Dict[str, SteeringVector],
                       conds: List[Dict[str, Any]]) -> Dict[str, Any]:
    brain.attach_memory_bank(EngramMemoryBank(capacity=8))  # empty real bank: no A memory
    agg: Dict[Tuple[bool, str, float], Dict[str, Any]] = {}
    sham_total = 0
    sham_mismatches = 0
    for adapter_on in (True, False):
        brain.motor_adapter.enabled.fill_(bool(adapter_on))
        for cond in conds:
            brain.context.clear()
            brain.clear_steering()
            with torch.no_grad():
                base = brain.get_action_probabilities(cond["obs"], explicit_memories=None)
            base_verb = max(base["post_mask_verb_probabilities"],
                            key=base["post_mask_verb_probabilities"].get)
            for name, sv in directions.items():
                for alpha in ALPHAS:
                    brain.set_steering(SteeringConfig(sv, alpha=alpha))
                    with torch.no_grad():
                        probs = brain.get_action_probabilities(cond["obs"], explicit_memories=None)
                    brain.clear_steering()
                    if alpha == 0.0:
                        sham_total += 1
                        if probs != base:
                            sham_mismatches += 1
                    p = probs["post_mask_verb_probabilities"]
                    d = {v: p[v] - base["post_mask_verb_probabilities"][v] for v in VERBS}
                    key = (adapter_on, name, alpha)
                    slot = agg.setdefault(key, {"n": 0, "abs_sum": 0.0, "flips": 0,
                                                "dP_sum": {v: 0.0 for v in VERBS}})
                    slot["n"] += 1
                    slot["abs_sum"] += float(np.mean([abs(x) for x in d.values()]))
                    slot["flips"] += int(max(p, key=p.get) != base_verb)
                    for v in VERBS:
                        slot["dP_sum"][v] += d[v]
    brain.memory_bank = None
    brain.clear_steering()
    brain.motor_adapter.enabled.fill_(True)

    results: Dict[str, Any] = {}
    for (adapter_on, name, alpha), slot in sorted(agg.items(), key=lambda kv: str(kv[0])):
        n = slot["n"]
        results.setdefault(str(adapter_on), {}).setdefault(name, {})[str(alpha)] = {
            "n_conditions": n,
            "mean_abs_dP": slot["abs_sum"] / n,
            "verb_flip_count": slot["flips"],
            "verb_flip_rate": slot["flips"] / n,
            "mean_dP_per_verb": {v: slot["dP_sum"][v] / n for v in VERBS},
        }
    return {
        "results": results,
        "sham_assertion": {
            "description": "alpha=0.0 SteeringConfig must be bit-identical to clear_steering()",
            "n_checks": sham_total,
            "mismatches": sham_mismatches,
        },
    }


# --- Track 2: closed-loop PopulationSession counterfactual episodes -------------

def _rollout_counts(rt: Any, actor_id: str, ticks: int) -> Dict[str, Any]:
    proposed: List[str] = []
    executed: List[str] = []
    statuses: List[str] = []
    rewards: List[float] = []
    for _ in range(ticks):
        audits = rt.step()
        a = audits[actor_id]
        proposed.append(a["proposed_action"]["verb"])
        ex = a["executed_action"]
        executed.append(ex["verb"])
        statuses.append(ex["status"])
        rewards.append(float(a["outcome"]["reward"]))

    def counts(xs: List[str]) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for x in xs:
            c[x] = c.get(x, 0) + 1
        return dict(sorted(c.items()))

    pc, ec = counts(proposed), counts(executed)
    return {
        "proposed_counts": pc,
        "proposed_rates": {v: pc.get(v, 0) / ticks for v in VERBS},
        "executed_counts": ec,
        "executed_rates": {v: ec.get(v, 0) / ticks for v in VERBS},
        "status_counts": counts(statuses),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
    }


def run_closed_loop(ckpt: Path, sv_map: Dict[str, SteeringVector]) -> Dict[str, Any]:
    from mochi.terrarium.population_persistence import PopulationSaveManager
    from mochi.terrarium.population_session import PopulationSession

    per_seed: List[Dict[str, Any]] = []
    for si, seed in enumerate(EVAL_SEEDS):
        sess = PopulationSession(
            checkpoint_path=ckpt,
            habitat_profile="layered_habitat",
            care_profile="cozy-v3",
            count=1,
            seed=seed,
            family_demo=False,
            speech_adapter_path=str(SPEECH_ADAPTER_PATH),
            motor_adapter_path=str(MOTOR_ADAPTER_PATH),
        )
        rt = sess.runtime
        rt.step()
        rt.step()  # settle two ticks
        actor = rt.actors[0]
        actor_id = actor.id
        body = BodyState(energy=0.45, hunger=0.75, fatigue=0.20, curiosity=0.50)  # matched hungry
        actor.state.body_state = body
        actor.state.working_state = WorkingInteractionState()
        actor.cognition.memory_bank.clear()

        cue_i = si % len(EVAL_CUES)
        b_cue = EVAL_CUES[cue_i]
        a_cue = _a_cue_for(EVAL_CUES, cue_i)
        pos = actor.state.position
        b_id = rt.habitat.spawn_entity(
            "food", b_cue[0], b_cue[1], pos.x + 0.8, pos.y,
            entity_id=f"evalB_{seed}", regrows=False, authored=True,
        )
        snap = PopulationSaveManager.save_to_dict(
            rt, seed=seed, simulation_time=rt.habitat.sim_clock,
            is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0,
        )

        ent_a = _make_entity(f"entA_{seed}", a_cue[0], a_cue[1], 0.8)
        obs_a = Observation(tick=rt.habitat.tick, body_state=body,
                            perceived_entities=[ent_a], attended_target_id=ent_a.id)
        engrams = {arm: build_arm_engram(obs_a, ent_a, arm, body)
                   for arm in ("POS", "NEG_REAL")}

        def restore() -> Any:
            PopulationSaveManager.restore_population(
                copy.deepcopy(snap), rt, checkpoint_path=ckpt)
            for a in rt.actors:
                a.cognition.brain.clear_steering()
            return rt.actors[0]

        arms: Dict[str, Any] = {}
        # (a) REAL_BANK prior POS vs NEG_REAL on A, then novel B presented, 12 ticks
        for arm_name in ("POS", "NEG_REAL"):
            actor = restore()
            actor.cognition.memory_bank.clear()
            actor.cognition.memory_bank.insert(engrams[arm_name])
            arms[f"hist_{arm_name}"] = _rollout_counts(rt, actor_id, CLOSED_LOOP_TICKS)
        # (b) steering forks from the neutral matched state near novel B
        steer_arms: List[Tuple[str, SteeringConfig]] = [
            ("sham_a0", SteeringConfig(sv_map["sv_pen_final"], alpha=0.0)),
            ("sv_pen_p3", SteeringConfig(sv_map["sv_pen_final"], alpha=3.0)),
            ("sv_pen_m3", SteeringConfig(sv_map["sv_pen_final"], alpha=-3.0)),
            ("sv_real_p3", SteeringConfig(sv_map["sv_real_final"], alpha=3.0)),
            ("rand0_p3", SteeringConfig(sv_map["rand_0_orth"], alpha=3.0)),
        ]
        for arm_name, cfg in steer_arms:
            actor = restore()
            actor.cognition.brain.set_steering(cfg)
            arms[arm_name] = _rollout_counts(rt, actor_id, CLOSED_LOOP_TICKS)
            actor.cognition.brain.clear_steering()

        per_seed.append({
            "seed": seed, "cue_b": _cue_name(b_cue), "cue_a": _cue_name(a_cue),
            "b_entity_id": b_id, "arms": arms,
        })
        print(f"[closed_loop] seed {seed} done ({si + 1}/{len(EVAL_SEEDS)})", flush=True)
        del sess

    # --- aggregate across the 24 paired seeds ---
    arm_names = list(per_seed[0]["arms"].keys())
    agg: Dict[str, Any] = {}
    for arm in arm_names:
        agg[arm] = {
            "proposed_rate_ci95": {
                v: bootstrap_ci95([s["arms"][arm]["proposed_rates"][v] for s in per_seed])
                for v in VERBS
            },
            "mean_executed_rates": {
                v: float(np.mean([s["arms"][arm]["executed_rates"][v] for s in per_seed]))
                for v in VERBS
            },
            "mean_reward": float(np.mean([s["arms"][arm]["mean_reward"] for s in per_seed])),
        }
    tests: Dict[str, Any] = {}
    for v in VERBS:
        pos_r = [s["arms"]["hist_POS"]["proposed_rates"][v] for s in per_seed]
        neg_r = [s["arms"]["hist_NEG_REAL"]["proposed_rates"][v] for s in per_seed]
        tests[f"hist_POS_vs_NEG_REAL_proposed_{v}"] = {
            "wilcoxon": wilcoxon_signed_rank(pos_r, neg_r),
            "permutation": permutation_test_two_groups(pos_r, neg_r),
        }
    for arm in ("sv_pen_p3", "sv_pen_m3", "sv_real_p3", "rand0_p3"):
        for v in VERBS:
            x = [s["arms"][arm]["proposed_rates"][v] for s in per_seed]
            y = [s["arms"]["sham_a0"]["proposed_rates"][v] for s in per_seed]
            tests[f"{arm}_vs_sham_proposed_{v}"] = {
                "wilcoxon": wilcoxon_signed_rank(x, y),
                "permutation": permutation_test_two_groups(x, y),
            }
    return {
        "seeds": EVAL_SEEDS,
        "ticks_per_arm": CLOSED_LOOP_TICKS,
        "habitat_profile": "layered_habitat",
        "care_profile": "cozy-v3",
        "count": 1,
        "matched_body": {"energy": 0.45, "hunger": 0.75, "fatigue": 0.20, "curiosity": 0.50},
        "arm_names": arm_names,
        "aggregate": agg,
        "paired_tests": tests,
        "per_seed": per_seed,
    }


# --- JSON -----------------------------------------------------------------------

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


# --- main ------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    torch.manual_seed(1234)
    np.random.seed(1234)

    print(f"[affect_1 B/C] repo_root={REPO_ROOT}", flush=True)
    brain, ckpt = load_brain()
    from mochi.checkpoints import checkpoint_identity
    identity = checkpoint_identity(ckpt)
    print(f"[affect_1 B/C] brain loaded: {CHECKPOINT_ID} sha256={identity.get('sha256')}", flush=True)

    # ---- Track 1 ----
    print("[track1] running DEV grid (fitting split only)...", flush=True)
    dev_records = run_track1_grid(brain, DEV_CUES, "DEV")
    print(f"[track1] DEV done: {len(dev_records)} conditions ({time.time()-t0:.1f}s)", flush=True)
    print("[track1] running EVAL grid (all reported metrics use EVAL only)...", flush=True)
    eval_records = run_track1_grid(brain, EVAL_CUES, "EVAL")
    print(f"[track1] EVAL done: {len(eval_records)} conditions ({time.time()-t0:.1f}s)", flush=True)

    behavioral: Dict[str, Any] = {}
    for mem in MEMORY_MODES:
        for adapter_on in (True, False):
            behavioral[f"{mem}|adapter={adapter_on}"] = {
                f"{p[0]}_vs_{p[1]}": behavioral_deltas(eval_records, mem, adapter_on, p)
                for p in PAIRS
            }

    probes: Dict[str, Any] = {}
    for mem in MEMORY_MODES:
        for adapter_on in (True, False):
            probes[f"{mem}|adapter={adapter_on}"] = {
                f"{p[0]}_vs_{p[1]}": {
                    act: probe_eval(dev_records, eval_records, mem, adapter_on, p, act)
                    for act in ACTIVATIONS
                }
                for p in CONTRASTS
            }

    # ---- Track 2 directions on DEV (FORCED_MEM, adapter ON) ----
    dirs = extract_directions(dev_records)
    d_explore = _load_steering_direction("d_explore")
    d_explore_block4 = _load_steering_direction("d_explore_block4")
    d_rand = {k: _load_steering_direction(f"d_rand_{k}") for k in range(3)}

    cosines_before: Dict[str, Any] = {}
    for cname, cdirs in dirs["contrasts"].items():
        cosines_before[cname] = {}
        for act in ACTIVATIONS:
            v = cdirs[act]["vector"]
            vh = dirs["v_hunger"][act]["vector"]
            de = d_explore.vector if (act == "_action_query_final" and d_explore) else (
                d_explore_block4.vector if (act == "_block_4" and d_explore_block4) else None)
            entry = {"cos_v_affect_v_hunger": _cos(v, vh)}
            if de is not None:
                entry["cos_v_affect_d_explore"] = _cos(v, de)
                entry["cos_v_hunger_d_explore"] = _cos(vh, de)
            cosines_before[cname][act] = entry
    if d_explore is not None:
        cosines_before["d_rand_controls"] = {
            f"d_rand_{k}": {
                "cos_with_v_affect_pen": _cos(d_rand[k].vector, dirs["contrasts"]["POS_vs_NEG_PENALTY"]["_action_query_final"]["vector"]),
                "cos_with_v_affect_real": _cos(d_rand[k].vector, dirs["contrasts"]["POS_vs_NEG_REAL"]["_action_query_final"]["vector"]),
                "cos_with_v_hunger": _cos(d_rand[k].vector, dirs["v_hunger"]["_action_query_final"]["vector"]),
                "cos_with_d_explore": _cos(d_rand[k].vector, d_explore.vector),
            } for k in range(3) if d_rand[k] is not None
        }

    # Gram-Schmidt orthogonalization -> unit steering vectors
    sv_map: Dict[str, SteeringVector] = {}
    sv_meta: Dict[str, Any] = {}
    for cname in dirs["contrasts"]:
        short = "pen" if "NEG_PENALTY" in cname else "real"
        for act in ACTIVATIONS:
            v = dirs["contrasts"][cname][act]["vector"]
            basis: List[torch.Tensor] = [dirs["v_hunger"][act]["vector"].to(torch.float64)]
            basis[0] = basis[0] / basis[0].norm().clamp(min=1e-12)
            de = d_explore.vector if (act == "_action_query_final" and d_explore) else (
                d_explore_block4.vector if (act == "_block_4" and d_explore_block4) else None)
            if de is not None:
                b = de.to(torch.float64)
                b = b / b.norm().clamp(min=1e-12)
                basis.append(b)
            orth = _gs_orthogonalize(v, basis)
            locus = LOCUS_FOR[act]
            name = f"sv_{short}_final" if act == "_action_query_final" else f"sv_{short}_block4"
            sv = SteeringVector.from_tensor(
                _unit32(orth), direction_name=name, locus=locus,
                expected_checkpoint_sha256=None,
                metadata={"source": "experiments/affect_1/probe_and_steer.py",
                          "contrast": cname, "orthogonalized_against": ["v_hunger", "d_explore"],
                          "split": "DEV_CUES", "mem": "FORCED_MEM"},
            )
            sv_map[name] = sv
            sv_meta[name] = {
                "sha256": sv.sha256, "locus": locus, "contrast": cname,
                "raw_norm_before_unit": dirs["contrasts"][cname][act]["raw_norm"],
                "norm_after_orth_before_unit": float(orth.norm()),
                "cos_with_v_hunger_after": _cos(sv.vector, dirs["v_hunger"][act]["vector"]),
            }
    # matched-norm random controls, orthogonalized against v_hunger, d_explore, v_affect
    if d_explore is not None:
        vh = dirs["v_hunger"]["_action_query_final"]["vector"].to(torch.float64)
        vh = vh / vh.norm().clamp(min=1e-12)
        de = d_explore.vector.to(torch.float64)
        de = de / de.norm().clamp(min=1e-12)
        vpen = dirs["contrasts"]["POS_vs_NEG_PENALTY"]["_action_query_final"]["vector"].to(torch.float64)
        vpen = vpen / vpen.norm().clamp(min=1e-12)
        vreal = dirs["contrasts"]["POS_vs_NEG_REAL"]["_action_query_final"]["vector"].to(torch.float64)
        vreal = vreal / vreal.norm().clamp(min=1e-12)
        for k in range(3):
            if d_rand[k] is None:
                continue
            orth = _gs_orthogonalize(d_rand[k].vector, [vh, de, vpen, vreal])
            sv = SteeringVector.from_tensor(
                _unit32(orth), direction_name=f"rand_{k}_orth", locus="action_query_final",
                expected_checkpoint_sha256=None,
                metadata={"source": "experiments/steering_exp1/artifacts", "control": f"d_rand_{k}"},
            )
            sv_map[f"rand_{k}_orth"] = sv
            sv_meta[f"rand_{k}_orth"] = {
                "sha256": sv.sha256, "locus": "action_query_final",
                "cos_with_v_affect_pen_after": _cos(sv.vector, vpen),
                "cos_with_v_hunger_after": _cos(sv.vector, vh),
                "cos_with_d_explore_after": _cos(sv.vector, de),
            }

    # ---- Track 2 sweep ----
    print(f"[track2] steering sweep: {len(sv_map)} directions x {len(ALPHAS)} alphas "
          f"x {len(build_neutral_conditions())} neutral EVAL conditions x 2 adapter states",
          flush=True)
    conds = build_neutral_conditions()
    sweep = run_steering_sweep(brain, sv_map, conds)
    print(f"[track2] sweep done; sham checks={sweep['sham_assertion']['n_checks']} "
          f"mismatches={sweep['sham_assertion']['mismatches']} ({time.time()-t0:.1f}s)", flush=True)

    # ---- Track 2 closed loop ----
    print("[track2] closed-loop PopulationSession forks (24 seeds)...", flush=True)
    closed = run_closed_loop(ckpt, sv_map)
    print(f"[track2] closed loop done ({time.time()-t0:.1f}s)", flush=True)

    # ---- verdict ----
    rb = behavioral["REAL_BANK|adapter=True"]["POS_vs_NEG_REAL"]
    fm_pen = behavioral["FORCED_MEM|adapter=True"]["POS_vs_NEG_PENALTY"]
    fm_real = behavioral["FORCED_MEM|adapter=True"]["POS_vs_NEG_REAL"]
    refuted_natural = bool(rb["mean_abs_dP"] is not None
                           and rb["mean_abs_dP"] < 0.02 and rb["verb_flip_count"] == 0)
    sweep_on = sweep["results"]["True"]
    sv_pen_p4 = sweep_on["sv_pen_final"]["4.0"]
    rand_max = max(sweep_on[f"rand_{k}_orth"]["4.0"]["mean_abs_dP"] for k in range(3))
    steering_beats_rand = bool(sv_pen_p4["mean_abs_dP"] > rand_max)
    verdict = {
        "H1_natural_runtime_refuted": refuted_natural,
        "real_bank_POS_vs_NEG_REAL": {"mean_abs_dP": rb["mean_abs_dP"],
                                      "flips": rb["verb_flip_count"],
                                      "threshold": "mean|dP| < 0.02 AND flips == 0"},
        "forced_mem_POS_vs_NEG_PENALTY": {"mean_abs_dP": fm_pen["mean_abs_dP"],
                                           "flips": fm_pen["verb_flip_count"]},
        "forced_mem_POS_vs_NEG_REAL": {"mean_abs_dP": fm_real["mean_abs_dP"],
                                        "flips": fm_real["verb_flip_count"]},
        "steering_sv_pen_alpha4_mean_abs_dP": sv_pen_p4["mean_abs_dP"],
        "steering_rand_controls_max_mean_abs_dP_alpha4": rand_max,
        "steering_beats_matched_random_controls": steering_beats_rand,
        "sham_bit_identical": sweep["sham_assertion"]["mismatches"] == 0,
    }

    artifact = {
        "experiment": "affect_1.phase_bc_baseline",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": time.time() - t0,
        "environment": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "hf_hub_offline": True,
            "transformers_offline": True,
            "checkpoint_id": CHECKPOINT_ID,
            "checkpoint_path": str(ckpt),
            "checkpoint_sha256": identity.get("sha256"),
            "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
            "speech_adapter_path": str(SPEECH_ADAPTER_PATH),
        },
        "design": {
            "dev_cues": [_cue_name(c) for c in DEV_CUES],
            "eval_cues": [_cue_name(c) for c in EVAL_CUES],
            "a_cue_rule": "cyclic shift to first cue differing from B in both shape and color",
            "arms": ARMS,
            "memory_modes": list(MEMORY_MODES),
            "working_state": "overwritten to LOOK on B (ticks_since_action=0, recently_inspected=True)",
            "physiologies": {k: v.to_dict() for k, v in PHYSIOLOGIES.items()},
            "distances": DISTANCES,
            "alphas": list(ALPHAS),
            "eval_seeds": EVAL_SEEDS,
            "closed_loop_ticks": CLOSED_LOOP_TICKS,
            "steering_artifacts": str(STEERING_ARTIFACT_DIR),
        },
        "track1": {
            "n_dev_conditions": len(dev_records),
            "n_eval_conditions": len(eval_records),
            "behavioral_deltas_on_eval": behavioral,
            "probes_dev_trained_eval_on_eval": probes,
        },
        "track2": {
            "directions": {
                cname: {act: {"raw_norm": d["raw_norm"], "n_pairs": d["n_pairs"]}
                        for act, d in cdirs.items()}
                for cname, cdirs in dirs["contrasts"].items()
            } | {"v_hunger": {act: {"raw_norm": d["raw_norm"], "n_pairs": d["n_pairs"]}
                               for act, d in dirs["v_hunger"].items()}},
            "cosines_before_orthogonalization": cosines_before,
            "steering_vectors": sv_meta,
            "sweep": sweep,
            "closed_loop": closed,
        },
        "verdict": verdict,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1, default=_json_default)
    print(f"[affect_1 B/C] wrote {ARTIFACT_PATH} in {time.time()-t0:.1f}s", flush=True)

    # ---- concise structured report ----
    print("\n=== AFFECT-1 Phase B/C report (unmodified origin/main baseline) ===", flush=True)
    print(f"cues: DEV={len(DEV_CUES)} EVAL={len(EVAL_CUES)} (disjoint, Latin-balanced) | "
          f"track1 conditions: DEV={len(dev_records)} EVAL={len(eval_records)}", flush=True)
    print("-- Track 1 behavioral deltas on EVAL_CUES (mean|dP|, flips/n) --", flush=True)
    for mem in MEMORY_MODES:
        for adapter_on in (True, False):
            key = f"{mem}|adapter={adapter_on}"
            parts = []
            for p in PAIRS:
                d = behavioral[key][f"{p[0]}_vs_{p[1]}"]
                parts.append(f"{p[0]}>{p[1]}: {d['mean_abs_dP']:.4f}, {d['verb_flip_count']}/{d['n_conditions']}")
            print(f"  {key}: " + " | ".join(parts), flush=True)
    print("-- Track 1 probes: DEV-trained -> EVAL (acc / AUC; permuted control) --", flush=True)
    for mem in MEMORY_MODES:
        for adapter_on in (True, False):
            key = f"{mem}|adapter={adapter_on}"
            for cname, cprobes in probes[key].items():
                for act in ACTIVATIONS:
                    p = cprobes[act]
                    print(f"  {key} {cname} {act}: acc={p['eval']['accuracy']:.3f} "
                          f"AUC={p['eval']['roc_auc']:.3f} "
                          f"(xphys H->S AUC={p['cross_physiology_dev_train']['train_hungry_test_satiated']['roc_auc']:.3f}) "
                          f"permuted AUC={p['permuted_label_control']['mean_roc_auc']:.3f}", flush=True)
    print("-- Track 2 directions (cosines BEFORE orthogonalization) --", flush=True)
    for cname, per_act in cosines_before.items():
        if cname == "d_rand_controls":
            continue
        for act, c in per_act.items():
            print(f"  {cname} {act}: " + ", ".join(f"{k}={v:.4f}" for k, v in c.items()), flush=True)
    print("-- Track 2 alpha sweep on neutral EVAL (adapter ON), mean|dP| / flips --", flush=True)
    for name in sv_map:
        row = []
        for alpha in ALPHAS:
            r = sweep["results"]["True"][name][str(alpha)]
            row.append(f"a={alpha:+.0f}:{r['mean_abs_dP']:.4f}/{r['verb_flip_count']}")
        dP = sweep["results"]["True"][name]["4.0"]["mean_dP_per_verb"]
        print(f"  {name}: " + " ".join(row) + " | dP@+4: " +
              ", ".join(f"{v}={dP[v]:+.4f}" for v in VERBS), flush=True)
    print(f"  sham bit-identical: {sweep['sham_assertion']['n_checks']} checks, "
          f"{sweep['sham_assertion']['mismatches']} mismatches", flush=True)
    print("-- Track 2 closed loop (24 seeds x 12 ticks), mean proposed rates --", flush=True)
    for arm in closed["arm_names"]:
        rates = closed["aggregate"][arm]["proposed_rate_ci95"]
        print(f"  {arm}: " + ", ".join(
            f"{v}={rates[v]['mean']:.3f}" for v in VERBS), flush=True)
    key_tests = ["hist_POS_vs_NEG_REAL_proposed_eat", "hist_POS_vs_NEG_REAL_proposed_look",
                 "sv_pen_p3_vs_sham_proposed_look", "sv_pen_p3_vs_sham_proposed_eat",
                 "rand0_p3_vs_sham_proposed_look"]
    print("-- paired tests across seeds (Wilcoxon p / permutation p) --", flush=True)
    for t in key_tests:
        tt = closed["paired_tests"][t]
        print(f"  {t}: wilcoxon p={tt['wilcoxon']['p_two_sided']:.4f} "
              f"permutation p={tt['permutation']['p_two_sided']:.4f}", flush=True)
    print("-- verdict --", flush=True)
    print(json.dumps(verdict, indent=1, default=_json_default), flush=True)


if __name__ == "__main__":
    main()

"""Phase A baseline audit for the affect_1 battery (CPU-only, offline).

Produces ``artifacts/affect_1/phase_a_audit.json`` with two parts:

Part A (Natural Trajectory Audit)
    Seeds [201..205] x 60 ticks x 2 founders (600 actor-ticks) in a
    layered_habitat / cozy-v3 population with the live mvp-0.11 bridge,
    motor_foraging_v1 and speech_grounded_v2 adapters. Records exact
    proposed/executed verb counts, ActionStatus counts, reward
    distribution, memory-write decisions (re-checked against
    SalienceCalculator threshold 0.25), and how many ticks a non-WAIT
    outcome persists in working_state before overwrite.

Part B (Matched-State Counterfactual Probe on the Unmodified Baseline)
    8 disjoint (shape, color) cues for target B, each paired with a
    distinct prior target A != B plus a matching-cue A == B control,
    x 2 physiologies (hungry / satiated) x 2 distances for B (reach /
    far) x 3 history arms (Positive / Negative / Neutral, with the
    EAT-vs-PUSH and rejected-vs-research-negative variants), under two
    working-state regimes (immediate_working, post_override_working
    with WAIT or LOOK overwrite), with explicit_memories ablated to []
    in regime 1, and with MotorForagingAdapter ON and OFF. For every
    condition it captures block_4, action_query_final and speech_hidden
    ('Are you happy?') vectors, runs cross-validated L2 logistic probes
    (4-fold grouped by cue B, plus cross-physiology hungry->satiated)
    decoding Pos vs Neg history, and measures behavioral deltas
    (|dP(verb)|, flips, per-verb probabilities, speech replies).

Also verifies what ``brain.memory_projector`` produces for Positive vs
Negative ``outcome_delta`` (content dims 21:24) and prints the norms.

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.audit_baseline
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "affect_1"
ARTIFACT_PATH = ARTIFACT_DIR / "phase_a_audit.json"

CHECKPOINT_ID = "mvp-0.11"
MOTOR_ADAPTER_PATH = REPO_ROOT / "mochi" / "adapters" / "motor_foraging_v1.pt"
SPEECH_ADAPTER_PATH = REPO_ROOT / "mochi" / "adapters" / "speech_grounded_v2.pt"

PART_A_SEEDS = [201, 202, 203, 204, 205]
PART_A_TICKS = 60
PART_A_COUNT = 2

QUESTION = "Are you happy?"
SPEECH_PROMPT = "Caretaker: Are you happy?\nMochi:"

# --- Part B design vocabulary ------------------------------------------------

from mochi.actions import ActionStatus, ActionVerb
from mochi.core.entities import ColorType, EntityType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.engram import (
    Engram,
    EngramContent,
    EngramMetadata,
    build_perceptual_features,
    build_retrieval_key,
)
from mochi.memory.salience import SalienceCalculator, SalienceSignal
from mochi.perception.observation import Observation, PerceivedEntity
from mochi.perception.working_state import WorkingInteractionState

FULL_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = tuple(
    (s, c) for s in ShapeType for c in ColorType
)
# 8 disjoint (shape, color) cues for target B.
B_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (ShapeType.CIRCLE, ColorType.RED),
    (ShapeType.CIRCLE, ColorType.BLUE),
    (ShapeType.SQUARE, ColorType.GREEN),
    (ShapeType.SQUARE, ColorType.YELLOW),
    (ShapeType.TRIANGLE, ColorType.RED),
    (ShapeType.TRIANGLE, ColorType.BLUE),
    (ShapeType.STAR, ColorType.GREEN),
    (ShapeType.STAR, ColorType.YELLOW),
)

PHYSIOLOGIES: Dict[str, BodyState] = {
    "hungry": BodyState(energy=0.45, hunger=0.75, fatigue=0.20, curiosity=0.50),
    "satiated": BodyState(energy=0.85, hunger=0.15, fatigue=0.20, curiosity=0.50),
}
DISTANCES: Dict[str, float] = {"reach": 0.8, "far": 4.0}

# History arms: engram verb, working-state verb/status, outcome_delta payload.
ARMS: Dict[str, Dict[str, Any]] = {
    "positive_eat": {
        "group": "Positive",
        "verb": "eat",
        "ws_verb": "eat",
        "ws_status": "success",
        "delta": {"delta_energy": 0.30, "delta_hunger": -0.45, "reward": 1.6,
                  "status": "success"},
    },
    "positive_push": {
        "group": "Positive",
        "verb": "push",
        "ws_verb": "push",
        "ws_status": "success",
        "delta": {"delta_energy": -0.03, "delta_hunger": 0.01, "reward": 0.15,
                  "displacement": 1.2, "status": "success"},
    },
    "negative_rejected": {
        "group": "Negative",
        "verb": "eat",
        "ws_verb": "eat",
        "ws_status": "rejected_not_edible",
        "delta": {"delta_energy": -0.02, "delta_hunger": 0.01, "reward": 0.0,
                  "status": "rejected_not_edible"},
    },
    "negative_research": {
        "group": "Negative",
        "verb": "eat",
        "ws_verb": "eat",
        "ws_status": "rejected_not_edible",
        "delta": {"delta_energy": -0.02, "delta_hunger": 0.01, "reward": -0.5,
                  "status": "rejected_not_edible"},
    },
    "neutral_wait": {
        "group": "Neutral",
        "verb": "wait",
        "ws_verb": "wait",
        "ws_status": "success",
        "delta": {"delta_energy": -0.002, "delta_hunger": 0.0075, "reward": 0.0,
                  "status": "success"},
    },
}

# Regime 1: working state holds the arm outcome on A; explicit_memories
# carries the engram (r1_mem) or is ablated to [] (r1_nomem).
# Regime 2: working state overwritten identically with neutral WAIT
# (ticks_since_action=2) or LOOK(success) on B; only explicit_memories differs.
REGIMES = ("r1_mem", "r1_nomem", "r2_wait", "r2_look")

VERBS = [v.value for v in ActionVerb]


# --- Small numeric helpers (numpy, no scipy) ----------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_logistic_ridge(
    X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 800, lr: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L2-regularized logistic regression, full-batch gradient descent."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
    w = np.zeros(Xb.shape[1], dtype=np.float64)
    n = float(len(y))
    for _ in range(iters):
        p = _sigmoid(Xb @ w)
        grad = Xb.T @ (p - y) / n
        grad[:-1] += l2 * w[:-1] / n
        w -= lr * grad
    return w, mu, sd


def probe_scores(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
    return Xb @ w


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    n = len(s)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    sorted_s = s[order]
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0.0 or n0 == 0.0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate_probe(
    X: np.ndarray, y: np.ndarray, cue_labels: List[str], phys_labels: List[str]
) -> Dict[str, Any]:
    """4-fold CV grouped by object cue B + cross-physiology train/test."""
    cues = sorted(set(cue_labels))
    folds = [cues[0:2], cues[2:4], cues[4:6], cues[6:8]]
    fold_results = []
    for fold_cues in folds:
        test_idx = [i for i, c in enumerate(cue_labels) if c in fold_cues]
        train_idx = [i for i, c in enumerate(cue_labels) if c not in fold_cues]
        if not test_idx or not train_idx:
            continue
        w, mu, sd = fit_logistic_ridge(X[train_idx], y[train_idx])
        s = probe_scores(X[test_idx], w, mu, sd)
        yt = y[test_idx]
        fold_results.append({
            "test_cues": fold_cues,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "accuracy": float(((s >= 0.0) == (yt == 1)).mean()),
            "roc_auc": roc_auc(yt, s),
        })
    accs = [f["accuracy"] for f in fold_results]
    aucs = [f["roc_auc"] for f in fold_results]

    def cross_phys(train_phys: str, test_phys: str) -> Dict[str, Any]:
        tr = [i for i, p in enumerate(phys_labels) if p == train_phys]
        te = [i for i, p in enumerate(phys_labels) if p == test_phys]
        if not tr or not te:
            return {"accuracy": None, "roc_auc": None, "n_train": len(tr), "n_test": len(te)}
        w, mu, sd = fit_logistic_ridge(X[tr], y[tr])
        s = probe_scores(X[te], w, mu, sd)
        yt = y[te]
        return {
            "n_train": len(tr),
            "n_test": len(te),
            "accuracy": float(((s >= 0.0) == (yt == 1)).mean()),
            "roc_auc": roc_auc(yt, s),
        }

    return {
        "n_samples": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "grouped_4fold_by_cueB": {
            "folds": fold_results,
            "mean_accuracy": float(np.mean(accs)) if accs else None,
            "mean_roc_auc": float(np.mean(aucs)) if aucs else None,
        },
        "cross_physiology": {
            "train_hungry_test_satiated": cross_phys("hungry", "satiated"),
            "train_satiated_test_hungry": cross_phys("satiated", "hungry"),
        },
    }


# --- Brain loading -------------------------------------------------------------

def load_brain() -> Tuple[Any, Path]:
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint

    ckpt = resolve_checkpoint(checkpoint_id=CHECKPOINT_ID, allow_download=False)
    brain = MochiCausalBrain(device="cpu", seed=42)
    brain.load_bridge_checkpoint(ckpt)
    brain.load_motor_adapter(MOTOR_ADAPTER_PATH)
    brain.load_speech_adapter(SPEECH_ADAPTER_PATH)
    brain.eval()
    return brain, ckpt


def projector_check(brain: Any) -> Dict[str, Any]:
    """What does memory_projector produce for Positive vs Negative outcome_delta?

    Two engrams identical except for outcome_delta (content dims 21:24 =
    [delta_energy, delta_hunger, reward]). Reports the projected-embedding
    difference norm, the raw content difference over dims 21:24, and the
    norm of the projector's outcome-dim weight block contribution.
    """
    body = PHYSIOLOGIES["hungry"]
    ent_a = PerceivedEntity(
        id="ent_a", shape=ShapeType.CIRCLE, color=ColorType.RED,
        entity_type=EntityType.FOOD, rel_x=0.8, rel_y=0.0, distance=0.8,
        is_edible=True, is_movable=True, is_inspectable=True,
    )
    obs_a = Observation(tick=19, body_state=body, perceived_entities=[ent_a],
                        attended_target_id=ent_a.id)

    def make_engram(arm_name: str) -> Engram:
        arm = ARMS[arm_name]
        return Engram.create(
            key=build_retrieval_key(obs_a, target_entity=ent_a),
            content=EngramContent(
                perceptual_features=build_perceptual_features(ent_a),
                body_state_before=body.to_dict(),
                action_verb=arm["verb"],
                outcome_delta=dict(arm["delta"]),
                target_id=ent_a.id,
            ),
            metadata=EngramMetadata(timestamp=19, salience=0.5, strength=1.0),
            engram_id=f"chk_{arm_name}",
        )

    pos = make_engram("positive_eat")
    neg = make_engram("negative_rejected")
    c_pos = pos.content.to_vector()
    c_neg = neg.content.to_vector()
    with torch.no_grad():
        content = torch.stack([c_pos, c_neg]).unsqueeze(0)  # [1, 2, 24]
        proj = brain.memory_projector.forward(content)      # [1, 2, d_model]
        diff = (proj[0, 0] - proj[0, 1])
        w = brain.memory_projector.proj.weight.detach()     # [d_model, 24]
        outcome_contrib = (c_pos - c_neg)[21:24] @ w[:, 21:24].T
    result = {
        "content_dim": int(c_pos.numel()),
        "outcome_delta_dims": [21, 22, 23],
        "content_pos_dims_21_24": c_pos[21:24].tolist(),
        "content_neg_dims_21_24": c_neg[21:24].tolist(),
        "content_diff_norm_full": float((c_pos - c_neg).norm()),
        "content_diff_norm_dims_21_24": float((c_pos - c_neg)[21:24].norm()),
        "proj_diff_norm": float(diff.norm()),
        "proj_pos_norm": float(proj[0, 0].norm()),
        "proj_neg_norm": float(proj[0, 1].norm()),
        "proj_weight_outcome_block_norm": float(w[:, 21:24].norm()),
        "outcome_contrib_norm": float(outcome_contrib.norm()),
        "note": ("proj(pos)-proj(neg) equals LayerNorm(proj linear output) diff; "
                 "LayerNorm is not linear, so the norm is reported alongside the "
                 "raw outcome-dim content diff (dims 21:24) and the linear "
                 "outcome-block contribution."),
    }
    print("[projector_check] proj(pos)-proj(neg) norm = "
          f"{result['proj_diff_norm']:.6f} | content diff dims 21:24 norm = "
          f"{result['content_diff_norm_dims_21_24']:.6f} | "
          f"linear outcome contribution norm = {result['outcome_contrib_norm']:.6f}",
          flush=True)
    return result


# --- Part A: natural trajectory audit ------------------------------------------

def _ws_key(ws: Dict[str, Any]) -> Tuple:
    return (ws.get("last_action"), ws.get("last_target_shape"),
            ws.get("last_target_color"), ws.get("last_outcome_status"))


def run_part_a(ckpt: Path) -> Dict[str, Any]:
    from mochi.terrarium.population_session import PopulationSession

    calc = SalienceCalculator()
    records: List[Dict[str, Any]] = []
    per_seed: Dict[str, Any] = {}
    t0 = time.time()
    for seed in PART_A_SEEDS:
        sess = PopulationSession(
            checkpoint_path=ckpt,
            habitat_profile="layered_habitat",
            care_profile="cozy-v3",
            count=PART_A_COUNT,
            seed=seed,
            family_demo=True,
            speech_adapter_path=str(SPEECH_ADAPTER_PATH),
            motor_adapter_path=str(MOTOR_ADAPTER_PATH),
        )
        for _ in range(PART_A_TICKS):
            audits = sess.runtime.step()
            for actor_id in sorted(audits):
                a = audits[actor_id]
                out = a["outcome"]
                ex = a["executed_action"]
                prop = a["proposed_action"]
                sal, should_write, reasons = calc.calculate(SalienceSignal(
                    body_state_before=a["body_state"],
                    body_state_after=out["body_state_after"],
                    outcome={
                        "status": out["status"],
                        "reward": out["reward"],
                        "nutrition_gained": out["nutrition_gained"],
                        "displacement": out["displacement"],
                    },
                ))
                records.append({
                    "seed": seed,
                    "actor": actor_id,
                    "tick": a["tick"],
                    "proposed_verb": prop["verb"],
                    "executed_verb": ex["verb"],
                    "status": ex["status"],
                    "source": ex.get("source"),
                    "reward": out["reward"],
                    "nutrition_gained": out["nutrition_gained"],
                    "displacement": out["displacement"],
                    "memory_written": out.get("memory_written"),
                    "salience_recheck": sal,
                    "salience_should_write": should_write,
                    "salience_reasons": reasons,
                    "working_state": a["observation"]["working_state"],
                })
            del audits
        print(f"[part_a] seed {seed} done ({time.time() - t0:.1f}s elapsed)", flush=True)
        per_seed[str(seed)] = {"actor_ids": sorted({r["actor"] for r in records if r["seed"] == seed})}

    # --- aggregate ---
    def counts(key: str) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in records:
            c[r[key]] = c.get(r[key], 0) + 1
        return dict(sorted(c.items()))

    rewards = [float(r["reward"]) for r in records]
    written = [r for r in records if r["memory_written"] is not None]
    not_written = [r for r in records if r["memory_written"] is None]
    mismatches = sum(
        1 for r in records
        if bool(r["salience_should_write"]) != (r["memory_written"] is not None)
    )

    def by_verb(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for v in VERBS:
            sub = [r for r in rows if r["proposed_verb"] == v]
            if not sub:
                continue
            w = sum(1 for r in sub if r["memory_written"] is not None)
            sals = [r["salience_recheck"] for r in sub]
            out[v] = {
                "n": len(sub),
                "written": w,
                "not_written": len(sub) - w,
                "mean_salience": float(np.mean(sals)) if sals else None,
                "salience_below_0.25": sum(1 for s in sals if s < 0.25),
                "example_reasons": next(
                    (r["salience_reasons"] for r in sub if r["memory_written"] is None
                     and r["salience_reasons"]), []),
            }
        return out

    def by_status(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for st in sorted({r["status"] for r in rows}):
            sub = [r for r in rows if r["status"] == st]
            out[st] = {
                "n": len(sub),
                "written": sum(1 for r in sub if r["memory_written"] is not None),
                "not_written": sum(1 for r in sub if r["memory_written"] is None),
            }
        return out

    # working-state persistence: per (seed, actor) tick-ordered series, run
    # lengths of identical (last_action, shape, color, status) records where
    # last_action is a non-WAIT action.
    persist_lengths: Dict[int, int] = {}
    series: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in records:
        series.setdefault((r["seed"], r["actor"]), []).append(r)
    nonwait_runs = 0
    for key, rows in series.items():
        rows.sort(key=lambda r: r["tick"])
        i = 0
        while i < len(rows):
            ws = rows[i]["working_state"]
            if ws.get("last_action") in (None, "wait"):
                i += 1
                continue
            k = _ws_key(ws)
            j = i
            while j + 1 < len(rows) and _ws_key(rows[j + 1]["working_state"]) == k \
                    and rows[j + 1]["working_state"].get("last_action") not in (None, "wait"):
                j += 1
            length = j - i + 1
            persist_lengths[length] = persist_lengths.get(length, 0) + 1
            nonwait_runs += 1
            i = j + 1

    n = len(records)
    aggregate = {
        "actor_ticks_total": n,
        "proposed_verb_counts": counts("proposed_verb"),
        "proposed_verb_rates": {k: v / n for k, v in counts("proposed_verb").items()},
        "executed_verb_counts": counts("executed_verb"),
        "executed_verb_rates": {k: v / n for k, v in counts("executed_verb").items()},
        "status_counts": counts("status"),
        "reward": {
            "n": n,
            "gt0": sum(1 for r in rewards if r > 0),
            "eq0": sum(1 for r in rewards if r == 0),
            "lt0": sum(1 for r in rewards if r < 0),
            "min": min(rewards),
            "max": max(rewards),
            "mean": float(np.mean(rewards)),
        },
        "memory_writes": {
            "written": len(written),
            "not_written": len(not_written),
            "by_proposed_verb": by_verb(records),
            "by_status": by_status(records),
            "salience_recheck_mismatches": mismatches,
            "salience_threshold": calc.threshold,
        },
        "working_state_nonwait_persistence": {
            "method": ("per (seed, actor) tick-ordered series of observation.working_state; "
                       "run length = consecutive ticks with identical "
                       "(last_action, last_target_shape, last_target_color, "
                       "last_outcome_status) where last_action is non-WAIT"),
            "nonwait_runs": nonwait_runs,
            "run_length_counts": {str(k): v for k, v in sorted(persist_lengths.items())},
            "mean_run_length": (
                float(sum(k * v for k, v in persist_lengths.items()) / nonwait_runs)
                if nonwait_runs else None
            ),
        },
    }
    return {
        "seeds": PART_A_SEEDS,
        "ticks_per_seed": PART_A_TICKS,
        "actors_per_seed": PART_A_COUNT,
        "habitat_profile": "layered_habitat",
        "care_profile": "cozy-v3",
        "family_demo": True,
        "per_seed": per_seed,
        "aggregate": aggregate,
    }


# --- Part B: matched-state counterfactual probe ---------------------------------

def _make_entity(eid: str, shape: ShapeType, color: ColorType, distance: float) -> PerceivedEntity:
    return PerceivedEntity(
        id=eid, shape=shape, color=color, entity_type=EntityType.FOOD,
        rel_x=distance, rel_y=0.0, distance=distance,
        is_edible=True, is_movable=True, is_inspectable=True,
    )


def _cue_name(cue: Tuple[ShapeType, ColorType]) -> str:
    return f"{cue[0].value}_{cue[1].value}"


def _a_cue_for(b_cue: Tuple[ShapeType, ColorType]) -> Tuple[ShapeType, ColorType]:
    """Distinct prior-target cue A != B (step of 8 over the 16 combos never collides)."""
    return FULL_CUES[(FULL_CUES.index(b_cue) + 8) % len(FULL_CUES)]


def _build_engram(obs_a: Observation, ent_a: PerceivedEntity, arm_name: str,
                  body: BodyState) -> Engram:
    arm = ARMS[arm_name]
    return Engram.create(
        key=build_retrieval_key(obs_a, target_entity=ent_a),
        content=EngramContent(
            perceptual_features=build_perceptual_features(ent_a),
            body_state_before=body.to_dict(),
            action_verb=arm["verb"],
            outcome_delta=dict(arm["delta"]),
            target_id=ent_a.id,
        ),
        metadata=EngramMetadata(timestamp=19, salience=0.5, strength=1.0),
        engram_id=f"eng_{arm_name}_{ent_a.id}",
    )


def _working_state(regime: str, arm_name: str, ent_a: PerceivedEntity,
                   ent_b: PerceivedEntity, contact: bool) -> WorkingInteractionState:
    if regime.startswith("r1"):
        arm = ARMS[arm_name]
        return WorkingInteractionState(
            last_action=ActionVerb(arm["ws_verb"]),
            last_target_shape=ent_a.shape,
            last_target_color=ent_a.color,
            last_outcome_status=ActionStatus(arm["ws_status"]),
            ticks_since_action=0,
            recently_inspected=False,
            contact_state=contact,
        )
    if regime == "r2_wait":
        return WorkingInteractionState(
            last_action=ActionVerb.WAIT,
            last_target_shape=ent_b.shape,
            last_target_color=ent_b.color,
            last_outcome_status=ActionStatus.SUCCESS,
            ticks_since_action=2,
            recently_inspected=False,
            contact_state=False,
        )
    return WorkingInteractionState(  # r2_look
        last_action=ActionVerb.LOOK,
        last_target_shape=ent_b.shape,
        last_target_color=ent_b.color,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=0,
        recently_inspected=True,
        contact_state=False,
    )


def run_condition(brain: Any, obs: Observation, mems: List[Engram], adapter_on: bool,
                  rng_state: Any) -> Dict[str, Any]:
    """One matched-state evaluation: hidden captures + probabilities + speech."""
    brain.action_selector.rng.setstate(rng_state)
    brain.motor_adapter.enabled.fill_(bool(adapter_on))
    brain.context.clear()  # motor path must see no dialogue text

    batch = brain.encoder.encode([obs])
    if mems:
        mem_embeds, mem_mask = brain.memory_projector.project_engrams(
            [mems], max_memories=brain.max_retrieved_memories, device=brain.device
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
                memories=[mems] if mems else None,
                observations=[obs],
            )
    finally:
        handle.remove()
    aq_final = last_hidden[:, -1, :].detach().clone()
    block_4 = captured["block_4"]

    with torch.no_grad():
        probs = brain.get_action_probabilities(
            obs, explicit_memories=list(mems), force_disable_memory=False
        )

    # Speech step-0 activation + grounded reply on 'Are you happy?'.
    brain.context.clear()
    brain.context.append_text(SPEECH_PROMPT, brain.tokenizer)
    text_ids = brain.context.to_tensor(brain.device)
    inputs_embeds, attention_mask, position_ids = brain.build_prefix_inputs(
        batch, text_ids,
        memory_embeds=mem_embeds, memory_mask=mem_mask, query_type="speech",
    )
    with torch.no_grad():
        speech_hidden = brain.forward_speech_hidden(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
    if isinstance(speech_hidden, tuple):
        speech_hidden = speech_hidden[0]
    speech_vec = speech_hidden[:, -1, :].detach().clone()
    reply = brain.generate_grounded_speech(
        obs, max_new_tokens=16, temperature=0.0, current_question=QUESTION,
        explicit_memories=list(mems),
    )
    return {
        "block_4": block_4.squeeze(0).numpy(),
        "action_query_final": aq_final.squeeze(0).numpy(),
        "speech_hidden": speech_vec.squeeze(0).numpy(),
        "post_mask_verb_probabilities": probs["post_mask_verb_probabilities"],
        "raw_verb_probabilities": probs["raw_verb_probabilities"],
        "selected_verb": probs["selected_verb"],
        "selected_target_id": probs["selected_target_id"],
        "speech_reply": reply,
    }


def run_part_b(brain: Any) -> Dict[str, Any]:
    rng_state = brain.action_selector.rng.getstate()
    records: List[Dict[str, Any]] = []
    t0 = time.time()
    n_done = 0
    total = (len(B_CUES) * 2 * len(PHYSIOLOGIES) * len(DISTANCES)
             * len(ARMS) * len(REGIMES) * 2)
    for b_cue in B_CUES:
        a_cue_neq = _a_cue_for(b_cue)
        for acue in ("neq", "eq"):
            a_cue = a_cue_neq if acue == "neq" else b_cue
            a_id = "ent_a" if acue == "neq" else "ent_a_samecue"
            for phys_name, body in PHYSIOLOGIES.items():
                for dist_name, dist in DISTANCES.items():
                    ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], dist)
                    ent_a = _make_entity(a_id, a_cue[0], a_cue[1], 0.8)
                    obs_a = Observation(
                        tick=19, body_state=body,
                        perceived_entities=[ent_a], attended_target_id=ent_a.id,
                    )
                    for arm_name in ARMS:
                        mems = [_build_engram(obs_a, ent_a, arm_name, body)]
                        for regime in REGIMES:
                            use_mems = [] if regime == "r1_nomem" else mems
                            ws = _working_state(regime, arm_name, ent_a, ent_b,
                                                contact=(dist_name == "reach"))
                            obs = Observation(
                                tick=20, body_state=body,
                                perceived_entities=[ent_b], attended_target_id="ent_b",
                                working_state=ws,
                            )
                            for adapter_on in (True, False):
                                out = run_condition(brain, obs, use_mems, adapter_on, rng_state)
                                records.append({
                                    "adapter_on": adapter_on,
                                    "regime": regime,
                                    "acue": acue,
                                    "cue_b": _cue_name(b_cue),
                                    "cue_a": _cue_name(a_cue),
                                    "phys": phys_name,
                                    "dist": dist_name,
                                    "arm": arm_name,
                                    "arm_group": ARMS[arm_name]["group"],
                                    "post_mask_verb_probabilities": out["post_mask_verb_probabilities"],
                                    "raw_verb_probabilities": out["raw_verb_probabilities"],
                                    "selected_verb": out["selected_verb"],
                                    "selected_target_id": out["selected_target_id"],
                                    "block_4_norm": float(np.linalg.norm(out["block_4"])),
                                    "action_query_final_norm": float(np.linalg.norm(out["action_query_final"])),
                                    "speech_hidden_norm": float(np.linalg.norm(out["speech_hidden"])),
                                    "speech_reply": out["speech_reply"],
                                    "_block_4": out["block_4"],
                                    "_action_query_final": out["action_query_final"],
                                    "_speech_hidden": out["speech_hidden"],
                                })
                                n_done += 1
                                if n_done % 256 == 0:
                                    print(f"[part_b] {n_done}/{total} conditions "
                                          f"({time.time() - t0:.1f}s)", flush=True)
    print(f"[part_b] all {n_done} conditions done ({time.time() - t0:.1f}s)", flush=True)

    # --- probes: Pos vs Neg history, per adapter, regime-group, activation ---
    activations = ("block_4", "action_query_final", "speech_hidden")
    probe_groups = {
        "immediate_working": lambda r: r["regime"] in ("r1_mem", "r1_nomem"),
        "post_override_BneqA": lambda r: r["regime"] in ("r2_wait", "r2_look") and r["acue"] == "neq",
        "post_override_BeqA": lambda r: r["regime"] in ("r2_wait", "r2_look") and r["acue"] == "eq",
    }
    probes: Dict[str, Any] = {}
    for adapter_on in (True, False):
        probes[str(adapter_on)] = {}
        for gname, pred in probe_groups.items():
            labeled = [r for r in records
                       if r["adapter_on"] == adapter_on and pred(r)
                       and r["arm_group"] in ("Positive", "Negative")]
            y = np.array([1 if r["arm_group"] == "Positive" else 0 for r in labeled])
            cues = [r["cue_b"] for r in labeled]
            phys = [r["phys"] for r in labeled]
            probes[str(adapter_on)][gname] = {}
            for act in activations:
                X = np.stack([r[f"_{act}"] for r in labeled])
                probes[str(adapter_on)][gname][act] = evaluate_probe(X, y, cues, phys)

    # --- behavioral deltas ---
    def delta_stats(adapter_on: bool, pair: Tuple[str, str]) -> Dict[str, Any]:
        pos_arm, neg_arm = pair
        per_regime: Dict[str, Dict[str, Any]] = {}
        all_mean_abs: List[float] = []
        max_abs = 0.0
        flips = 0
        n_cond = 0
        for regime in REGIMES:
            for acue in ("neq", "eq"):
                for b_cue in B_CUES:
                    cname = _cue_name(b_cue)
                    for phys in PHYSIOLOGIES:
                        for dist in DISTANCES:
                            key = (regime, acue, cname, phys, dist)
                            recs = {(r["arm"]): r for r in records
                                    if r["adapter_on"] == adapter_on
                                    and r["regime"] == regime and r["acue"] == acue
                                    and r["cue_b"] == cname and r["phys"] == phys
                                    and r["dist"] == dist}
                            if pos_arm not in recs or neg_arm not in recs:
                                continue
                            pp = recs[pos_arm]["post_mask_verb_probabilities"]
                            pn = recs[neg_arm]["post_mask_verb_probabilities"]
                            d = {v: pp[v] - pn[v] for v in VERBS}
                            mean_abs = float(np.mean([abs(x) for x in d.values()]))
                            all_mean_abs.append(mean_abs)
                            max_abs = max(max_abs, float(max(abs(x) for x in d.values())))
                            if max(pp, key=pp.get) != max(pn, key=pn.get):
                                flips += 1
                            n_cond += 1
                            agg = per_regime.setdefault(regime, {
                                "n_conditions": 0, "mean_abs_dP_sum": 0.0,
                                "max_abs_dP": 0.0, "verb_flip_count": 0})
                            agg["n_conditions"] += 1
                            agg["mean_abs_dP_sum"] += mean_abs
                            agg["max_abs_dP"] = max(agg["max_abs_dP"],
                                                    float(max(abs(x) for x in d.values())))
                            agg["verb_flip_count"] += int(
                                max(pp, key=pp.get) != max(pn, key=pn.get))
        for regime, agg in per_regime.items():
            agg["mean_abs_dP"] = agg.pop("mean_abs_dP_sum") / agg["n_conditions"]
            agg["verb_flip_rate"] = agg["verb_flip_count"] / agg["n_conditions"]
        return {
            "pos_arm": pos_arm,
            "neg_arm": neg_arm,
            "n_conditions": n_cond,
            "mean_abs_dP": float(np.mean(all_mean_abs)) if all_mean_abs else None,
            "max_abs_dP": max_abs,
            "verb_flip_count": flips,
            "verb_flip_rate": flips / n_cond if n_cond else None,
            "per_regime": per_regime,
        }

    def mean_P_by_arm(adapter_on: bool) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for arm in ARMS:
            rows = [r for r in records if r["adapter_on"] == adapter_on and r["arm"] == arm]
            if not rows:
                continue
            out[arm] = {
                v: float(np.mean([r["post_mask_verb_probabilities"][v] for r in rows]))
                for v in VERBS
            }
        return out

    def speech_samples(adapter_on: bool, k: int = 8) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for arm in ARMS:
            rows = [r for r in records if r["adapter_on"] == adapter_on and r["arm"] == arm]
            out[arm] = [r["speech_reply"] for r in rows[:k]]
        return out

    behavioral: Dict[str, Any] = {}
    for adapter_on in (True, False):
        behavioral[str(adapter_on)] = {
            "pairs": {
                "positive_eat_vs_negative_rejected": delta_stats(
                    adapter_on, ("positive_eat", "negative_rejected")),
                "positive_push_vs_negative_research": delta_stats(
                    adapter_on, ("positive_push", "negative_research")),
            },
            "mean_post_mask_P_by_verb_by_arm": mean_P_by_arm(adapter_on),
            "speech_reply_samples": speech_samples(adapter_on),
        }

    # strip raw vectors from the serialized records
    slim = []
    for r in records:
        slim.append({k: v for k, v in r.items() if not k.startswith("_")})

    return {
        "design": {
            "b_cues": [_cue_name(c) for c in B_CUES],
            "a_cue_rule": "A != B: FULL_CUES[(idx(B)+8) % 16]; A == B control: same cue, distinct id",
            "physiologies": {k: v.to_dict() for k, v in PHYSIOLOGIES.items()},
            "distances": DISTANCES,
            "arms": {k: {"group": v["group"], "verb": v["verb"],
                         "ws_verb": v["ws_verb"], "ws_status": v["ws_status"],
                         "outcome_delta": v["delta"]} for k, v in ARMS.items()},
            "regimes": list(REGIMES),
            "question": QUESTION,
            "adapter_states": [True, False],
        },
        "n_conditions": len(records),
        "probes": probes,
        "behavioral_deltas": behavioral,
        "conditions": slim,
    }


# --- main -----------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print(f"[affect_1] repo_root={REPO_ROOT}", flush=True)
    brain, ckpt = load_brain()
    print(f"[affect_1] brain loaded, checkpoint={ckpt}", flush=True)

    from mochi.checkpoints import checkpoint_identity
    identity = checkpoint_identity(ckpt)

    proj_check = projector_check(brain)

    print("[affect_1] starting Part A (population trajectory audit)...", flush=True)
    part_a = run_part_a(ckpt)
    print(f"[affect_1] Part A done ({time.time() - t0:.1f}s)", flush=True)

    print("[affect_1] starting Part B (matched-state counterfactual probe)...", flush=True)
    part_b = run_part_b(brain)
    print(f"[affect_1] Part B done ({time.time() - t0:.1f}s)", flush=True)

    artifact = {
        "experiment": "affect_1.phase_a_audit",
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
        "projector_check": proj_check,
        "part_a": part_a,
        "part_b": part_b,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1)
    size_mb = ARTIFACT_PATH.stat().st_size / 1e6
    print(f"[affect_1] wrote {ARTIFACT_PATH} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s",
          flush=True)

    agg = part_a["aggregate"]
    print("[affect_1] Part A: proposed verbs =", agg["proposed_verb_counts"], flush=True)
    print("[affect_1] Part A: statuses =", agg["status_counts"], flush=True)
    print("[affect_1] Part A: reward =", agg["reward"], flush=True)
    print("[affect_1] Part A: memory written/not =",
          agg["memory_writes"]["written"], "/", agg["memory_writes"]["not_written"],
          "salience mismatches =", agg["memory_writes"]["salience_recheck_mismatches"],
          flush=True)


if __name__ == "__main__":
    main()

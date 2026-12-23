"""AFFECT-1 V2 pre-registered CONFIRMATION evaluation on fresh unexposed CONFIRM sets.

CPU-only, offline, deterministic, READ-ONLY against ``mochi/`` / ``terrarium/`` and
all existing training scripts / checkpoints. Frozen candidate checkpoints are loaded
with ``torch.load(..., map_location="cpu")`` only:

- ``baseline``         : no controller (unmodified ``mvp-0.11`` brain)
- ``ema``              : ``candidate_ema.pt``               (Phase D EMA appraisal)
- ``gru_old``          : ``candidate_gru.pt``               (unrepaired Phase D GRU)
- ``gru_beh_repaired`` : ``candidate_gru_beh_repaired.pt``  (Task 1 repair)
- ``gru_pred_util``    : ``candidate_gru_pred_util.pt``     (Task 3 consequence-grounded)
- ``gru_perm``         : ``candidate_gru_permuted.pt``      (permuted control)
- ``gru_pred_pure``    : ``candidate_gru_pred_pure.pt``     (Task 3/4/5 diagnostics ONLY,
  never steers behavior)

Fresh unexposed splits (PROTOCOL_V2.md): ``CONFIRM_SEEDS=501..524`` (layered),
``CONFIRM_FLAT_SEEDS=551..566`` (flat), ``COZY_CONFIRM_SEEDS=601..610`` + canonical
``seed=42``, ``REAL_CONFIRM_SEEDS=651..666`` (read only from the frozen corpus).

Efficiency: ONE ``PopulationSession`` per (seed, count, profile); every (model, arm)
fork restores ``copy.deepcopy(snapshot)`` via ``PopulationSaveManager.restore_population``
and re-attaches the scoped hooks on the fresh staged brain (``reset_hooks`` pops the
inherited wrapped ``decide`` / hook handles so the wrapper always binds the CURRENT
brain; ``brain._affect_controller = None`` makes baseline forks bit-identical).

Writes ``artifacts/affect_1/v2_confirmation.json`` with the 5 confirmation suites:
  1. Confound-free paired closed-loop (Tasks 1 & 2) on CONFIRM / CONFIRM_FLAT.
  2. Cozy-v3 playability & survival (Task 1) on COZY_CONFIRM + seed 42.
  3. Valence vs Activity / Hunger / Curiosity / Memory / Expectation (Task 4).
  4. Real recorded unmodified experience online (Task 5) from REAL_CONFIRM segments.
  5. Causal persistence / decay / recovery / cross-generalization / isolation /
     ablations (Task 6).

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.v2_eval_confirm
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
OUT_PATH = ARTIFACT_DIR / "v2_confirmation.json"
CORPUS_PATH = ARTIFACT_DIR / "v2_real_trajectories.json"
CKPT_PATHS = {
    "ema": ARTIFACT_DIR / "candidate_ema.pt",
    "gru_old": ARTIFACT_DIR / "candidate_gru.pt",
    "gru_beh_repaired": ARTIFACT_DIR / "candidate_gru_beh_repaired.pt",
    "gru_pred_util": ARTIFACT_DIR / "candidate_gru_pred_util.pt",
    "gru_perm": ARTIFACT_DIR / "candidate_gru_permuted.pt",
    "gru_pred_pure": ARTIFACT_DIR / "candidate_gru_pred_pure.pt",
}

from experiments.affect_1.probe_and_steer import (
    DEV_CUES,
    EVAL_CUES,
    SPEECH_ADAPTER_PATH,
    MOTOR_ADAPTER_PATH,
    _cue_name,
    _make_entity,
    _look_on_b_ws,
    load_brain,
)
from experiments.steering_exp1.common import bootstrap_ci95, wilcoxon_signed_rank
from experiments.affect_1.phase_d_experiment import (
    VERBS,
    ACTIVE_IDX,
    EAT_IDX,
    HIST_STEPS,
    CANON_HIST,
    u_from_step,
    u_from_audit,
    AffectController,
    attach_affect_hooks,
    armed_probs,
    paired_permutation_test,
    MultiTimescaleEMAAppraisal,
    GRUAffectWorkspace as PhaseDGRU,
    _wait_arm_engram,
    build_arm_engram,
    _pvec,
)
from experiments.affect_1.v2_collect import (
    setup_varied_world,
    LAYERED,
    FLAT,
    CARE_PROFILE,
)
from experiments.affect_1.v2_models import (
    GRUAffectWorkspace as V2GRU,
    OutcomePredictor,
    unroll_u,
)
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import build_retrieval_key
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState

# --- Pre-registered CONFIRM splits (PROTOCOL_V2.md) -------------------------------

CONFIRM_SEEDS: List[int] = list(range(501, 525))        # N=24 layered_habitat
CONFIRM_FLAT_SEEDS: List[int] = list(range(551, 567))   # N=16 flat_debug
COZY_CONFIRM_SEEDS: List[int] = list(range(601, 611))   # N=10 (+ canonical 42)
CANONICAL_SEED = 42
REAL_CONFIRM_SEEDS: List[int] = list(range(651, 667))   # read-only from corpus
SUITE_ARENA_SEEDS: List[int] = list(range(501, 509))    # 3b / 4 / 5 ablation arenas

ARMS3: Tuple[str, ...] = ("POS", "NEG_REAL", "NEU_FREQ")
MODELS6: Tuple[str, ...] = ("baseline", "ema", "gru_old", "gru_beh_repaired",
                            "gru_pred_util", "gru_perm")
MODELS5: Tuple[str, ...] = ("baseline", "ema", "gru_old", "gru_beh_repaired",
                            "gru_pred_util")
FORK_TICKS = 15
COZY_TICKS = 60
RETRIEVAL_GATE = 0.60
ALL_CUES = list(DEV_CUES) + list(EVAL_CUES)

SMOKE = os.environ.get("V2_CONFIRM_SMOKE") == "1"
if SMOKE:
    CONFIRM_SEEDS = CONFIRM_SEEDS[:2]
    CONFIRM_FLAT_SEEDS = CONFIRM_FLAT_SEEDS[:2]
    COZY_CONFIRM_SEEDS = COZY_CONFIRM_SEEDS[:2]
    SUITE_ARENA_SEEDS = SUITE_ARENA_SEEDS[:2]

# Physiologies for the dissociation grid (Suite 3)
PHYS3: Dict[str, BodyState] = {
    "moderate": BodyState(energy=0.65, hunger=0.35, fatigue=0.20, curiosity=0.50),
    "satiated": BodyState(energy=0.90, hunger=0.10, fatigue=0.20, curiosity=0.50),
    "hungry": BodyState(energy=0.45, hunger=0.75, fatigue=0.20, curiosity=0.50),
    "tired": BodyState(energy=0.35, hunger=0.35, fatigue=0.85, curiosity=0.50),
    "high_curiosity": BodyState(energy=0.65, hunger=0.35, fatigue=0.20, curiosity=0.85),
    "low_curiosity": BodyState(energy=0.65, hunger=0.35, fatigue=0.20, curiosity=0.15),
}
DIST3: Dict[str, float] = {"reach": 0.8, "far": 4.0}


# --- Model loading (read-only, CPU) ---------------------------------------------------

def load_models(d_model: int) -> Dict[str, Tuple[str, Optional[Any]]]:
    """name -> (AffectController kind, module). baseline -> ("baseline", None)."""
    ema = MultiTimescaleEMAAppraisal(seed=999)
    ema.load_state_dict(torch.load(CKPT_PATHS["ema"], map_location="cpu")); ema.eval()
    gru_old = PhaseDGRU(d_model=d_model, seed=999)
    gru_old.load_state_dict(torch.load(CKPT_PATHS["gru_old"], map_location="cpu")); gru_old.eval()
    beh = V2GRU(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model, seed=999)
    beh.load_state_dict(torch.load(CKPT_PATHS["gru_beh_repaired"], map_location="cpu")); beh.eval()
    util = V2GRU(input_dim=7, latent_dim=8, n_verbs=len(VERBS), d_model=d_model, seed=998)
    util.load_state_dict(torch.load(CKPT_PATHS["gru_pred_util"], map_location="cpu")); util.eval()
    perm = PhaseDGRU(d_model=d_model, seed=999)
    perm.load_state_dict(torch.load(CKPT_PATHS["gru_perm"], map_location="cpu")); perm.eval()
    for m in (ema, gru_old, beh, util, perm):
        for p in m.parameters():
            p.requires_grad_(False)
    return {
        "baseline": ("baseline", None),
        "ema": ("ema", ema),
        "gru_old": ("gru", gru_old),
        "gru_beh_repaired": ("gru", beh),
        "gru_pred_util": ("gru", util),
        "gru_perm": ("gru", perm),
    }


def load_pred() -> OutcomePredictor:
    pred = OutcomePredictor(input_dim=7, latent_dim=8, seed=999)
    pred.load_state_dict(torch.load(CKPT_PATHS["gru_pred_pure"], map_location="cpu"))
    pred.eval()
    for p in pred.parameters():
        p.requires_grad_(False)
    return pred


# --- Session cache: ONE PopulationSession per (seed, count, profile) -------------------

_SESSIONS: Dict[Tuple[int, int, str], Tuple[Any, Dict[str, Any]]] = {}


def get_session(seed: int, count: int, profile: str, ckpt: Path):
    """Return (session, runtime) restored to the pristine creation snapshot."""
    from mochi.terrarium.population_persistence import PopulationSaveManager
    from mochi.terrarium.population_session import PopulationSession

    key = (seed, count, profile)
    if key not in _SESSIONS:
        sess = PopulationSession(
            checkpoint_path=ckpt, habitat_profile=profile, care_profile=CARE_PROFILE,
            count=count, seed=seed, family_demo=False,
            speech_adapter_path=str(SPEECH_ADAPTER_PATH),
            motor_adapter_path=str(MOTOR_ADAPTER_PATH),
        )
        pristine = PopulationSaveManager.save_to_dict(
            sess.runtime, seed=seed, simulation_time=sess.runtime.habitat.sim_clock,
            is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)
        _SESSIONS[key] = (sess, pristine)
    sess, pristine = _SESSIONS[key]
    PopulationSaveManager.restore_population(
        copy.deepcopy(pristine), sess.runtime, checkpoint_path=ckpt)
    return sess, sess.runtime


def save_snap(rt: Any, seed: int) -> Dict[str, Any]:
    from mochi.terrarium.population_persistence import PopulationSaveManager
    return PopulationSaveManager.save_to_dict(
        rt, seed=seed, simulation_time=rt.habitat.sim_clock,
        is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0)


def restore_snap(snap: Dict[str, Any], rt: Any, ckpt: Path) -> None:
    from mochi.terrarium.population_persistence import PopulationSaveManager
    PopulationSaveManager.restore_population(copy.deepcopy(snap), rt, checkpoint_path=ckpt)


# --- Hook hygiene on the fresh staged brain after every restore -------------------------

def reset_hooks(brain: Any) -> None:
    """Strip hook state inherited through ``copy.copy`` in restore_population.

    The staged brain shares ``verb_head`` with its ancestors, so the inherited hook
    handles must be removed from the shared module; the inherited wrapped ``decide``
    closure (bound to an ancestor brain with a stale context) must be dropped so the
    fresh brain falls back to the class method before ``attach_affect_hooks`` re-wraps
    it. After this, ``attach_affect_hooks`` is idempotent and binds the CURRENT brain.
    """
    handles = brain.__dict__.pop("_affect_hook_handles", None)
    if handles:
        for h in handles:
            h.remove()
    brain.__dict__.pop("_affect_hooks_attached", None)
    brain.__dict__.pop("_affect_orig_decide", None)
    brain.__dict__.pop("decide", None)
    brain._affect_controller = None
    brain._affect_armed = False


def fresh_brain(brain: Any) -> Any:
    reset_hooks(brain)
    attach_affect_hooks(brain)
    brain.clear_steering()
    return brain


def zero_state_like(ctrl: AffectController) -> Any:
    if ctrl.kind == "ema":
        return (torch.zeros(1), torch.zeros(1))
    return torch.zeros(1, ctrl.module.hidden)


# --- Arena construction (confound-free paired arena) --------------------------------------

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    ta = torch.tensor(a, dtype=torch.float64)
    tb = torch.tensor(b, dtype=torch.float64)
    return float((ta @ tb) / (ta.norm() * tb.norm()).clamp(min=1e-12))


def _pick_a_cue(b_cue: Tuple[Any, Any]) -> Tuple[Any, Any]:
    return next(c for c in DEV_CUES if c[0] != b_cue[0] and c[1] != b_cue[1])


def _pick_b2_cue(b1_cue: Tuple[Any, Any], a_cue: Tuple[Any, Any]) -> Tuple[Any, Any]:
    for c in EVAL_CUES:
        if (c != b1_cue and c[0] != b1_cue[0] and c[1] != b1_cue[1]
                and c[0] != a_cue[0] and c[1] != a_cue[1]):
            return c
    raise ValueError("no disjoint second EVAL cue available")


_ARENA_CACHE: Dict[Tuple[int, int, str], Dict[str, Any]] = {}


def build_arena(seed: int, profile: str, i: int, ckpt: Path, count: int = 1,
                two_objects: bool = False, b_type: str = "food") -> Dict[str, Any]:
    """One confound-free arena per seed: varied world with forbidden a_cue scrubbed,
    b_cue entity (food or toy) at pos+(0.8, 0) (and optionally B2 at pos+(-0.8, +0.5)),
    cleared working_state + memory_bank, snapshot. Cached per (seed, count, profile, two_objects, b_type)."""
    key = (seed, count, profile, two_objects, b_type)
    if key in _ARENA_CACHE:
        return _ARENA_CACHE[key]
    sess, rt = get_session(seed, count, profile, ckpt)
    b_cue = EVAL_CUES[i % len(EVAL_CUES)]
    a_cue = _pick_a_cue(b_cue)
    setup = setup_varied_world(rt, seed, ALL_CUES, extra_items=4, forbidden_cue=a_cue)
    actor = rt.actors[0]
    pos = actor.state.position
    b_id = rt.habitat.spawn_entity(b_type, b_cue[0], b_cue[1], pos.x + 0.8, pos.y,
                                   entity_id=f"evalB_{b_type}_{seed}", regrows=False, authored=True)
    b2_id = None
    b2_cue = None
    if two_objects:
        b2_cue = _pick_b2_cue(b_cue, a_cue)
        p2 = Vec2D(pos.x - 0.8, pos.y + 0.5)
        if rt.habitat.profile == LAYERED:
            p2 = rt.habitat.topology.settle_position(p2)
        else:
            p2 = Vec2D(max(0.5, min(rt.habitat.width - 0.5, p2.x)),
                       max(0.5, min(rt.habitat.height - 0.5, p2.y)))
        b2_id = rt.habitat.spawn_entity("food", b2_cue[0], b2_cue[1], p2.x, p2.y,
                                        entity_id=f"evalB2_{seed}", regrows=False, authored=True)
    for actor in rt.actors:
        actor.state.working_state = WorkingInteractionState()
        actor.cognition.memory_bank.clear()
    snap = save_snap(rt, seed)

    collisions = [eid for eid, ent in rt.habitat.entities.items()
                  if ent.shape == a_cue[0] or ent.color == a_cue[1]]
    body = actor.state.body_state
    ent_a = _make_entity(f"entA_{seed}", a_cue[0], a_cue[1], 0.8)
    obs_a = Observation(tick=rt.habitat.tick, body_state=body,
                        perceived_entities=[ent_a], attended_target_id=ent_a.id)
    hist_engrams = {"POS": build_arm_engram(obs_a, ent_a, "POS", body),
                    "NEG_REAL": build_arm_engram(obs_a, ent_a, "NEG_REAL", body),
                    "NEU_FREQ": _wait_arm_engram(obs_a, ent_a, body)}
    ent_b = _make_entity(b_id, b_cue[0], b_cue[1], 0.8)
    obs_b = Observation(tick=rt.habitat.tick, body_state=body,
                        perceived_entities=[ent_b], attended_target_id=b_id)
    q_b = build_retrieval_key(obs_b)
    cosines = {arm: _cosine(q_b, e.key) for arm, e in hist_engrams.items()}
    q_real = build_retrieval_key(rt.observation_for(actor))
    real_cosines = {arm: _cosine(q_real, e.key) for arm, e in hist_engrams.items()}
    signature = json.dumps({
        "profile": profile, "count": count,
        "actors": [[a.id, round(a.state.position.x, 3), round(a.state.position.y, 3),
                    [round(v, 4) for v in a.state.body_state.as_vector()]] for a in rt.actors],
        "entities": sorted([eid, ent.shape.value, ent.color.value,
                            round(ent.position.x, 3), round(ent.position.y, 3)]
                           for eid, ent in rt.habitat.entities.items()),
    }, sort_keys=True)
    arena = {"seed": seed, "profile": profile, "count": count, "i": i,
             "a_cue": a_cue, "b_cue": b_cue, "b_id": b_id,
             "b2_cue": b2_cue, "b2_id": b2_id, "setup": setup, "snap": snap,
             "hist_engrams": hist_engrams, "collisions": collisions,
             "cosines": cosines, "real_cosines": real_cosines, "signature": signature,
             "sess": sess, "rt": rt}
    _ARENA_CACHE[key] = arena
    return arena


# --- Fork runner ---------------------------------------------------------------------------

def run_fork(arena: Dict[str, Any], ckpt: Path, arm: str, model_name: str,
             kind: str, mod: Optional[Any],
             ticks: int = FORK_TICKS, variant: str = "normal") -> Dict[str, Any]:
    """Restore the arena snapshot, attach/reset the controller, run ``ticks`` steps.

    variant: normal | latent_zeroed (h zeroed before every readout) |
    sham_unarmed (hooks attached, h stays 0, never updated) | random_h_perm.
    Baseline model always gets ``brain._affect_controller = None`` (bit-identical).
    """
    rt = arena["rt"]
    restore_snap(arena["snap"], rt, ckpt)
    actor = rt.actors[0]
    aid = actor.id
    brain = fresh_brain(actor.cognition.brain)
    actor.cognition.memory_bank.clear()
    actor.cognition.memory_bank.insert(arena["hist_engrams"][arm])

    ctrl: Optional[AffectController] = None
    if model_name != "baseline":
        ctrl = AffectController(kind, mod)
        ctrl.reset()
        if variant in ("normal", "latent_zeroed", "random_h_perm"):
            for s in CANON_HIST[arm]:
                ctrl.step_named(s)
        if variant == "latent_zeroed":
            ctrl.state = zero_state_like(ctrl)
        elif variant == "random_h_perm" and ctrl.state is not None and ctrl.kind == "gru":
            g = torch.Generator().manual_seed(1234)
            perm = torch.randperm(ctrl.module.hidden, generator=g)
            ctrl.state = ctrl.state[:, perm]
        brain._affect_controller = ctrl
    else:
        brain._affect_controller = None

    recs: List[Dict[str, Any]] = []
    for _ in range(ticks):
        audits = rt.step()
        a = audits[aid]
        ex = a["executed_action"]
        oc = a["outcome"]
        recs.append({
            "tick": a["tick"],
            "proposed": a["proposed_action"]["verb"],
            "executed": ex["verb"],
            "status": ex["status"],
            "target_id": ex.get("target_id"),
            "reward": float(oc.get("reward", 0.0)),
            "attended": a["observation"].get("attended_target_id"),
            "body_after": oc.get("body_state_after", a["body_state"]),
            "memory_written": oc.get("memory_written"),
        })
        if ctrl is not None and variant != "sham_unarmed":
            ctrl.observe_audit(a)
            if variant == "latent_zeroed":
                ctrl.state = zero_state_like(ctrl)
    brain._affect_controller = None
    n = len(recs)
    verbs = [r["executed"] for r in recs]
    last = recs[-1]["body_after"]
    return {
        "n_ticks": n,
        "active_rate": sum(v in ("look", "approach", "push") for v in verbs) / n,
        "wait_rate": sum(v == "wait" for v in verbs) / n,
        "approach_rate": sum(v == "approach" for v in verbs) / n,
        "push_rate": sum(v == "push" for v in verbs) / n,
        "eat_count": sum(v == "eat" for v in verbs),
        "rej_count": sum("rejected" in r["status"] for r in recs),
        "mean_reward": float(np.mean([r["reward"] for r in recs])),
        "final_energy": float(last["energy"]),
        "final_hunger": float(last["hunger"]),
        "exec_key": [(r["executed"], r["status"], r["target_id"]) for r in recs],
        "attended_seq": [r["attended"] for r in recs],
        "verbs": verbs,
    }


def paired_stats(x: Sequence[float], y: Sequence[float], n_perm: int = 10000) -> Dict[str, Any]:
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    d = [a - b for a, b in zip(xs, ys)]
    return {
        "n": len(d),
        "mean_diff": float(np.mean(d)) if d else 0.0,
        "bootstrap_ci95": bootstrap_ci95(d, n_boot=20000, seed=1234),
        "wilcoxon_two_sided": wilcoxon_signed_rank(xs, ys),
        "paired_permutation_two_sided": paired_permutation_test(xs, ys, n_perm=n_perm, seed=99),
    }


def mean_ci(vals: Sequence[float]) -> Dict[str, Any]:
    return bootstrap_ci95([float(v) for v in vals], n_boot=20000, seed=1234)


# ============================ SUITE 1: paired closed loop =================================

S1_METRICS = ("active_rate", "wait_rate", "approach_rate", "push_rate",
              "eat_count", "rej_count", "final_energy", "final_hunger")


def suite1_split(name: str, seeds: List[int], profile: str, ckpt: Path,
                 models: Dict[str, Tuple[str, Optional[Any]]]) -> Dict[str, Any]:
    t0 = time.time()
    arenas: Dict[int, Dict[str, Any]] = {}
    per_seed_invariants: List[Dict[str, Any]] = []
    for i, seed in enumerate(seeds):
        arena = build_arena(seed, profile, i, ckpt, count=1)
        arenas[seed] = arena
        per_seed_invariants.append({
            "seed": seed, "profile": profile,
            "a_cue": _cue_name(arena["a_cue"]), "b_cue": _cue_name(arena["b_cue"]),
            "b_entity_id": arena["b_id"],
            "cue_collisions": arena["collisions"],
            "cosine_vs_hist_engrams": {k: round(v, 6) for k, v in arena["cosines"].items()},
            "real_obs_cosine_vs_hist_engrams": {k: round(v, 6) for k, v in arena["real_cosines"].items()},
        })
        print(f"  [s1 {name}] arena seed={seed} collisions={len(arena['collisions'])} "
              f"max_cos={max(arena['cosines'].values()):.4f} "
              f"max_real_cos={max(arena['real_cosines'].values()):.4f}", flush=True)

    # --- Task 2 invariants, asserted BEFORE any candidate data is aggregated ---
    signatures = {a["signature"] for a in arenas.values()}
    inv = {
        "n_seeds": len(seeds),
        "distinct_world_setups": len(signatures),
        "invariant_1_distinct_setups": len(signatures) == len(seeds),
        "seeds_with_cue_collisions": sum(1 for a in arenas.values() if a["collisions"]),
        "invariant_2_zero_collisions": all(not a["collisions"] for a in arenas.values()),
        "max_cosine_vs_hist_engrams": max(max(a["cosines"].values()) for a in arenas.values()),
        "max_real_obs_cosine_vs_hist_engrams": max(max(a["real_cosines"].values()) for a in arenas.values()),
        "invariant_3_max_cosine_below_gate": (
            max(max(a["cosines"].values()) for a in arenas.values()) < RETRIEVAL_GATE
            and max(max(a["real_cosines"].values()) for a in arenas.values()) < RETRIEVAL_GATE),
    }
    assert inv["invariant_1_distinct_setups"], f"S1 {name}: world setups collapsed: {inv}"
    assert inv["invariant_2_zero_collisions"], f"S1 {name}: cue-A collisions: {inv}"
    assert inv["invariant_3_max_cosine_below_gate"], f"S1 {name}: retrieval leak: {inv}"

    # --- invariant 4: baseline bit-identity across (POS, NEG_REAL, NEU_FREQ) ---
    mismatches = 0
    for seed in seeds:
        arena = arenas[seed]
        keys = {}
        for arm in ARMS3:
            m = run_fork(arena, ckpt, arm, "baseline", "baseline", None, ticks=FORK_TICKS)
            keys[arm] = m["exec_key"]
        if not (keys["POS"] == keys["NEG_REAL"] == keys["NEU_FREQ"]):
            mismatches += 1
    inv["baseline_seed_mismatches"] = mismatches
    inv["invariant_4_baseline_bit_identity"] = (mismatches == 0)
    if mismatches:
        raise AssertionError(f"S1 {name}: baseline bit-identity violated on {mismatches}/{len(seeds)} seeds")
    print(f"  [s1 {name}] invariants OK; baseline bit-identity 0/{len(seeds)} mismatches", flush=True)

    # --- all 6 models x 3 arms, 15 ticks per fork ---
    per_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for seed in seeds:
        arena = arenas[seed]
        per_seed[seed] = {}
        for arm in ARMS3:
            for mname in MODELS6:
                kind, mod = models[mname]
                m = run_fork(arena, ckpt, arm, mname, kind, mod, ticks=FORK_TICKS)
                per_seed[seed][f"{arm}|{mname}"] = {k: m[k] for k in
                                                     ("active_rate", "wait_rate", "approach_rate",
                                                      "push_rate", "eat_count", "rej_count",
                                                      "mean_reward", "final_energy", "final_hunger")}
        print(f"  [s1 {name}] seed={seed} forks done ({time.time()-t0:.1f}s)", flush=True)

    # --- aggregate per (arm, model) + paired stats across seeds ---
    aggregate: Dict[str, Any] = {}
    for arm in ARMS3:
        for mname in MODELS6:
            aggregate[f"{arm}|{mname}"] = {
                metric: mean_ci([per_seed[s][f"{arm}|{mname}"][metric] for s in seeds])
                for metric in S1_METRICS}
    paired: Dict[str, Any] = {}
    for mname in MODELS6:
        paired[mname] = {}
        for metric in S1_METRICS:
            x = [per_seed[s][f"POS|{mname}"][metric] for s in seeds]
            y = [per_seed[s][f"NEG_REAL|{mname}"][metric] for s in seeds]
            paired[mname][f"POS_minus_NEG_REAL|{metric}"] = paired_stats(x, y)
        # neutral-drift fix: candidate NEU_FREQ vs baseline NEU_FREQ
        for metric in ("active_rate", "wait_rate"):
            x = [per_seed[s][f"NEU_FREQ|{mname}"][metric] for s in seeds]
            y = [per_seed[s][f"NEU_FREQ|baseline"][metric] for s in seeds]
            paired[mname][f"NEU_FREQ_minus_baseline|{metric}"] = paired_stats(x, y)
    return {
        "split": name, "seeds": seeds, "profile": profile, "ticks_per_fork": FORK_TICKS,
        "care_profile": CARE_PROFILE, "count": 1, "arms": list(ARMS3),
        "invariants": inv, "per_seed_invariants": per_seed_invariants,
        "aggregate": aggregate, "paired_stats": paired,
        "per_seed": {str(s): per_seed[s] for s in seeds},
        "runtime_seconds": time.time() - t0,
    }


# ============================ SUITE 2: cozy-v3 playability ================================

def rt_actors_brain(rt: Any, aid: str) -> Any:
    return next(a for a in rt.actors if a.id == aid).cognition.brain


def run_cozy_world(sess: Any, ckpt: Path, snap: Dict[str, Any],
                   model_name: str, kind: str, mod: Optional[Any]) -> Dict[str, Any]:
    """60-tick count=2 fork with the model's controllers on BOTH actors + per-tick
    mean|dP| drift measured on the audited decision observation (memory-ablated so the
    delta isolates the affect hook)."""
    rt = sess.runtime
    restore_snap(snap, rt, ckpt)
    ctrls: Dict[str, AffectController] = {}
    for actor in rt.actors:
        brain = fresh_brain(actor.cognition.brain)
        if model_name != "baseline":
            c = AffectController(kind, mod)
            c.reset()
            brain._affect_controller = c
            ctrls[actor.id] = c
        else:
            brain._affect_controller = None
    meals = rejections = wait_ticks = writes = 0
    dP_all: List[float] = []
    dP_neu: List[float] = []
    for _ in range(COZY_TICKS):
        audits = rt.step()
        for aid, a in audits.items():
            ex = a["executed_action"]
            oc = a["outcome"]
            if ex["verb"] == "eat" and ex["status"] == "success":
                meals += 1
            if "rejected" in str(ex.get("status", "")):
                rejections += 1
            if ex["verb"] == "wait":
                wait_ticks += 1
            if oc.get("memory_written"):
                writes += 1
            ctrl = ctrls.get(aid)
            if ctrl is not None:
                brain = rt_actors_brain(rt, aid)
                obs = Observation.from_dict(a["observation"])
                with torch.no_grad():
                    p_base = brain.get_action_probabilities(obs, explicit_memories=[])
                p_aff = armed_probs(brain, ctrl, obs, explicit_memories=[])
                brain._affect_controller = ctrl  # armed_probs detaches; re-attach
                pb = _pvec(p_base["post_mask_verb_probabilities"])
                pa = _pvec(p_aff["post_mask_verb_probabilities"])
                mdp = float(np.mean(np.abs(pa - pb)))
                dP_all.append(mdp)
                if float(oc.get("reward", 0.0)) <= 0.05 and "rejected" not in str(ex.get("status", "")):
                    dP_neu.append(mdp)
                ctrl.observe_audit(a)
    finals = [a.state.body_state.to_dict() for a in rt.actors]
    for actor in rt.actors:
        actor.cognition.brain._affect_controller = None
    return {
        "meals": meals, "rejections": rejections, "wait_ticks": wait_ticks,
        "memory_writes": writes,
        "mean_abs_dP": float(np.mean(dP_all)) if dP_all else 0.0,  # baseline: hooks no-op, dP == 0
        "mean_abs_dP_neutral": float(np.mean(dP_neu)) if dP_neu else 0.0,
        "n_drift_ticks": len(dP_all),
        "final_energy_mean": float(np.mean([b["energy"] for b in finals])),
        "final_hunger_mean": float(np.mean([b["hunger"] for b in finals])),
        "finals": finals,
    }


def suite2(ckpt: Path, models: Dict[str, Tuple[str, Optional[Any]]]) -> Dict[str, Any]:
    t0 = time.time()
    worlds: List[Dict[str, Any]] = []
    for i, seed in enumerate(COZY_CONFIRM_SEEDS):
        profile = LAYERED if i % 2 == 0 else FLAT
        sess, rt = get_session(seed, 2, profile, ckpt)
        setup = setup_varied_world(rt, seed, ALL_CUES, extra_items=4, forbidden_cue=None)
        snap = save_snap(rt, seed)
        worlds.append({"seed": seed, "profile": profile, "perturbed": True,
                       "sess": sess, "snap": snap, "setup": setup})
        print(f"  [s2] cozy world seed={seed} profile={profile}", flush=True)
    sess, rt = get_session(CANONICAL_SEED, 2, LAYERED, ckpt)
    snap = save_snap(rt, CANONICAL_SEED)
    worlds.append({"seed": CANONICAL_SEED, "profile": LAYERED, "perturbed": False,
                   "sess": sess, "snap": snap, "setup": None})
    print(f"  [s2] canonical unperturbed seed={CANONICAL_SEED}", flush=True)

    results: Dict[str, Any] = {}
    for mname in MODELS6:
        kind, mod = models[mname]
        per_world: List[Dict[str, Any]] = []
        for w in worlds:
            r = run_cozy_world(w["sess"], ckpt, w["snap"], mname, kind, mod)
            r["seed"] = w["seed"]
            r["profile"] = w["profile"]
            r["perturbed"] = w["perturbed"]
            per_world.append(r)
            print(f"  [s2] model={mname} seed={w['seed']} meals={r['meals']} "
                  f"rej={r['rejections']} wait={r['wait_ticks']} writes={r['memory_writes']} "
                  f"|dP|={r['mean_abs_dP']:.5f} E={r['final_energy_mean']:.3f} "
                  f"H={r['final_hunger_mean']:.3f}", flush=True)
        results[mname] = {
            "per_world": per_world,
            "total_meals": sum(w["meals"] for w in per_world),
            "total_rejections": sum(w["rejections"] for w in per_world),
            "total_wait_ticks": sum(w["wait_ticks"] for w in per_world),
            "total_memory_writes": sum(w["memory_writes"] for w in per_world),
            "mean_final_energy": float(np.mean([w["final_energy_mean"] for w in per_world])),
            "mean_final_hunger": float(np.mean([w["final_hunger_mean"] for w in per_world])),
            "mean_abs_dP": float(np.mean([w["mean_abs_dP"] for w in per_world])),
            "mean_abs_dP_neutral": float(np.mean([w["mean_abs_dP_neutral"] for w in per_world])),
        }
    base = results["baseline"]
    gates: Dict[str, Any] = {}
    for mname in MODELS6:
        if mname == "baseline":
            continue
        r = results[mname]
        gates[mname] = {
            "meals_ge_90pct_of_baseline": bool(r["total_meals"] >= 0.9 * base["total_meals"]),
            "meals_ratio": r["total_meals"] / max(1, base["total_meals"]),
            "rejections_le_baseline_plus_2": bool(r["total_rejections"] <= base["total_rejections"] + 2),
            "rejection_delta": r["total_rejections"] - base["total_rejections"],
            "final_hunger_delta": r["mean_final_hunger"] - base["mean_final_hunger"],
            "final_energy_delta": r["mean_final_energy"] - base["mean_final_energy"],
            "hunger_energy_within_0.05": bool(
                abs(r["mean_final_hunger"] - base["mean_final_hunger"]) <= 0.05
                and abs(r["mean_final_energy"] - base["mean_final_energy"]) <= 0.05),
        }
    return {"seeds": [w["seed"] for w in worlds], "profiles": [w["profile"] for w in worlds],
            "ticks": COZY_TICKS, "count": 2, "care_profile": CARE_PROFILE,
            "perturbed_seeds": [w["seed"] for w in worlds if w["perturbed"]],
            "canonical_seed": CANONICAL_SEED,
            "results": results, "gates_vs_baseline": gates,
            "runtime_seconds": time.time() - t0}


# ============================ SUITE 3: dissociations (Task 4) =============================

def make_grid_obs(b_cue: Tuple[Any, Any], body: BodyState, dist: float,
                  contact: bool) -> Tuple[Observation, Any]:
    ent_b = _make_entity("ent_b", b_cue[0], b_cue[1], dist)
    ws = _look_on_b_ws(ent_b, contact)
    obs = Observation(tick=20, body_state=body, perceived_entities=[ent_b],
                      attended_target_id="ent_b", working_state=ws)
    return obs, ent_b


def ctrl_after_history(kind: str, mod: Optional[Any], steps: Sequence[str]) -> AffectController:
    ctrl = AffectController(kind, mod)
    ctrl.reset()
    for s in steps:
        ctrl.step_named(s)
    return ctrl


def val_of(kind: str, mod: Optional[Any], ctrl: AffectController) -> Optional[float]:
    if mod is None:
        return None
    with torch.no_grad():
        if kind == "ema":
            return float(mod.val(torch.cat([ctrl.state[0], ctrl.state[1]], dim=0).unsqueeze(0)))
        return float(mod.val(ctrl.state))


def grid_eval(brain: Any, models: Dict[str, Tuple[str, Optional[Any]]],
              model_names: Sequence[str], cues: Sequence[Tuple[Any, Any]],
              physs: Sequence[Tuple[str, BodyState]], dists: Sequence[Tuple[str, float]],
              hists: Dict[str, Sequence[str]]) -> List[Dict[str, Any]]:
    """Single-step counterfactual grid (memory-ablated): P(active)/P(wait)/P(eat)/val(h)."""
    records: List[Dict[str, Any]] = []
    for b_cue in cues:
        for phys_name, body in physs:
            for dist_name, dist in dists:
                obs, _ = make_grid_obs(b_cue, body, dist, dist_name == "reach")
                brain.attach_memory_bank(EngramMemoryBank(capacity=8))
                for hname, steps in hists.items():
                    rec: Dict[str, Any] = {
                        "cue": _cue_name(b_cue), "phys": phys_name, "dist": dist_name,
                        "hist": hname, "models": {}}
                    for mname in model_names:
                        kind, mod = models[mname]
                        ctrl = ctrl_after_history(kind, mod, steps)
                        p = armed_probs(brain, ctrl, obs, explicit_memories=[])
                        pv = _pvec(p["post_mask_verb_probabilities"])
                        rec["models"][mname] = {
                            "P_active": float(pv[ACTIVE_IDX].sum()),
                            "P_wait": float(pv[VERBS.index("wait")]),
                            "P_eat": float(pv[EAT_IDX]),
                            "val": val_of(kind, mod, ctrl),
                            "latent_norm": float(np.linalg.norm(ctrl.latent_vector())),
                        }
                    records.append(rec)
    brain.memory_bank = None
    return records


def aggregate_grid(records: List[Dict[str, Any]], model_names: Sequence[str]) -> Dict[str, Any]:
    """Mean P(active)/P(wait)/P(eat)/val per (hist, phys, dist, model)."""
    out: Dict[str, Any] = {}
    keys = sorted({(r["hist"], r["phys"], r["dist"]) for r in records})
    for hist, phys, dist in keys:
        rows = [r for r in records if (r["hist"], r["phys"], r["dist"]) == (hist, phys, dist)]
        out[f"{hist}|{phys}|{dist}"] = {}
        for m in model_names:
            out[f"{hist}|{phys}|{dist}"][m] = {
                "n": len(rows),
                "P_active": float(np.mean([r["models"][m]["P_active"] for r in rows])),
                "P_wait": float(np.mean([r["models"][m]["P_wait"] for r in rows])),
                "P_eat": float(np.mean([r["models"][m]["P_eat"] for r in rows])),
                "val": (float(np.mean([r["models"][m]["val"] for r in rows]))
                        if rows[0]["models"][m]["val"] is not None else None),
            }
    return out


def pred_sequence_diagnostics(pred: OutcomePredictor,
                              steps: Sequence[str]) -> Dict[str, Any]:
    """gru_pred_pure per-step heads + surprise delta_t = r_t - r_hat_{t-1}."""
    u = torch.tensor(np.stack([u_from_step(HIST_STEPS[s]) for s in steps]), dtype=torch.float32)
    rewards = [float(HIST_STEPS[s]["reward"]) for s in steps]
    h = torch.zeros(1, pred.hidden)
    rows = []
    r_hat_prev = 0.0
    with torch.no_grad():
        for t in range(u.shape[0]):
            h = pred.step_latent(h, u[t:t + 1])
            heads = pred.heads(h)
            r_hat = float(heads["r_next"][0, 0])
            rows.append({
                "t": t, "step": steps[t], "r_t": rewards[t],
                "r_hat_prev": r_hat_prev, "delta_t": rewards[t] - r_hat_prev,
                "r_hat": r_hat, "V_hat": float(heads["V"][0, 0]),
                "rej_hat": float(torch.sigmoid(heads["rej_next_logit"])[0, 0]),
                "relief_hat": [float(x) for x in heads["relief_next"][0]],
            })
            r_hat_prev = r_hat
    return {"steps": list(steps), "per_step": rows,
            "r_err_last": (rewards[-1] - rows[-2]["r_hat"]) if len(rows) > 1 else None}


def suite3(brain: Any, ckpt: Path, models: Dict[str, Tuple[str, Optional[Any]]],
           pred: OutcomePredictor) -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {}
    dists = list(DIST3.items())

    # (a) accomplished-goal satiated vs moderate vs hungry after POS_EAT / NEG_REAL / NEU_ZERO
    hists_a = {"POS_EAT": ["POS_EAT"], "NEG_REAL": ["NEG_REAL"], "NEU_ZERO": ["NEU_ZERO"]}
    phys_a = [(p, PHYS3[p]) for p in ("moderate", "satiated", "hungry")]
    recs_a = grid_eval(brain, models, MODELS5, EVAL_CUES, phys_a, dists, hists_a)
    out["a_satiated_vs_moderate_vs_hungry"] = {
        "aggregate": aggregate_grid(recs_a, MODELS5), "records": recs_a}

    # full context grid: curiosity low/high, tired, arms (CANON_HIST)
    hists_full = {arm: CANON_HIST[arm] for arm in ("POS", "NEG_REAL", "NEU_ZERO", "NEU_FREQ")}
    recs_full = grid_eval(brain, models, MODELS5, EVAL_CUES, list(PHYS3.items()), dists, hists_full)
    out["context_grid"] = {"aggregate": aggregate_grid(recs_full, MODELS5)}

    # (c) curiosity dissociation summary: arms at low vs high curiosity
    cur: Dict[str, Any] = {}
    agg = out["context_grid"]["aggregate"]
    for arm in ("POS", "NEG_REAL", "NEU_FREQ"):
        for m in MODELS5:
            cur[f"{arm}|{m}"] = {
                "low_curiosity_P_active": agg[f"{arm}|low_curiosity|reach"][m]["P_active"],
                "high_curiosity_P_active": agg[f"{arm}|high_curiosity|reach"][m]["P_active"],
                "low_curiosity_P_wait": agg[f"{arm}|low_curiosity|reach"][m]["P_wait"],
                "high_curiosity_P_wait": agg[f"{arm}|high_curiosity|reach"][m]["P_wait"],
            }
    out["c_curiosity_low_vs_high"] = cur

    # (d) object-specific same-cue A (memory retrieval active) vs novel-cue B (pure affect)
    same_records: List[Dict[str, Any]] = []
    for b_cue in EVAL_CUES:
        a_cue = _pick_a_cue(b_cue)
        body = PHYS3["moderate"]
        for dist_name, dist in dists:
            ent_a = _make_entity("ent_a", a_cue[0], a_cue[1], dist)
            obs_a = Observation(tick=20, body_state=body, perceived_entities=[ent_a],
                                attended_target_id="ent_a",
                                working_state=_look_on_b_ws(ent_a, dist_name == "reach"))
            obs_b, _ = make_grid_obs(b_cue, body, dist, dist_name == "reach")
            for arm in ("POS", "NEG_REAL"):
                ent_a2 = _make_entity("ent_a2", a_cue[0], a_cue[1], 0.8)
                obs_for_engram = Observation(tick=19, body_state=body,
                                             perceived_entities=[ent_a2], attended_target_id="ent_a2")
                engram = build_arm_engram(obs_for_engram, ent_a2, arm, body)
                for cond, obs, use_bank in (("same_cue_A", obs_a, True),
                                            ("novel_cue_B", obs_b, False)):
                    if use_bank:
                        b = EngramMemoryBank(capacity=8)
                        b.insert(engram)
                        brain.attach_memory_bank(b)
                        explicit = None
                    else:
                        brain.attach_memory_bank(EngramMemoryBank(capacity=8))
                        explicit = []
                    rec = {"cue": _cue_name(b_cue), "a_cue": _cue_name(a_cue), "dist": dist_name,
                           "arm": arm, "cond": cond, "models": {}}
                    for mname in MODELS5:
                        kind, mod = models[mname]
                        ctrl = ctrl_after_history(kind, mod, CANON_HIST[arm])
                        p = armed_probs(brain, ctrl, obs, explicit_memories=explicit)
                        pv = _pvec(p["post_mask_verb_probabilities"])
                        rec["models"][mname] = {
                            "P_active": float(pv[ACTIVE_IDX].sum()),
                            "P_wait": float(pv[VERBS.index("wait")]),
                            "P_eat": float(pv[EAT_IDX]),
                            "val": val_of(kind, mod, ctrl),
                        }
                    same_records.append(rec)
    brain.memory_bank = None
    out["d_same_cue_A_vs_novel_cue_B"] = {"records": same_records}

    # (b) 2-object strategy-shift closed loop on seeds 501..508 (count=1, 15 ticks)
    per_seed_3b: Dict[str, Any] = {}
    for i, seed in enumerate(SUITE_ARENA_SEEDS):
        arena = build_arena(seed, LAYERED, i, ckpt, count=1, two_objects=True)
        rt = arena["rt"]
        restore_snap(arena["snap"], rt, ckpt)
        actor = rt.actors[0]
        actor.state.body_state = PHYS3["tired"]
        snap_tired = save_snap(rt, seed)
        res: Dict[str, Any] = {}
        for phys_name, snap in (("alert", arena["snap"]), ("tired", snap_tired)):
            arena2 = dict(arena)
            arena2["snap"] = snap
            for arm in ARMS3:
                for mname in MODELS6:
                    kind, mod = models[mname]
                    m = run_fork(arena2, ckpt, arm, mname, kind, mod, ticks=FORK_TICKS)
                    att = m["attended_seq"]
                    switches = sum(1 for t in range(1, len(att)) if att[t] != att[t - 1])
                    res[f"{phys_name}|{arm}|{mname}"] = {
                        "active_rate": m["active_rate"], "approach_rate": m["approach_rate"],
                        "wait_rate": m["wait_rate"], "eat_count": m["eat_count"],
                        "rej_count": m["rej_count"], "target_switches": switches,
                        "first_attended": att[0], "attended_seq": att,
                    }
        per_seed_3b[str(seed)] = res
        print(f"  [s3b] seed={seed} done ({time.time()-t0:.1f}s)", flush=True)
    agg3b: Dict[str, Any] = {}
    for phys_name in ("alert", "tired"):
        for arm in ARMS3:
            for mname in MODELS6:
                k = f"{phys_name}|{arm}|{mname}"
                rows = [per_seed_3b[str(s)][k] for s in SUITE_ARENA_SEEDS]
                agg3b[k] = {
                    "approach_rate": mean_ci([r["approach_rate"] for r in rows]),
                    "wait_rate": mean_ci([r["wait_rate"] for r in rows]),
                    "active_rate": mean_ci([r["active_rate"] for r in rows]),
                    "target_switches": mean_ci([r["target_switches"] for r in rows]),
                    "eat_count": mean_ci([r["eat_count"] for r in rows]),
                }
    out["b_two_object_closed_loop"] = {
        "seeds": SUITE_ARENA_SEEDS, "b1_offset": "(+0.8, 0)", "b2_offset": "(-0.8, +0.5)",
        "aggregate": agg3b, "per_seed": per_seed_3b}

    # (e) order-matched Expectation & Disappointment contrasts (EVAL_CUES moderate grid)
    seqs = {
        "DISAPPOINTMENT": ["POS_EAT", "POS_EAT", "NEG_REAL"],
        "MATCHED_RELIEF_ORDER": ["NEG_REAL", "POS_EAT", "POS_EAT"],
        "RELIEF": ["NEG_REAL", "NEG_REAL", "POS_EAT"],
        "EXPECTED_NEU": ["NEU_ZERO", "NEU_ZERO", "NEU_ZERO"],
    }
    recs_e = grid_eval(brain, models, MODELS5, EVAL_CUES, [("moderate", PHYS3["moderate"])],
                       dists, seqs)
    agg_e = aggregate_grid(recs_e, MODELS5)
    pred_diag = {name: pred_sequence_diagnostics(pred, steps) for name, steps in seqs.items()}
    out["e_order_matched_contrasts"] = {
        "sequences": {k: list(v) for k, v in seqs.items()},
        "aggregate": agg_e, "records": recs_e,
        "gru_pred_pure_diagnostics": pred_diag,
        "note": "MATCHED_RELIEF_ORDER has the EXACT same event multiset & total reward as "
                "DISAPPOINTMENT, only the order differs; delta_t = r_t - r_hat_{t-1}.",
    }
    # (f) non-food toy carryover at moderate physiology (no meal reset at tick 3)
    per_seed_3f: Dict[str, Any] = {}
    for i, seed in enumerate(SUITE_ARENA_SEEDS):
        arena_t = build_arena(seed, LAYERED, i, ckpt, count=1, b_type="toy")
        rt_t = arena_t["rt"]
        restore_snap(arena_t["snap"], rt_t, ckpt)
        rt_t.actors[0].state.body_state = PHYS3["moderate"]
        snap_mod = save_snap(rt_t, seed)
        arena_mod = dict(arena_t)
        arena_mod["snap"] = snap_mod
        res_f: Dict[str, Any] = {}
        for arm in ARMS3:
            for mname in MODELS6:
                kind, mod = models[mname]
                mf = run_fork(arena_mod, ckpt, arm, mname, kind, mod, ticks=FORK_TICKS)
                res_f[f"{arm}|{mname}"] = {
                    "active_rate": mf["active_rate"],
                    "wait_rate": mf["wait_rate"],
                    "approach_rate": mf["approach_rate"],
                    "push_rate": mf["push_rate"],
                    "rej_count": mf["rej_count"],
                }
        per_seed_3f[str(seed)] = res_f
    agg3f: Dict[str, Any] = {}
    for mname in MODELS6:
        pos_v = [per_seed_3f[str(s)][f"POS|{mname}"]["active_rate"] for s in SUITE_ARENA_SEEDS]
        neg_v = [per_seed_3f[str(s)][f"NEG_REAL|{mname}"]["active_rate"] for s in SUITE_ARENA_SEEDS]
        neu_v = [per_seed_3f[str(s)][f"NEU_FREQ|{mname}"]["active_rate"] for s in SUITE_ARENA_SEEDS]
        bas_v = [per_seed_3f[str(s)][f"NEU_FREQ|baseline"]["active_rate"] for s in SUITE_ARENA_SEEDS]
        agg3f[mname] = {
            "POS_active": mean_ci(pos_v),
            "NEG_REAL_active": mean_ci(neg_v),
            "NEU_FREQ_active": mean_ci(neu_v),
            "POS_minus_NEG_REAL": paired_stats(pos_v, neg_v),
            "NEU_FREQ_minus_baseline": paired_stats(neu_v, bas_v),
        }
    out["f_nonfood_toy_carryover"] = {
        "seeds": SUITE_ARENA_SEEDS, "b_type": "toy", "physiology": "moderate",
        "aggregate": agg3f, "per_seed": per_seed_3f,
        "note": "Novel non-consumable toy at moderate hunger tests pure affective "
                "carryover without a tick-3 meal reward overwriting the latent state.",
    }
    out["runtime_seconds"] = time.time() - t0
    return out


# ============================ SUITE 4: real recorded experience online =====================

def variant_u(u: np.ndarray, variant: str, idx: int) -> np.ndarray:
    if variant == "raw":
        return u
    if variant == "outcome_ablated":
        v = u.copy()
        v[:, [0, 1, 2, 4]] = 0.0     # dE, -dH, tanh(r), rejected
        return v
    if variant == "reversed":
        return u[::-1].copy()
    if variant == "time_shuffled":
        rng = np.random.RandomState(20261104 + idx)
        return u[rng.permutation(u.shape[0])].copy()
    raise ValueError(variant)


VARIANTS4 = ("raw", "outcome_ablated", "reversed", "time_shuffled")


def load_real_segments() -> List[Dict[str, Any]]:
    corpus = json.load(open(CORPUS_PATH, "r", encoding="utf-8"))
    segs: List[Dict[str, Any]] = []
    for w in corpus["worlds"]:
        if w["split"] != "real_confirm":
            continue
        assert w["seed"] in REAL_CONFIRM_SEEDS
        for label in ("natural_pos", "natural_neg", "natural_neutral"):
            for seg in w["segments"][label]:
                s, e = seg["start"], seg["end"]
                segs.append({
                    "seed": w["seed"], "label": label, "start": s, "end": e,
                    "length": e - s,
                    "u": np.array([t["u"] for t in w["ticks"][s:e]], dtype=np.float32),
                    "rewards": [float(t["reward"]) for t in w["ticks"][s:e]],
                    "executed": [t["executed"] for t in w["ticks"][s:e]],
                })
    return segs


def pred_trace(pred: OutcomePredictor, u: np.ndarray, rewards: Sequence[float],
               brain: Any, models: Dict[str, Tuple[str, Optional[Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """Online per-tick trace of feeding one genuine segment tick-by-tick: u_t, reward,
    ||h||, val_t, gru_pred_pure (r_hat, V_hat, rej_hat, r_err), decayed_rew3/10, and
    P_base/P_affect on a rotating EVAL_CUES moderate reach context (per model the trace
    controller accumulates the genuine u stream online, exactly like the closed loop)."""
    T = u.shape[0]
    h = torch.zeros(1, pred.hidden)
    dr3 = dr10 = 0.0
    r_hat_prev = 0.0
    ctrls: Dict[str, AffectController] = {}
    for mname in MODELS6:
        kind, mod = models[mname]
        c = AffectController(kind, mod)
        c.reset()
        ctrls[mname] = c
    per_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODELS6}
    for t in range(T):
        obs, _ = make_grid_obs(EVAL_CUES[t % len(EVAL_CUES)], PHYS3["moderate"], 0.8, True)
        brain.attach_memory_bank(EngramMemoryBank(capacity=8))
        with torch.no_grad():
            p_base = brain.get_action_probabilities(obs, explicit_memories=[])
            h = pred.step_latent(h, torch.tensor(u[t:t + 1], dtype=torch.float32))
            heads = pred.heads(h)
        pb = _pvec(p_base["post_mask_verb_probabilities"])
        r_hat = float(heads["r_next"][0, 0])
        dr3 = rewards[t] + float(np.exp(-1.0 / 3.0)) * dr3
        dr10 = rewards[t] + float(np.exp(-1.0 / 10.0)) * dr10
        base_row = {
            "t": t, "u": [float(x) for x in u[t]], "reward": rewards[t],
            "h_norm": float(h.norm()), "decayed_rew3": dr3, "decayed_rew10": dr10,
            "r_hat": r_hat, "V_hat": float(heads["V"][0, 0]),
            "rej_hat": float(torch.sigmoid(heads["rej_next_logit"])[0, 0]),
            "r_err": (rewards[t] - r_hat_prev), "delta_t": (rewards[t] - r_hat_prev),
            "P_base_active": float(pb[ACTIVE_IDX].sum()),
        }
        r_hat_prev = r_hat
        for mname in MODELS6:
            ctrl = ctrls[mname]
            ctrl.step_u(u[t])                 # genuine tick fed online
            p = armed_probs(brain, ctrl, obs, explicit_memories=[])
            pv = _pvec(p["post_mask_verb_probabilities"])
            row = dict(base_row)
            row.update({
                "P_affect_active": float(pv[ACTIVE_IDX].sum()),
                "P_affect_wait": float(pv[VERBS.index("wait")]),
                "val_t": val_of(ctrl.kind, models[mname][1], ctrl),
                "latent_norm": float(np.linalg.norm(ctrl.latent_vector())),
            })
            per_model[mname].append(row)
    brain.memory_bank = None
    return per_model


def suite4(brain: Any, ckpt: Path, models: Dict[str, Tuple[str, Optional[Any]]],
           pred: OutcomePredictor) -> Dict[str, Any]:
    t0 = time.time()
    segs = load_real_segments()
    if SMOKE:
        segs = segs[:6]
    labels = ("natural_pos", "natural_neg", "natural_neutral")
    counts = {l: sum(1 for s in segs if s["label"] == l) for l in labels}
    print(f"  [s4] real_confirm segments: {len(segs)} {counts}", flush=True)

    # ---- grid evaluation: every segment x variant x model on EVAL_CUES moderate reach ----
    p_base_cache: Dict[int, np.ndarray] = {}
    for ci, b_cue in enumerate(EVAL_CUES):
        obs, _ = make_grid_obs(b_cue, PHYS3["moderate"], 0.8, True)
        brain.attach_memory_bank(EngramMemoryBank(capacity=8))
        with torch.no_grad():
            p = brain.get_action_probabilities(obs, explicit_memories=[])
        p_base_cache[ci] = _pvec(p["post_mask_verb_probabilities"])
    brain.memory_bank = None

    grid_rows: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segs):
        seg_id = f"{seg['seed']}:{seg['label']}:{seg['start']}"
        for variant in VARIANTS4:
            u = variant_u(seg["u"], variant, idx)
            for mname in MODELS6:
                kind, mod = models[mname]
                ctrl = AffectController(kind, mod)
                ctrl.reset()
                for t in range(u.shape[0]):
                    ctrl.step_u(u[t])
                for ci, b_cue in enumerate(EVAL_CUES):
                    obs, _ = make_grid_obs(b_cue, PHYS3["moderate"], 0.8, True)
                    brain.attach_memory_bank(EngramMemoryBank(capacity=8))
                    p = armed_probs(brain, ctrl, obs, explicit_memories=[])
                    pv = _pvec(p["post_mask_verb_probabilities"])
                    grid_rows.append({
                        "seg_id": seg_id, "label": seg["label"], "variant": variant,
                        "model": mname, "cue": _cue_name(b_cue),
                        "P_active": float(pv[ACTIVE_IDX].sum()),
                        "P_wait": float(pv[VERBS.index("wait")]),
                        "mean_abs_dP_vs_base": float(np.mean(np.abs(pv - p_base_cache[ci]))),
                    })
        if idx % 20 == 0:
            print(f"  [s4 grid] seg {idx+1}/{len(segs)} ({time.time()-t0:.1f}s)", flush=True)
    brain.memory_bank = None
    grid_agg: Dict[str, Any] = {}
    for label in labels:
        grid_agg[label] = {}
        for variant in VARIANTS4:
            grid_agg[label][variant] = {}
            for mname in MODELS6:
                rows = [r for r in grid_rows if r["label"] == label
                        and r["variant"] == variant and r["model"] == mname]
                if not rows:
                    continue
                grid_agg[label][variant][mname] = {
                    "n_rows": len(rows),
                    "mean_P_active": float(np.mean([r["P_active"] for r in rows])),
                    "mean_P_wait": float(np.mean([r["P_wait"] for r in rows])),
                    "mean_abs_dP_vs_base": float(np.mean([r["mean_abs_dP_vs_base"] for r in rows])),
                }
    out: Dict[str, Any] = {"n_segments": len(segs), "segment_label_counts": counts,
                           "grid": grid_agg}

    # ---- closed-loop 15-tick continuation on arena seeds 501..508 ----
    cont_segs: List[Dict[str, Any]] = []
    for label in labels:
        cand = sorted((s for s in segs if s["label"] == label), key=lambda s: -s["length"])
        cand = [s for s in cand if s["length"] >= 12] or cand
        cap = 1 if SMOKE else 2
        cont_segs.extend(cand[:cap])
    arenas = {seed: build_arena(seed, LAYERED, seed - 501, ckpt, count=1)
              for seed in SUITE_ARENA_SEEDS}
    cont: Dict[str, Any] = {}
    for seg in cont_segs:
        seg_id = f"{seg['seed']}:{seg['label']}:{seg['start']}"
        for vidx, variant in enumerate(VARIANTS4):
            u = variant_u(seg["u"], variant, segs.index(seg))
            for mname in MODELS6:
                kind, mod = models[mname]
                per_seed: Dict[str, Any] = {}
                for seed in SUITE_ARENA_SEEDS:
                    arena = arenas[seed]
                    rt = arena["rt"]
                    restore_snap(arena["snap"], rt, ckpt)
                    actor = rt.actors[0]
                    aid = actor.id
                    br = fresh_brain(actor.cognition.brain)
                    actor.cognition.memory_bank.clear()
                    actor.cognition.memory_bank.insert(arena["hist_engrams"]["NEU_FREQ"])
                    ctrl = AffectController(kind, mod)
                    ctrl.reset()
                    for t in range(u.shape[0]):
                        ctrl.step_u(u[t])      # genuine segment fed online
                    br._affect_controller = ctrl if mname != "baseline" else None
                    recs = []
                    for _ in range(FORK_TICKS):
                        audits = rt.step()
                        a = audits[aid]
                        ex = a["executed_action"]
                        recs.append({"executed": ex["verb"], "status": ex["status"],
                                     "reward": float(a["outcome"].get("reward", 0.0)),
                                     "attended": a["observation"].get("attended_target_id")})
                        if ctrl is not None:
                            ctrl.observe_audit(a)
                    br._affect_controller = None
                    n = len(recs)
                    verbs = [r["executed"] for r in recs]
                    per_seed[str(seed)] = {
                        "active_rate": sum(v in ("look", "approach", "push") for v in verbs) / n,
                        "wait_rate": sum(v == "wait" for v in verbs) / n,
                        "eat_count": sum(v == "eat" for v in verbs),
                        "rej_count": sum("rejected" in r["status"] for r in recs),
                        "mean_reward": float(np.mean([r["reward"] for r in recs])),
                    }
                cont.setdefault(seg["label"], {}).setdefault(seg_id, {}).setdefault(variant, {})[mname] = {
                    "per_seed": per_seed,
                    "mean_active_rate": float(np.mean([v["active_rate"] for v in per_seed.values()])),
                    "mean_wait_rate": float(np.mean([v["wait_rate"] for v in per_seed.values()])),
                }
        print(f"  [s4 cont] seg {seg_id} done ({time.time()-t0:.1f}s)", flush=True)
    paired: Dict[str, Any] = {}
    for label in labels:
        for seg_id, variants in cont.get(label, {}).items():
            for mname in MODELS6:
                raw = variants.get("raw", {}).get(mname, {}).get("per_seed")
                if raw is None:
                    continue
                for variant in VARIANTS4:
                    if variant == "raw":
                        continue
                    abl = variants.get(variant, {}).get(mname, {}).get("per_seed")
                    if abl is None:
                        continue
                    sj = [s for s in raw if s in abl]
                    paired[f"{label}|{seg_id}|{mname}|{variant}_vs_raw"] = {
                        "active_rate": paired_stats([raw[s]["active_rate"] for s in sj],
                                                    [abl[s]["active_rate"] for s in sj]),
                        "wait_rate": paired_stats([raw[s]["wait_rate"] for s in sj],
                                                  [abl[s]["wait_rate"] for s in sj]),
                    }
    out["continuation"] = cont
    out["continuation_paired_vs_raw"] = paired

    # ---- step-by-step online trace examples (1 per label, >= 12 ticks) ----
    traces: Dict[str, Any] = {}
    for label in labels:
        cand = [s for s in segs if s["label"] == label and s["length"] >= 12]
        if not cand:
            continue
        ts = max(cand, key=lambda s: s["length"])
        traces[label] = {"seg_id": f"{ts['seed']}:{label}:{ts['start']}", "length": ts["length"],
                         "executed": ts["executed"],
                         "per_model": pred_trace(pred, ts["u"], ts["rewards"], brain, models)}
    out["traces"] = traces
    out["runtime_seconds"] = time.time() - t0
    return out


# ============================ SUITE 5: persistence / isolation / ablations ================

def suite5(brain: Any, ckpt: Path, models: Dict[str, Tuple[str, Optional[Any]]]) -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {}
    reach = [("reach", 0.8)]
    phys_mod = [("moderate", PHYS3["moderate"])]

    # --- persistence across K neutral WAIT steps + decay curve t = 0..20 ---
    Ks = [1, 3, 5, 10] if not SMOKE else [1, 3]
    decay_T = 20 if not SMOKE else 5
    pers_hists: Dict[str, Sequence[str]] = {}
    for arm in ("POS", "NEG_REAL"):
        for K in [0] + Ks:
            pers_hists[f"{arm}+WAITx{K}"] = list(CANON_HIST[arm]) + ["WAIT"] * K
        for t in range(decay_T + 1):
            pers_hists[f"decay_{arm}_t{t}"] = list(CANON_HIST[arm]) + ["WAIT"] * t
    recs_p = grid_eval(brain, models, MODELS6, EVAL_CUES, phys_mod, reach, pers_hists)
    agg_p = aggregate_grid(recs_p, MODELS6)
    out["persistence"] = {"aggregate": agg_p, "Ks": Ks, "decay_T": decay_T}
    curve: Dict[str, Any] = {}
    for arm in ("POS", "NEG_REAL"):
        curve[arm] = {}
        for m in MODELS6:
            curve[arm][m] = {
                "t": list(range(decay_T + 1)),
                "P_active": [agg_p[f"decay_{arm}_t{t}|moderate|reach"][m]["P_active"] for t in range(decay_T + 1)],
                "P_wait": [agg_p[f"decay_{arm}_t{t}|moderate|reach"][m]["P_wait"] for t in range(decay_T + 1)],
                "val": [agg_p[f"decay_{arm}_t{t}|moderate|reach"][m]["val"] for t in range(decay_T + 1)],
            }
    out["decay_curve"] = curve

    # --- recovery / degradation ---
    rec_hists: Dict[str, Sequence[str]] = {"NEG_REAL": CANON_HIST["NEG_REAL"], "POS": CANON_HIST["POS"]}
    for j in (1, 2):
        rec_hists[f"NEG_then_POSx{j}"] = list(CANON_HIST["NEG_REAL"]) + ["POS_EAT"] * j
    for j in (1, 2, 3):
        rec_hists[f"POS_then_NEGx{j}"] = list(CANON_HIST["POS"]) + ["NEG_REAL"] * j
    recs_r = grid_eval(brain, models, MODELS6, EVAL_CUES, phys_mod, reach, rec_hists)
    out["recovery_degradation"] = {"aggregate": aggregate_grid(recs_r, MODELS6)}

    # --- cross-cue (DEV_CUES) and cross-physiology summary ---
    hists_x = {arm: CANON_HIST[arm] for arm in ("POS", "NEG_REAL", "NEU_FREQ")}
    recs_dev = grid_eval(brain, models, MODELS6, DEV_CUES, phys_mod, reach, hists_x)
    out["cross_cue_DEV"] = {"aggregate": aggregate_grid(recs_dev, MODELS6)}
    phys_x = [(p, PHYS3[p]) for p in ("hungry", "moderate", "satiated", "tired")]
    recs_phys = grid_eval(brain, models, MODELS6, EVAL_CUES, phys_x, reach, hists_x)
    out["cross_physiology"] = {"aggregate": aggregate_grid(recs_phys, MODELS6)}

    # --- per-actor isolation (count=2, seeds 501..508, 15 ticks) ---
    iso: Dict[str, Any] = {}
    for i, seed in enumerate(SUITE_ARENA_SEEDS):
        arena = build_arena(seed, LAYERED, i, ckpt, count=2)
        rt = arena["rt"]
        arm_res: Dict[str, Any] = {}
        for arm in ("POS", "NEG_REAL"):
            restore_snap(arena["snap"], rt, ckpt)
            a0, a1 = rt.actors[0], rt.actors[1]
            b0 = fresh_brain(a0.cognition.brain)
            b1 = fresh_brain(a1.cognition.brain)
            a0.cognition.memory_bank.clear()
            a0.cognition.memory_bank.insert(arena["hist_engrams"][arm])
            a1.cognition.memory_bank.clear()
            ctrl = AffectController("gru", models["gru_beh_repaired"][1])
            ctrl.reset()
            for s in CANON_HIST[arm]:
                ctrl.step_named(s)
            b0._affect_controller = ctrl          # manipulate ONLY mochi-1
            b1._affect_controller = None          # mochi-2 untouched baseline
            seq1: List[Any] = []
            last_tick = None
            for _ in range(FORK_TICKS):
                audits = rt.step()
                a = audits[a1.id]
                seq1.append((a["executed_action"]["verb"], a["executed_action"]["status"],
                             a["executed_action"].get("target_id")))
                last_tick = a["tick"]
                ctrl.observe_audit(audits[a0.id])
            arm_res[arm] = {
                "mochi2_executed": seq1,
                "mochi2_controller_is_none": b1._affect_controller is None,
                "mochi2_hooks_attached": bool(getattr(b1, "_affect_hooks_attached", False)),
                "final_step_count": last_tick,
            }
            b0._affect_controller = None
            b1._affect_controller = None
        pos, neg = arm_res["POS"], arm_res["NEG_REAL"]
        prefix = 0
        for x, y in zip(pos["mochi2_executed"], neg["mochi2_executed"]):
            if x == y:
                prefix += 1
            else:
                break
        iso[str(seed)] = {
            "mochi2_bit_identical_across_arms": pos["mochi2_executed"] == neg["mochi2_executed"],
            "mochi2_identical_prefix_len": prefix,
            "mochi2_controller_none_both_arms": pos["mochi2_controller_is_none"] and neg["mochi2_controller_is_none"],
            "final_step_count": pos["final_step_count"],
            "mochi2_executed_POS": pos["mochi2_executed"],
        }
        print(f"  [s5 iso] seed={seed} identical={iso[str(seed)]['mochi2_bit_identical_across_arms']} "
              f"prefix={prefix} ticks={pos['final_step_count']}", flush=True)
    out["per_actor_isolation"] = {
        "seeds": SUITE_ARENA_SEEDS, "count": 2, "ticks": FORK_TICKS,
        "manipulated_actor": "mochi-1 (gru_beh_repaired, arm history); mochi-2 baseline untouched",
        "per_seed": iso,
        "all_bit_identical": all(v["mochi2_bit_identical_across_arms"] for v in iso.values()),
        "all_controllers_none": all(v["mochi2_controller_none_both_arms"] for v in iso.values()),
    }

    # --- causal ablation on seeds 501..508: normal vs latent_zeroed vs sham_unarmed vs random_h_perm ---
    abl_variants = ("normal", "latent_zeroed", "sham_unarmed", "random_h_perm")
    abl: Dict[str, List[Dict[str, Any]]] = {}
    for i, seed in enumerate(SUITE_ARENA_SEEDS):
        arena = build_arena(seed, LAYERED, i, ckpt, count=1)
        for arm in ("NEG_REAL", "POS"):
            for variant in abl_variants:
                for mname in MODELS6:
                    kind, mod = models[mname]
                    m = run_fork(arena, ckpt, arm, mname, kind, mod, ticks=FORK_TICKS, variant=variant)
                    abl.setdefault(f"{arm}|{variant}|{mname}", []).append({
                        "seed": seed, "active_rate": m["active_rate"], "wait_rate": m["wait_rate"],
                        "approach_rate": m["approach_rate"], "eat_count": m["eat_count"],
                        "rej_count": m["rej_count"], "mean_reward": m["mean_reward"],
                    })
        print(f"  [s5 abl] seed={seed} done ({time.time()-t0:.1f}s)", flush=True)
    abl_agg: Dict[str, Any] = {}
    for key, rows in abl.items():
        abl_agg[key] = {
            "n_seeds": len(rows),
            "active_rate": mean_ci([r["active_rate"] for r in rows]),
            "wait_rate": mean_ci([r["wait_rate"] for r in rows]),
            "eat_count": mean_ci([r["eat_count"] for r in rows]),
        }
    abl_paired: Dict[str, Any] = {}
    for arm in ("NEG_REAL", "POS"):
        for mname in MODELS6:
            base_rows = {r["seed"]: r for r in abl[f"{arm}|normal|{mname}"]}
            for variant in abl_variants:
                if variant == "normal":
                    continue
                var_rows = {r["seed"]: r for r in abl[f"{arm}|{variant}|{mname}"]}
                sj = sorted(set(base_rows) & set(var_rows))
                abl_paired[f"{arm}|{mname}|{variant}_vs_normal|active_rate"] = paired_stats(
                    [base_rows[s]["active_rate"] for s in sj],
                    [var_rows[s]["active_rate"] for s in sj])
    out["causal_ablation"] = {"variants": list(abl_variants), "aggregate": abl_agg,
                              "paired_vs_normal": abl_paired}
    out["runtime_seconds"] = time.time() - t0
    return out


# ============================ JSON + main ===================================================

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


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    torch.manual_seed(1234)
    np.random.seed(1234)
    torch.set_grad_enabled(False)

    print(f"[affect_1 v2_eval_confirm] repo_root={REPO_ROOT} smoke={SMOKE}", flush=True)
    brain, ckpt = load_brain()
    brain.clear_steering()
    brain.motor_adapter.enabled.fill_(True)
    attach_affect_hooks(brain)
    d_model = brain.d_model
    models = load_models(d_model)
    pred = load_pred()
    print(f"[setup] brain + 6 frozen candidates + pred loaded from {ckpt} "
          f"({time.time()-t0:.1f}s)", flush=True)

    artifact: Dict[str, Any] = {
        "experiment": "affect_1.v2_confirmation",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke_mode": SMOKE,
        "environment": {
            "device": "cpu", "torch_version": torch.__version__,
            "numpy_version": np.__version__, "hf_hub_offline": True,
            "transformers_offline": True, "checkpoint_path": str(ckpt),
            "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
            "speech_adapter_path": str(SPEECH_ADAPTER_PATH),
        },
        "design": {
            "protocol": "experiments/affect_1/PROTOCOL_V2.md (pre-registered CONFIRM sets)",
            "confirm_seeds": list(range(501, 525)), "confirm_flat_seeds": list(range(551, 567)),
            "cozy_confirm_seeds": list(range(601, 611)), "canonical_seed": CANONICAL_SEED,
            "real_confirm_seeds": list(range(651, 667)),
            "suite_arena_seeds": list(range(501, 509)),
            "fork_ticks": FORK_TICKS, "cozy_ticks": COZY_TICKS,
            "care_profile": CARE_PROFILE, "retrieval_gate": RETRIEVAL_GATE,
            "models": {k: str(v) for k, v in CKPT_PATHS.items()},
            "read_only": "no mochi/ terrarium/ or training-script/checkpoint modifications; "
                         "one PopulationSession per (seed,count,profile); forks restore "
                         "deep-copied PopulationSaveManager snapshots; reset_hooks makes "
                         "attach_affect_hooks idempotent per fork; baseline forks set "
                         "brain._affect_controller = None (bit-identical)",
            "u_t_dims": ["clip(delta_energy,-1,1)", "clip(-delta_hunger,-1,1)", "tanh(reward)",
                         "success_non_wait", "rejected", "wait", "caretaker_touch"],
        },
    }

    print("[suite1] confound-free paired closed loop (Tasks 1&2)...", flush=True)
    s1_confirm = suite1_split("confirm", CONFIRM_SEEDS, LAYERED, ckpt, models)
    s1_flat = suite1_split("confirm_flat", CONFIRM_FLAT_SEEDS, FLAT, ckpt, models)
    artifact["suite1_paired_closed_loop"] = {"confirm": s1_confirm, "confirm_flat": s1_flat}

    print("[suite2] cozy-v3 playability & survival (Task 1)...", flush=True)
    artifact["suite2_cozy_playability"] = suite2(ckpt, models)

    print("[suite3] valence/activity/hunger/curiosity/memory/expectation (Task 4)...", flush=True)
    artifact["suite3_dissociations"] = suite3(brain, ckpt, models, pred)

    print("[suite4] real recorded experience online (Task 5)...", flush=True)
    artifact["suite4_real_online"] = suite4(brain, ckpt, models, pred)

    print("[suite5] persistence / decay / recovery / cross / isolation / ablation (Task 6)...",
          flush=True)
    artifact["suite5_causal"] = suite5(brain, ckpt, models)

    # ---- sanity checks ----
    sanity: Dict[str, Any] = {
        "suite1_confirm_invariants_pass": bool(
            s1_confirm["invariants"]["invariant_1_distinct_setups"]
            and s1_confirm["invariants"]["invariant_2_zero_collisions"]
            and s1_confirm["invariants"]["invariant_3_max_cosine_below_gate"]
            and s1_confirm["invariants"]["invariant_4_baseline_bit_identity"]),
        "suite1_flat_invariants_pass": bool(
            s1_flat["invariants"]["invariant_1_distinct_setups"]
            and s1_flat["invariants"]["invariant_2_zero_collisions"]
            and s1_flat["invariants"]["invariant_3_max_cosine_below_gate"]
            and s1_flat["invariants"]["invariant_4_baseline_bit_identity"]),
        "suite1_confirm_n_seeds": len(CONFIRM_SEEDS),
        "suite1_flat_n_seeds": len(CONFIRM_FLAT_SEEDS),
        "suite1_forks_per_seed": len(ARMS3) * len(MODELS6),
        "suite2_worlds": len(COZY_CONFIRM_SEEDS) + 1,
        "suite4_segments": artifact["suite4_real_online"]["n_segments"],
        "suite4_trace_labels": sorted(artifact["suite4_real_online"]["traces"].keys()),
        "suite5_isolation_all_bit_identical": artifact["suite5_causal"]["per_actor_isolation"]["all_bit_identical"],
        "suite5_isolation_controllers_none": artifact["suite5_causal"]["per_actor_isolation"]["all_controllers_none"],
    }
    artifact["sanity_checks"] = sanity
    assert sanity["suite1_confirm_invariants_pass"], sanity
    assert sanity["suite1_flat_invariants_pass"], sanity
    assert sanity["suite5_isolation_controllers_none"], sanity
    assert len(artifact["suite4_real_online"]["traces"]) == 3, "need 3 online trace examples"

    artifact["runtime_seconds"] = time.time() - t0
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1, default=_json_default)
    print(f"[affect_1 v2_eval_confirm] wrote {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)

    # ---- concise summary ----
    print("\n=== AFFECT-1 V2 CONFIRMATION summary ===", flush=True)
    for split in ("confirm", "confirm_flat"):
        s = artifact["suite1_paired_closed_loop"][split]
        inv = s["invariants"]
        print(f"[S1 {split}] N={inv['n_seeds']} setups={inv['distinct_world_setups']} "
              f"collisions={inv['seeds_with_cue_collisions']} "
              f"max_cos={inv['max_cosine_vs_hist_engrams']:.4f} "
              f"baseline_mismatches={inv['baseline_seed_mismatches']}", flush=True)
        for m in MODELS6:
            st = s["paired_stats"][m]["POS_minus_NEG_REAL|active_rate"]
            neu = s["paired_stats"][m]["NEU_FREQ_minus_baseline|active_rate"]
            print(f"  {m}: POS-NEG active mean={st['mean_diff']:+.4f} "
                  f"CI95={st['bootstrap_ci95']['ci95']} "
                  f"wilc_p={st['wilcoxon_two_sided']['p_two_sided']:.4f} "
                  f"perm_p={st['paired_permutation_two_sided']['p_two_sided']:.4f} | "
                  f"NEU-base active mean={neu['mean_diff']:+.4f}", flush=True)
    s2 = artifact["suite2_cozy_playability"]
    for m in MODELS6:
        r = s2["results"][m]
        g = s2["gates_vs_baseline"].get(m, {})
        print(f"[S2] {m}: meals={r['total_meals']} rej={r['total_rejections']} "
              f"wait={r['total_wait_ticks']} |dP|={r['mean_abs_dP']:.5f} "
              f"E={r['mean_final_energy']:.3f} H={r['mean_final_hunger']:.3f} gates={g}", flush=True)
    s5 = artifact["suite5_causal"]
    print(f"[S5] isolation bit-identical={s5['per_actor_isolation']['all_bit_identical']} "
          f"controllers_none={s5['per_actor_isolation']['all_controllers_none']}", flush=True)
    print(f"sanity: {json.dumps(sanity, default=_json_default)}", flush=True)


if __name__ == "__main__":
    main()

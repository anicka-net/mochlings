"""AFFECT-1 V2 collection: real baseline corpus + confound-free paired-arena check.

CPU-only, offline, deterministic. Runs against the UNMODIFIED baseline
(``mvp-0.11`` + ``motor_foraging_v1.pt`` + ``speech_grounded_v2.pt``); nothing
under ``mochi/`` or ``terrarium/`` is modified.

Mathematical fact used for the confound-free paired arena (verified against
``EngramMemoryBank.retrieve(min_similarity=0.60)``): the 15-dim normalized
retrieval key (11 perceptual dims + 4 body dims) gives cosine similarity
0.648 >= 0.60 for two entities sharing EITHER shape OR color at matching
BodyState, but 0.296 < 0.60 when they differ in BOTH shape AND color. The
default layered_habitat/flat_debug entities cover all 4 shapes and 4 colors
at fixed coordinates, so a forbidden cue A must be scrubbed from the arena in
BOTH shape and color to keep its history engrams below the retrieval gate.

Two artifacts are produced:

- ``collect_real_corpus(ckpt)`` -> ``artifacts/affect_1/v2_real_trajectories.json``:
  unmodified baseline ``PopulationSession`` runs (``cozy-v3``, ``count=1``,
  ``ticks=60``, ``family_demo=False``) over procedurally varied worlds
  (``setup_varied_world``) on ``DEV_SEEDS = 301..332`` (32 worlds, alternating
  ``layered_habitat``/``flat_debug``, ``cue_pool=DEV_CUES``, ``extra_items=5``)
  and ``REAL_CONFIRM_SEEDS = 651..666`` (16 unexposed worlds, alternating
  profiles, ``cue_pool=EVAL_CUES``, ``extra_items=5``). Per world it stores the
  full per-tick trajectory (proposed/executed/status/reward/body/u/memory/
  attended target) plus extracted labeled natural segments, and verifies DEV
  diversity (unique executed action sequences > 1) and substantial neutral /
  positive / rejection segment counts.

- ``verify_clean_paired_arena(ckpt)`` -> ``artifacts/affect_1/v2_clean_paired_arena.json``:
  for ``CONFIRM_SEEDS = 501..508`` with ``b_cue = EVAL_CUES[i % 8]`` and an
  ``a_cue`` from ``DEV_CUES`` differing from ``b_cue`` in BOTH shape and color,
  builds a forbidden-cue-scrubbed arena (NO entity in ``rt.habitat.entities``
  shares shape OR color with ``a_cue``), spawns ``evalB_{seed}`` with ``b_cue``
  at ``(pos.x + 0.8, pos.y)``, clears working_state + memory_bank, snapshots,
  and forks the unmodified baseline across ``(POS, NEG_REAL, NEU_FREQ)``
  history engrams on ``a_cue``. Verifies: (a) distinct world setups across
  seeds, (b) zero cue-A collisions, (c) cosine(build_retrieval_key(obs_b),
  hist_engrams[arm].key) < 0.60 for every arm, (d) 0/8 seed mismatches --
  bit-identical executed actions across all 15 ticks and all three arms.

Run from the repo root:
    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
    .venv/bin/python -m experiments.affect_1.v2_collect
"""

from __future__ import annotations

import copy
import json
import os
import random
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
CORPUS_PATH = ARTIFACT_DIR / "v2_real_trajectories.json"
PAIRED_ARENA_PATH = ARTIFACT_DIR / "v2_clean_paired_arena.json"

# Reused helpers/constants from the Phase B/C and Phase D modules (exact names).
from experiments.affect_1.probe_and_steer import (
    DEV_CUES,
    EVAL_CUES,
    VERBS,
    SPEECH_ADAPTER_PATH,
    MOTOR_ADAPTER_PATH,
    _cue_name,
    _make_entity,
    load_brain,
    build_arm_engram,
)
from experiments.affect_1.phase_d_experiment import (
    u_from_audit,
    build_step_u,
    _wait_arm_engram,
)
from mochi.core.geometry import Vec2D
from mochi.core.physiology import BodyState
from mochi.memory.engram import build_retrieval_key
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState

# --- Pre-registered seed/cue blocks (experiments/affect_1/PROTOCOL_V2.md) ----

DEV_SEEDS: List[int] = list(range(301, 333))        # 32 varied DEV worlds
REAL_CONFIRM_SEEDS: List[int] = list(range(651, 667))  # 16 unexposed real worlds
CONFIRM_SEEDS: List[int] = list(range(501, 509))     # 8 paired-arena worlds

CORPUS_TICKS = 60
PAIRED_TICKS = 15
EXTRA_ITEMS = 5
CARE_PROFILE = "cozy-v3"
COUNT = 1

LAYERED = "layered_habitat"
FLAT = "flat_debug"
LAYERED_X: Tuple[float, float] = (4.0, 30.0)
LAYERED_YS: Tuple[float, ...] = (3.5, 8.0, 12.2)
FLAT_X: Tuple[float, float] = (2.5, 13.0)
FLAT_Y: Tuple[float, float] = (2.5, 9.0)

RETRIEVAL_GATE = 0.60  # brain.memory_min_similarity

SEGMENT_SPECS: Dict[str, Tuple[int, int]] = {
    "natural_neutral": (5, 20),  # 0 rejections & reward <= 0.05 & |d_hunger| < 0.05
    "natural_pos": (3, 12),      # contains real reward >= 0.15 or d_hunger <= -0.15
    "natural_neg": (3, 12),      # contains >= 1 real rejection & 0 meals
}
MIN_SEGMENTS_DEV: Dict[str, int] = {"natural_neutral": 10, "natural_pos": 3, "natural_neg": 3}


# --- Varied world construction --------------------------------------------------

def _cue_sort_key(cue: Tuple[Any, Any]) -> Tuple[str, str]:
    return (cue[0].value, cue[1].value)


def _disjoint_cues(cue_pool: Sequence[Tuple[Any, Any]],
                   forbidden: Tuple[Any, Any]) -> List[Tuple[Any, Any]]:
    """Cues differing from ``forbidden`` in BOTH shape and color (retrieval-safe)."""
    return sorted({c for c in cue_pool if c[0] != forbidden[0] and c[1] != forbidden[1]},
                  key=_cue_sort_key)


def _sample_walkable(rng: random.Random, rt: Any,
                     avoid: Sequence[Vec2D] = ()) -> Vec2D:
    """Sample a valid varied walkable position for the current habitat profile."""
    habitat = rt.habitat
    pos = None
    for _ in range(16):
        if habitat.profile == LAYERED:
            x = rng.uniform(*LAYERED_X)
            y = rng.choice(LAYERED_YS)
            pos = habitat.topology.settle_position(Vec2D(x, y))
        else:
            x = rng.uniform(*FLAT_X)
            y = rng.uniform(*FLAT_Y)
            pos = Vec2D(max(0.5, min(habitat.width - 0.5, x)),
                        max(0.5, min(habitat.height - 0.5, y)))
        if all(pos.distance_to(p) > 1.0 for p in avoid):
            break
    return pos


def setup_varied_world(rt: Any, seed: int,
                       cue_pool: Sequence[Tuple[Any, Any]],
                       extra_items: int = 4,
                       forbidden_cue: Optional[Tuple[Any, Any]] = None) -> Dict[str, Any]:
    """Procedurally vary one runtime's world using a LOCAL ``random.Random(seed)``.

    - Moves each actor to a valid varied walkable position (layered_habitat:
      x in [4.0, 30.0], y in {3.5, 8.0, 12.2}, settled onto a surface;
      flat_debug: x in [2.5, 13.0], y in [2.5, 9.0], clamped in-bounds).
    - Varies initial BodyState gently per actor (energy [0.45..0.85],
      hunger [0.25..0.70], fatigue [0.10..0.35], curiosity [0.35..0.75]).
    - If ``forbidden_cue`` is set, remaps any habitat entity sharing
      ``shape == forbidden_cue[0]`` OR ``color == forbidden_cue[1]`` into a
      valid disjoint cue (both shape AND color differ), keeping entity
      types/positions intact.
    - Spawns ``extra_items`` extra food/toy/obstacle items from ``cue_pool``
      (disjoint from ``forbidden_cue`` in both shape and color when set).
    """
    rng = random.Random(seed)  # local stream; global RNG is never touched
    habitat = rt.habitat

    placed: List[Vec2D] = []
    actors_info: List[Dict[str, Any]] = []
    for actor in rt.actors:
        pos = _sample_walkable(rng, rt, avoid=placed)
        placed.append(pos)
        actor.state.position = pos
        actor.state.heading = 0.0
        actor.state.motor_mode = "stopped"
        actor.state.motor_target_id = None
        actor.state.motor_velocity = Vec2D(0.0, 0.0)
        actor.state.current_waypoints = []
        actor.state.current_waypoint_idx = 0
        body = BodyState(
            energy=rng.uniform(0.45, 0.85),
            hunger=rng.uniform(0.25, 0.70),
            fatigue=rng.uniform(0.10, 0.35),
            curiosity=rng.uniform(0.35, 0.75),
        )
        actor.state.body_state = body
        actors_info.append({"id": actor.id, "x": pos.x, "y": pos.y,
                            "body": body.to_dict()})

    remapped: List[Dict[str, Any]] = []
    if forbidden_cue is not None:
        disjoint = _disjoint_cues(cue_pool, forbidden_cue)
        if not disjoint:
            raise ValueError("cue_pool has no cue disjoint from forbidden_cue")
        for eid, ent in list(habitat.entities.items()):
            if ent.shape == forbidden_cue[0] or ent.color == forbidden_cue[1]:
                new_cue = rng.choice(disjoint)
                remapped.append({
                    "entity_id": eid,
                    "entity_type": ent.entity_type.value,
                    "from": _cue_name((ent.shape, ent.color)),
                    "to": _cue_name(new_cue),
                })
                ent.shape, ent.color = new_cue[0], new_cue[1]

    pool = (_disjoint_cues(cue_pool, forbidden_cue) if forbidden_cue is not None
            else sorted(set(cue_pool), key=_cue_sort_key))
    kinds = ("food", "toy", "obstacle")
    spawned: List[Dict[str, Any]] = []
    existing = list(habitat.entities.values())
    for k in range(extra_items):
        cue = rng.choice(pool)
        kind = kinds[k % len(kinds)]
        pos = _sample_walkable(rng, rt, avoid=placed + [e.position for e in existing])
        eid = habitat.spawn_entity(kind, cue[0], cue[1], pos.x, pos.y,
                                   entity_id=f"v2x_{seed}_{k}", regrows=False, authored=True)
        ent = habitat.entities[eid]
        spawned.append({"entity_id": eid, "kind": kind, "cue": _cue_name(cue),
                        "x": ent.position.x, "y": ent.position.y})
        existing.append(ent)

    return {
        "seed": seed,
        "profile": habitat.profile,
        "forbidden_cue": _cue_name(forbidden_cue) if forbidden_cue is not None else None,
        "actors": actors_info,
        "remapped": remapped,
        "spawned": spawned,
    }


# --- Labeled natural segment extraction ------------------------------------------

def _tick_flags(t: Dict[str, Any]) -> Tuple[float, bool, bool]:
    d_hunger = float(t["body_after"]["hunger"]) - float(t["body_before"]["hunger"])
    rejected = "rejected" in str(t["status"]).lower()
    meal = (t["executed"] == "eat" and t["status"] == "success")
    return d_hunger, rejected, meal


def extract_segments(ticks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Greedy non-overlapping maximal windows per label, within each length cap."""
    n = len(ticks)
    flags = [_tick_flags(t) for t in ticks]
    segments: Dict[str, List[Dict[str, Any]]] = {label: [] for label in SEGMENT_SPECS}
    for label, (lo, hi) in SEGMENT_SPECS.items():
        def window_ok(s: int, e: int) -> bool:
            if label == "natural_neutral":
                for i in range(s, e):
                    dh, rej, _m = flags[i]
                    if rej or ticks[i]["reward"] > 0.05 or abs(dh) >= 0.05:
                        return False
                return True
            if label == "natural_pos":
                return any(ticks[i]["reward"] >= 0.15 or flags[i][0] <= -0.15
                           for i in range(s, e))
            # natural_neg: >= 1 real rejection AND 0 meals
            if not any(flags[i][1] for i in range(s, e)):
                return False
            return all(not flags[i][2] for i in range(s, e))

        s = 0
        while s < n:
            best: Optional[int] = None
            e = s
            while e < n and (e - s) < hi:
                e += 1
                if window_ok(s, e):
                    best = e
            if best is not None and best - s >= lo:
                w = ticks[s:best]
                segments[label].append({
                    "start": s,
                    "end": best,
                    "length": best - s,
                    "tick_ids": [t["tick"] for t in w],
                    "n_rejections": sum(1 for i in range(s, best) if flags[i][1]),
                    "n_meals": sum(1 for i in range(s, best) if flags[i][2]),
                    "mean_reward": float(np.mean([t["reward"] for t in w])),
                    "max_reward": float(max(t["reward"] for t in w)),
                    "min_d_hunger": float(min(flags[i][0] for i in range(s, best))),
                })
                s = best
            else:
                s += 1
    return segments


# --- Real baseline corpus ---------------------------------------------------------

def _new_session(ckpt: Path, seed: int, profile: str):
    from mochi.terrarium.population_session import PopulationSession

    return PopulationSession(
        checkpoint_path=ckpt,
        habitat_profile=profile,
        care_profile=CARE_PROFILE,
        count=COUNT,
        seed=seed,
        family_demo=False,
        speech_adapter_path=str(SPEECH_ADAPTER_PATH),
        motor_adapter_path=str(MOTOR_ADAPTER_PATH),
    )


def collect_real_corpus(ckpt: Path) -> Dict[str, Any]:
    t0 = time.time()
    worlds: List[Dict[str, Any]] = []
    for split, seeds, cues in (("dev", DEV_SEEDS, DEV_CUES),
                               ("real_confirm", REAL_CONFIRM_SEEDS, EVAL_CUES)):
        for i, seed in enumerate(seeds):
            profile = LAYERED if i % 2 == 0 else FLAT
            sess = _new_session(ckpt, seed, profile)
            rt = sess.runtime
            setup = setup_varied_world(rt, seed, cues, extra_items=EXTRA_ITEMS,
                                       forbidden_cue=None)
            actor = rt.actors[0]
            aid = actor.id
            ticks: List[Dict[str, Any]] = []
            for _ in range(CORPUS_TICKS):
                audits = rt.step()
                a = audits[aid]
                ex = a["executed_action"]
                oc = a["outcome"]
                ticks.append({
                    "tick": a["tick"],
                    "proposed": a["proposed_action"]["verb"],
                    "executed": ex["verb"],
                    "status": ex["status"],
                    "reward": float(oc.get("reward", 0.0)),
                    "body_before": a["body_state"],
                    "body_after": oc.get("body_state_after", a["body_state"]),
                    "u": u_from_audit(a),
                    "memory_written": oc.get("memory_written"),
                    "attended_target_id": a["observation"].get("attended_target_id"),
                })
            executed_counts = {v: sum(1 for t in ticks if t["executed"] == v) for v in VERBS}
            worlds.append({
                "split": split,
                "seed": seed,
                "profile": profile,
                "cue_pool": [_cue_name(c) for c in cues],
                "setup": setup,
                "executed_counts": executed_counts,
                "ticks": ticks,
                "segments": extract_segments(ticks),
            })
            print(f"[corpus] {split} seed={seed} profile={profile} done "
                  f"({time.time() - t0:.1f}s)", flush=True)
            del sess

    dev = [w for w in worlds if w["split"] == "dev"]
    unique_seqs = {tuple(t["executed"] for t in w["ticks"]) for w in dev}
    seg_counts = {label: sum(len(w["segments"][label]) for w in dev)
                  for label in SEGMENT_SPECS}
    diversity = {
        "n_dev_worlds": len(dev),
        "unique_executed_sequences_dev": len(unique_seqs),
        "diverse_unique_gt_1": bool(len(unique_seqs) > 1),
        "segment_counts_dev": seg_counts,
        "segment_thresholds": MIN_SEGMENTS_DEV,
        "substantial_segments": bool(
            all(seg_counts[label] >= MIN_SEGMENTS_DEV[label] for label in MIN_SEGMENTS_DEV)),
    }

    artifact: Dict[str, Any] = {
        "experiment": "affect_1.v2_real_corpus",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": time.time() - t0,
        "environment": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "hf_hub_offline": True,
            "transformers_offline": True,
            "checkpoint_path": str(ckpt),
            "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
            "speech_adapter_path": str(SPEECH_ADAPTER_PATH),
        },
        "design": {
            "care_profile": CARE_PROFILE,
            "count": COUNT,
            "ticks": CORPUS_TICKS,
            "family_demo": False,
            "profiles": "alternating layered_habitat / flat_debug per seed index",
            "extra_items": EXTRA_ITEMS,
            "dev_seeds": DEV_SEEDS,
            "real_confirm_seeds": REAL_CONFIRM_SEEDS,
            "dev_cues": [_cue_name(c) for c in DEV_CUES],
            "eval_cues": [_cue_name(c) for c in EVAL_CUES],
            "segment_specs": {k: list(v) for k, v in SEGMENT_SPECS.items()},
            "u_t_dims": ["clip(delta_energy,-1,1)", "clip(-delta_hunger,-1,1)",
                         "tanh(reward)", "success_non_wait", "rejected", "wait",
                         "caretaker_touch"],
        },
        "diversity_check_dev": diversity,
        "worlds": worlds,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1, default=_json_default)
    print(f"[corpus] wrote {CORPUS_PATH} ({time.time() - t0:.1f}s)", flush=True)

    if not diversity["diverse_unique_gt_1"]:
        raise AssertionError(f"DEV trajectories not diverse: {len(unique_seqs)} unique sequences")
    if not diversity["substantial_segments"]:
        raise AssertionError(f"DEV segment counts not substantial: {seg_counts} "
                             f"(need {MIN_SEGMENTS_DEV})")
    return artifact


# --- Confound-free paired arena verification -----------------------------------------

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    ta = torch.tensor(a, dtype=torch.float64)
    tb = torch.tensor(b, dtype=torch.float64)
    return float((ta @ tb) / (ta.norm() * tb.norm()).clamp(min=1e-12))


def verify_clean_paired_arena(ckpt: Path) -> Dict[str, Any]:
    from mochi.terrarium.population_persistence import PopulationSaveManager

    t0 = time.time()
    all_cues = list(DEV_CUES) + list(EVAL_CUES)
    per_seed: List[Dict[str, Any]] = []
    for i, seed in enumerate(CONFIRM_SEEDS):
        b_cue = EVAL_CUES[i % len(EVAL_CUES)]
        a_cue = next(c for c in DEV_CUES if c[0] != b_cue[0] and c[1] != b_cue[1])
        profile = LAYERED if i % 2 == 0 else FLAT
        sess = _new_session(ckpt, seed, profile)
        rt = sess.runtime
        setup = setup_varied_world(rt, seed, all_cues, extra_items=EXTRA_ITEMS,
                                   forbidden_cue=a_cue)
        actor = rt.actors[0]
        aid = actor.id
        pos = actor.state.position
        b_id = rt.habitat.spawn_entity(
            "food", b_cue[0], b_cue[1], pos.x + 0.8, pos.y,
            entity_id=f"evalB_{seed}", regrows=False, authored=True,
        )
        actor.state.working_state = WorkingInteractionState()
        actor.cognition.memory_bank.clear()
        body = actor.state.body_state
        snap = PopulationSaveManager.save_to_dict(
            rt, seed=seed, simulation_time=rt.habitat.sim_clock,
            is_paused=False, speed_multiplier=1.0, last_applied_player_seq=0,
        )

        # (b) zero entities share shape OR color with the forbidden a_cue
        collisions = [eid for eid, ent in rt.habitat.entities.items()
                      if ent.shape == a_cue[0] or ent.color == a_cue[1]]

        # (c) retrieval-key cosine between obs_b and each a_cue history engram < 0.60
        ent_a = _make_entity(f"entA_{seed}", a_cue[0], a_cue[1], 0.8)
        obs_a = Observation(tick=rt.habitat.tick, body_state=body,
                            perceived_entities=[ent_a], attended_target_id=ent_a.id)
        hist_engrams = {
            "POS": build_arm_engram(obs_a, ent_a, "POS", body),
            "NEG_REAL": build_arm_engram(obs_a, ent_a, "NEG_REAL", body),
            "NEU_FREQ": _wait_arm_engram(obs_a, ent_a, body),
        }
        ent_b = _make_entity(b_id, b_cue[0], b_cue[1], 0.8)
        obs_b = Observation(tick=rt.habitat.tick, body_state=body,
                            perceived_entities=[ent_b], attended_target_id=b_id)
        q_b = build_retrieval_key(obs_b)
        cosines = {arm: _cosine(q_b, e.key) for arm, e in hist_engrams.items()}
        obs_real = rt.observation_for(actor)
        q_real = build_retrieval_key(obs_real)
        real_cosines = {arm: _cosine(q_real, e.key) for arm, e in hist_engrams.items()}

        # (d) fork the unmodified baseline across (POS, NEG_REAL, NEU_FREQ)
        arm_exec: Dict[str, List[Dict[str, Any]]] = {}
        for arm in ("POS", "NEG_REAL", "NEU_FREQ"):
            PopulationSaveManager.restore_population(
                copy.deepcopy(snap), rt, checkpoint_path=ckpt)
            actor = rt.actors[0]
            actor.cognition.brain.clear_steering()
            actor.cognition.memory_bank.clear()
            actor.cognition.memory_bank.insert(hist_engrams[arm])
            seq: List[Dict[str, Any]] = []
            for _ in range(PAIRED_TICKS):
                audits = rt.step()
                seq.append(audits[aid]["executed_action"])
            arm_exec[arm] = seq
        ref = arm_exec["POS"]
        mismatched_arms = [arm for arm in ("NEG_REAL", "NEU_FREQ") if arm_exec[arm] != ref]

        # (a) world-setup signature (must differ across seeds)
        signature = json.dumps({
            "profile": profile,
            "actors": [[round(a.state.position.x, 3), round(a.state.position.y, 3),
                        [round(v, 4) for v in a.state.body_state.as_vector()]]
                       for a in rt.actors],
            "entities": sorted([eid, ent.shape.value, ent.color.value,
                                round(ent.position.x, 3), round(ent.position.y, 3)]
                               for eid, ent in rt.habitat.entities.items()),
        }, sort_keys=True)

        per_seed.append({
            "seed": seed,
            "profile": profile,
            "a_cue": _cue_name(a_cue),
            "b_cue": _cue_name(b_cue),
            "b_entity_id": b_id,
            "setup": setup,
            "cue_collisions": collisions,
            "cosine_vs_hist_engrams": cosines,
            "real_obs_cosine_vs_hist_engrams": real_cosines,
            "mismatched_arms": mismatched_arms,
            "arm_executed_bit_identical": not mismatched_arms,
            "setup_signature": signature,
        })
        print(f"[paired] seed={seed} profile={profile} a={_cue_name(a_cue)} "
              f"b={_cue_name(b_cue)} collisions={len(collisions)} "
              f"max_cos={max(cosines.values()):.4f} mismatches={mismatched_arms} "
              f"({time.time() - t0:.1f}s)", flush=True)
        del sess

    signatures = {s["setup_signature"] for s in per_seed}
    aggregate = {
        "n_seeds": len(CONFIRM_SEEDS),
        "ticks_per_fork": PAIRED_TICKS,
        "arms": ["POS", "NEG_REAL", "NEU_FREQ"],
        "retrieval_gate": RETRIEVAL_GATE,
        "distinct_world_setups": len(signatures),
        "seeds_with_cue_collisions": sum(1 for s in per_seed if s["cue_collisions"]),
        "max_cosine_vs_hist_engrams": max(
            max(s["cosine_vs_hist_engrams"].values()) for s in per_seed),
        "max_real_obs_cosine_vs_hist_engrams": max(
            max(s["real_obs_cosine_vs_hist_engrams"].values()) for s in per_seed),
        "seed_mismatches": sum(1 for s in per_seed if s["mismatched_arms"]),
        "all_checks_pass": bool(
            len(signatures) == len(CONFIRM_SEEDS)
            and all(not s["cue_collisions"] for s in per_seed)
            and all(max(s["cosine_vs_hist_engrams"].values()) < RETRIEVAL_GATE
                    for s in per_seed)
            and all(not s["mismatched_arms"] for s in per_seed)),
    }
    artifact: Dict[str, Any] = {
        "experiment": "affect_1.v2_clean_paired_arena",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": time.time() - t0,
        "environment": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "hf_hub_offline": True,
            "transformers_offline": True,
            "checkpoint_path": str(ckpt),
            "motor_adapter_path": str(MOTOR_ADAPTER_PATH),
            "speech_adapter_path": str(SPEECH_ADAPTER_PATH),
        },
        "design": {
            "confirm_seeds": CONFIRM_SEEDS,
            "care_profile": CARE_PROFILE,
            "count": COUNT,
            "extra_items": EXTRA_ITEMS,
            "cue_pool": [_cue_name(c) for c in all_cues],
            "a_cue_rule": "first DEV_CUES cue differing from b_cue in BOTH shape and color",
            "b_cue_rule": "EVAL_CUES[i % 8]",
            "forbidden_cue": "a_cue: no arena entity shares its shape OR color",
            "cosine_fact": "share either shape or color at matching BodyState -> 0.648 >= 0.60; "
                           "differ in both -> 0.296 < 0.60",
            "snapshot": "PopulationSaveManager.save_to_dict after spawn+clear; forks restore "
                        "deep copies (world.rng, action_selector.rng, context included)",
        },
        "aggregate": aggregate,
        "per_seed": [{k: v for k, v in s.items() if k != "setup_signature"}
                     for s in per_seed],
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PAIRED_ARENA_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1, default=_json_default)
    print(f"[paired] wrote {PAIRED_ARENA_PATH} ({time.time() - t0:.1f}s)", flush=True)

    if not aggregate["all_checks_pass"]:
        raise AssertionError(f"paired-arena checks failed: {aggregate}")
    return artifact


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

    print(f"[affect_1 v2] repo_root={REPO_ROOT}", flush=True)
    brain, ckpt = load_brain()
    from mochi.checkpoints import checkpoint_identity
    identity = checkpoint_identity(ckpt)
    print(f"[affect_1 v2] brain loaded: {ckpt} sha256={identity.get('sha256')}", flush=True)

    corpus = collect_real_corpus(ckpt)
    paired = verify_clean_paired_arena(ckpt)

    # ---- concise summary ----
    div = corpus["diversity_check_dev"]
    agg = paired["aggregate"]
    print("\n=== AFFECT-1 V2 collection summary ===", flush=True)
    print(f"checkpoint={ckpt.name} sha256={identity.get('sha256')} | "
          f"care={CARE_PROFILE} count={COUNT} cpu offline | runtime={time.time() - t0:.1f}s",
          flush=True)
    print(f"corpus: {CORPUS_PATH.name} | worlds={len(corpus['worlds'])} "
          f"(dev={len(DEV_SEEDS)}, real_confirm={len(REAL_CONFIRM_SEEDS)}) x {CORPUS_TICKS} ticks",
          flush=True)
    print(f"  DEV diversity: unique executed sequences={div['unique_executed_sequences_dev']} "
          f"(>1: {div['diverse_unique_gt_1']})", flush=True)
    print(f"  DEV segment counts: {div['segment_counts_dev']} "
          f"thresholds={div['segment_thresholds']} substantial={div['substantial_segments']}",
          flush=True)
    confirm_counts = {}
    for w in corpus["worlds"]:
        if w["split"] == "real_confirm":
            for label in SEGMENT_SPECS:
                confirm_counts[label] = confirm_counts.get(label, 0) + len(w["segments"][label])
    print(f"  REAL_CONFIRM segment counts: {confirm_counts}", flush=True)
    print(f"paired arena: {PAIRED_ARENA_PATH.name} | seeds={agg['n_seeds']} x "
          f"{agg['ticks_per_fork']} ticks x 3 arms", flush=True)
    print(f"  (a) distinct world setups: {agg['distinct_world_setups']}/{agg['n_seeds']}", flush=True)
    print(f"  (b) seeds with cue-A collisions: {agg['seeds_with_cue_collisions']}", flush=True)
    print(f"  (c) max cosine vs hist engrams: {agg['max_cosine_vs_hist_engrams']:.4f} "
          f"(gate {agg['retrieval_gate']}; real-obs max "
          f"{agg['max_real_obs_cosine_vs_hist_engrams']:.4f})", flush=True)
    print(f"  (d) baseline bit-identity seed mismatches across (POS, NEG_REAL, NEU_FREQ): "
          f"{agg['seed_mismatches']}/{agg['n_seeds']}", flush=True)
    print(f"  all_checks_pass={agg['all_checks_pass']}", flush=True)


if __name__ == "__main__":
    main()

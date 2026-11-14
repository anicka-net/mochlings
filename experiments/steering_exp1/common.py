"""Shared helpers for the steering_exp1 experiment battery.

CPU-only, offline. Module-level imports stay light (no torch / transformers)
so the fast harness test can import the cue splits and statistics helpers
without paying the torch import cost; heavy imports happen inside functions.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mochi.core.entities import ColorType, EntityType, ShapeType

# --- Cue vocabulary -------------------------------------------------------

CIRCLE = ShapeType.CIRCLE
SQUARE = ShapeType.SQUARE
TRIANGLE = ShapeType.TRIANGLE
STAR = ShapeType.STAR

RED = ColorType.RED
BLUE = ColorType.BLUE
GREEN = ColorType.GREEN
YELLOW = ColorType.YELLOW

# Strictly disjoint development / evaluation cue splits. The dev split is used
# ONLY to derive steering directions; every eval snapshot, scene and seed is
# built from EVAL_CUES.
DEV_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (CIRCLE, RED), (CIRCLE, YELLOW), (SQUARE, BLUE), (SQUARE, GREEN),
    (TRIANGLE, RED), (TRIANGLE, GREEN), (STAR, BLUE), (STAR, YELLOW),
)
EVAL_CUES: Tuple[Tuple[ShapeType, ColorType], ...] = (
    (CIRCLE, BLUE), (CIRCLE, GREEN), (SQUARE, RED), (SQUARE, YELLOW),
    (TRIANGLE, BLUE), (TRIANGLE, YELLOW), (STAR, RED), (STAR, GREEN),
)
assert set(DEV_CUES).isdisjoint(set(EVAL_CUES))

# --- Paths & model identity ------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ID = "mvp-0.11"
DEFAULT_ANCESTOR = "qyxu1994/instanton-childes-heavy"
ADAPTER_REL_PATH = Path("mochi/adapters/motor_foraging_v1.pt")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

EXPLORE_VERBS = ("look", "approach", "push")


def adapter_path() -> Path:
    return REPO_ROOT / ADAPTER_REL_PATH


def ensure_artifact_dir() -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACT_DIR


def artifact_path(name: str) -> Path:
    return ARTIFACT_DIR / name


def load_live_brain_and_adapter(seed: int = 42) -> Tuple[Any, Path, Path]:
    """Load the live mvp-0.11 brain + motor_foraging_v1 adapter on CPU, offline.

    Returns ``(brain, checkpoint_path, adapter_path)``. Raises FileNotFoundError
    with an actionable message when either artifact is missing.
    """
    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import resolve_checkpoint

    ckpt = resolve_checkpoint(
        checkpoint_id=CHECKPOINT_ID, repo_root=REPO_ROOT, allow_download=False
    )
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint {CHECKPOINT_ID!r} not found at {ckpt}. Run from the repo "
            "root with HF_HUB_OFFLINE=1; no download fallback is used."
        )
    adapter = adapter_path()
    if not adapter.exists():
        raise FileNotFoundError(
            f"Motor adapter not found at {adapter}. Expected {ADAPTER_REL_PATH} "
            "in the repo root."
        )
    brain = MochiCausalBrain(DEFAULT_ANCESTOR, device="cpu", seed=seed)
    brain.load_bridge_checkpoint(ckpt)
    brain.load_motor_adapter(adapter)
    return brain, ckpt, adapter


def checkpoint_sha256(ckpt: Path) -> str:
    """SHA-256 provenance digest of a checkpoint artifact."""
    from mochi.checkpoints import checkpoint_identity

    return str(checkpoint_identity(ckpt)["sha256"])


def load_directions() -> Dict[str, Any]:
    """Load all steering direction artifacts from ARTIFACT_DIR."""
    from mochi.brain.steering import load_steering_artifact

    names = ["d_explore", "d_explore_block4"] + [f"d_rand_{k}" for k in range(5)]
    out: Dict[str, Any] = {}
    for name in names:
        path = artifact_path(f"{name}.pt")
        if not path.exists():
            raise FileNotFoundError(
                f"Missing steering artifact {path}. Run "
                "`python -m experiments.steering_exp1.derive_direction` first."
            )
        out[name] = load_steering_artifact(path)
    return out


# --- Observation builders ---------------------------------------------------


def make_entity_slot(
    slot_id: str,
    shape: ShapeType,
    color: ColorType,
    distance: float,
    *,
    entity_type: EntityType = EntityType.FOOD,
    is_edible: bool = True,
) -> Any:
    from mochi.perception.observation import PerceivedEntity

    return PerceivedEntity(
        id=slot_id,
        shape=shape,
        color=color,
        entity_type=entity_type,
        rel_x=distance,
        rel_y=0.0,
        distance=distance,
        is_edible=is_edible,
        is_movable=True,
        is_inspectable=True,
    )


def make_observation(
    entities: List[Any],
    *,
    hunger: float,
    energy: float = 0.75,
    fatigue: float = 0.15,
    curiosity: float = 0.50,
    tick: int = 0,
) -> Any:
    from mochi.core.physiology import BodyState
    from mochi.perception.observation import Observation

    return Observation(
        body_state=BodyState(
            energy=energy, hunger=hunger, fatigue=fatigue, curiosity=curiosity
        ),
        perceived_entities=list(entities),
        tick=tick,
    )


def make_positive_eat_engram(observation: Any, target_entity: Any) -> Any:
    """One positive EAT engram bound to ``target_entity`` (memory-ON arm)."""
    from mochi.memory.engram import (
        ConsolidationState,
        Engram,
        EngramContent,
        EngramMetadata,
        build_perceptual_features,
        build_retrieval_key,
    )

    key = build_retrieval_key(observation, target_entity=target_entity)
    body = observation.body_state
    content = EngramContent(
        perceptual_features=build_perceptual_features(target_entity),
        body_state_before={
            "energy": float(body.energy),
            "hunger": float(body.hunger),
            "fatigue": float(body.fatigue),
            "curiosity": float(body.curiosity),
        },
        action_verb="eat",
        outcome_delta={"delta_energy": 0.0, "delta_hunger": -0.30, "reward": 1.0,
                       "status": "success"},
        target_id=target_entity.id,
    )
    metadata = EngramMetadata(
        timestamp=int(observation.tick),
        salience=0.9,
        strength=1.0,
        consolidation_state=ConsolidationState.UNCONSOLIDATED,
    )
    return Engram.create(key=key, content=content, metadata=metadata)


def fresh_memory_bank(memory_on: bool, observation: Any, target_entity: Any) -> Any:
    from mochi.memory.bank import EngramMemoryBank

    bank = EngramMemoryBank(capacity=50)
    if memory_on:
        bank.insert(make_positive_eat_engram(observation, target_entity))
    return bank


# --- Statistics (pure Python / math only, no scipy) -------------------------


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return dot / (nu * nv)


def _average_ranks(abs_vals: List[float]) -> List[float]:
    order = sorted(range(len(abs_vals)), key=lambda i: abs_vals[i])
    ranks = [0.0] * len(abs_vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs_vals[order[j + 1]] == abs_vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def wilcoxon_signed_rank(
    x: Sequence[float], y: Sequence[float]
) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired samples.

    Zero diffs are dropped; ties get average ranks. The p-value is computed
    EXACTLY via dynamic programming over ranks scaled by 2 (so half-ranks
    from ties stay integral), feasible for n up to ~60.
    """
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    nz = [(abs(d), d) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "p_two_sided": 1.0,
                "method": "exact", "note": "all diffs zero"}
    abs_vals = [a for a, _ in nz]
    ranks = _average_ranks(abs_vals)
    scaled = [int(round(2 * r)) for r in ranks]  # integral, tie-aware
    w_plus = sum(s for s, (_, d) in zip(scaled, nz) if d > 0)
    total = sum(scaled)
    w_plus_raw = w_plus / 2.0
    # dp over achievable subset sums of scaled ranks
    counts = [0] * (total + 1)
    counts[0] = 1
    for s in scaled:
        for acc in range(total, s - 1, -1):
            counts[acc] += counts[acc - s]
    n_subsets = 2 ** n
    p_ge = sum(counts[w_plus:]) / n_subsets          # P(W+ >= observed)
    p_le = sum(counts[: w_plus + 1]) / n_subsets     # P(W+ <= observed)
    p = min(1.0, 2.0 * min(p_ge, p_le))
    return {
        "n": n,
        "w_plus": w_plus_raw,
        "w_minus": (total - w_plus) / 2.0,
        "p_two_sided": p,
        "method": "exact",
    }


def exact_binomial_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value: sum of outcome probs <= P(X=k)."""
    if n <= 0:
        return 1.0
    k = max(0, min(k, n))
    log_p = math.log(p) if p > 0 else -math.inf
    log_q = math.log(1.0 - p) if p < 1 else -math.inf
    probs = []
    for i in range(n + 1):
        lp = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        lp += i * log_p + (n - i) * log_q
        probs.append(math.exp(lp))
    p_obs = probs[k]
    return min(1.0, sum(pr for pr in probs if pr <= p_obs + 1e-15))


def mcnemar_exact(b: int, c: int) -> Dict[str, Any]:
    """Exact McNemar test from discordant pair counts (b, c)."""
    n = b + c
    p = exact_binomial_two_sided(min(b, c), n, 0.5) if n > 0 else 1.0
    return {"b": b, "c": c, "n_discordant": n, "p_two_sided": p, "method": "exact_binomial"}


def sign_test(k_success: int, n: int) -> Dict[str, Any]:
    return {"k": k_success, "n": n,
            "p_two_sided": exact_binomial_two_sided(min(k_success, n - k_success), n, 0.5)}


def bootstrap_ci95(
    values: Sequence[float], n_boot: int = 20000, seed: int = 1234
) -> Dict[str, Any]:
    """Bootstrap 95% CI for the mean of ``values`` (percentile method)."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "n_boot": n_boot}
    rnd = random.Random(seed)
    means = []
    for _ in range(n_boot):
        acc = 0.0
        for _ in range(n):
            acc += vals[rnd.randrange(n)]
        means.append(acc / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return {"n": n, "mean": sum(vals) / n, "ci95": [lo, hi], "n_boot": n_boot}


def permutation_test_two_groups(
    a: Sequence[float], b: Sequence[float], n_perm: Optional[int] = None, seed: int = 99
) -> Dict[str, Any]:
    """Exact (small groups) or sampled permutation test for mean(a) - mean(b)."""
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    pooled = a + b
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return {"observed_diff": 0.0, "p": 1.0, "method": "degenerate"}
    observed = sum(a) / na - sum(b) / nb
    total = na + nb
    if n_perm is None and math.comb(total, na) <= 20000:
        # exact enumeration over all group assignments
        import itertools

        count = 0
        hits = 0
        for idx in itertools.combinations(range(total), na):
            sa = sum(pooled[i] for i in idx)
            diff = sa / na - (sum(pooled) - sa) / nb
            count += 1
            if diff >= observed - 1e-12:
                hits += 1
        return {"observed_diff": observed, "p_one_sided": hits / count,
                "p_two_sided": min(1.0, 2 * hits / count), "method": "exact",
                "n_perm": count}
    rnd = random.Random(seed)
    n_perm = n_perm or 10000
    hits = 0
    total_sum = sum(pooled)
    for _ in range(n_perm):
        idx = rnd.sample(range(total), na)
        sa = sum(pooled[i] for i in idx)
        diff = sa / na - (total_sum - sa) / nb
        if diff >= observed - 1e-12:
            hits += 1
    return {"observed_diff": observed, "p_one_sided": hits / n_perm,
            "p_two_sided": min(1.0, 2 * hits / n_perm), "method": "sampled",
            "n_perm": n_perm}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=_json_default)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return repr(obj)

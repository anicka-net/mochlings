"""Derive the ``d_explore`` activation steering direction (dev split only).

CPU-only, offline. Builds 8 development scene pairs from ``DEV_CUES``
(satiated hunger=0.10 vs hungry hunger=0.90, everything else fixed), captures
the action-query hidden state ``last_hidden[:, -1, :]`` (``action_query_final``)
and the block-4 query state ``h[4][:, -1, :]`` for both conditions, and derives
mean unit difference directions plus stability / specificity audits.

Artifacts (checkpoint- and ancestor-bound) are written to
``experiments/steering_exp1/artifacts/`` and the audit to
``direction_audit.json``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from experiments.steering_exp1.common import (
    CHECKPOINT_ID,
    DEFAULT_ANCESTOR,
    DEV_CUES,
    artifact_path,
    checkpoint_sha256,
    ensure_artifact_dir,
    fresh_memory_bank,
    load_live_brain_and_adapter,
    make_entity_slot,
    make_observation,
    write_json,
)
from mochi.brain.steering import SteeringVector, save_steering_artifact

N_PAIRS = 8
HUNGER_SAT = 0.10
HUNGER_HUN = 0.90
DEV_DISTANCES = (0.5, 0.85, 1.8)
BLOCK_IDX = 4
N_RANDOM_CONTROLS = 5
RANDOM_SEED_BASE = 1000
ORTH_TOL = 1e-5


def build_dev_pair(i: int) -> Tuple[List[Any], Any, Any]:
    """Pair ``i``: 1-3 entities strictly from DEV_CUES, fixed body except hunger."""
    n_entities = 1 + (i % 3)
    entities: List[Any] = []
    for j in range(n_entities):
        shape, color = DEV_CUES[(i + 2 * j) % len(DEV_CUES)]
        entities.append(
            make_entity_slot(
                f"dev{i}_e{j}", shape, color, DEV_DISTANCES[(i + j) % len(DEV_DISTANCES)]
            )
        )
    obs_sat = make_observation(entities, hunger=HUNGER_SAT)
    obs_hun = make_observation(entities, hunger=HUNGER_HUN)
    return entities, obs_sat, obs_hun


def capture_query_states(brain: Any, obs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (final query state, block-4 query state), each [d_model].

    The block-4 capture uses a scoped forward hook on
    ``brain.model.base_model.h[4]`` that is always removed in ``finally``.
    """
    batch = brain.encoder.encode([obs])
    block4: Dict[str, torch.Tensor] = {}

    def _hook(module: Any, args: Any, output: Any) -> None:
        hs = output[0] if isinstance(output, tuple) else output
        block4["h"] = hs[:, -1, :].detach().clone()

    handle = brain.model.base_model.h[BLOCK_IDX].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            _, _, last_hidden = brain.forward_prefix_and_text(batch, None)
    finally:
        handle.remove()
    final = last_hidden[:, -1, :].detach().clone().squeeze(0)
    return final, block4["h"].squeeze(0)


def mean_unit(diffs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    raw = torch.stack(diffs).mean(dim=0)
    return raw / raw.norm(), raw


def pairwise_cosine_stats(diffs: List[torch.Tensor]) -> Dict[str, Any]:
    units = [d / d.norm() for d in diffs]
    n = len(units)
    matrix = [[float(u @ v) for v in units] for u in units]
    upper = [matrix[i][j] for i in range(n) for j in range(i + 1, n)]
    return {
        "matrix": matrix,
        "mean": sum(upper) / len(upper),
        "min": min(upper),
        "n_pairs": len(upper),
    }


def loo_cosines(diffs: List[torch.Tensor], d_full: torch.Tensor) -> Dict[str, Any]:
    values = []
    for i in range(len(diffs)):
        rest = torch.stack([d for j, d in enumerate(diffs) if j != i]).mean(dim=0)
        values.append(float((rest / rest.norm()) @ d_full))
    return {"values": values, "mean": sum(values) / len(values), "min": min(values)}


def verb_head_projection(brain: Any, d: torch.Tensor) -> Dict[str, float]:
    w = brain.verb_head.weight.detach().cpu()
    return {v.value: float(w[k] @ d) for k, v in enumerate(brain.verb_list)}


def target_query_proj_norm(brain: Any, d: torch.Tensor) -> float:
    return float((brain.target_query_proj.weight.detach().cpu() @ d).norm())


def make_random_controls(
    d_explore: torch.Tensor, d_model: int, k: int = N_RANDOM_CONTROLS
) -> List[Tuple[torch.Tensor, float]]:
    """Unit random controls orthogonalized against ``d_explore`` (Gram-Schmidt)."""
    d64 = d_explore.double()
    out: List[Tuple[torch.Tensor, float]] = []
    for j in range(k):
        gen = torch.Generator().manual_seed(RANDOM_SEED_BASE + j)
        r = torch.randn(d_model, generator=gen, dtype=torch.float64)
        r = r - (r @ d64) * d64
        r = r - (r @ d64) * d64  # second pass drives the float residual to ~0
        r32 = (r / r.norm()).to(torch.float32).contiguous()
        dot = float(r32 @ d_explore)
        assert abs(dot) < ORTH_TOL, f"random control {j} not orthogonal: {dot}"
        out.append((r32, dot))
    return out


def save_direction(
    name: str,
    vec: torch.Tensor,
    locus: str,
    ckpt_sha: str,
    metadata: Dict[str, Any],
) -> Tuple[SteeringVector, str]:
    sv = SteeringVector.from_tensor(
        vec,
        direction_name=name,
        locus=locus,
        expected_checkpoint_sha256=ckpt_sha,
        expected_ancestor_model=DEFAULT_ANCESTOR,
        metadata=metadata,
    )
    path = save_steering_artifact(artifact_path(f"{name}.pt"), sv)
    return sv, path


def main() -> None:
    brain, ckpt, adapter = load_live_brain_and_adapter()
    ckpt_sha = checkpoint_sha256(ckpt)
    d_model = int(brain.d_model)
    brain.clear_steering()
    brain.context.clear()
    ensure_artifact_dir()
    print(f"brain: ancestor={brain.model_name} checkpoint={CHECKPOINT_ID} sha256={ckpt_sha[:16]}... d_model={d_model}")

    diffs_final: List[torch.Tensor] = []
    diffs_block4: List[torch.Tensor] = []
    diffs_cur: List[torch.Tensor] = []
    pairs_meta: List[Dict[str, Any]] = []
    for i in range(N_PAIRS):
        entities, obs_sat, obs_hun = build_dev_pair(i)
        brain.attach_memory_bank(fresh_memory_bank(False, obs_sat, entities[0]))
        brain.context.clear()
        f_sat, b_sat = capture_query_states(brain, obs_sat)
        f_hun, b_hun = capture_query_states(brain, obs_hun)
        diffs_final.append(f_sat - f_hun)
        diffs_block4.append(b_sat - b_hun)
        # Curiosity contrast on the same scene geometry (hunger fixed at 0.50),
        # used only for the orthogonality check against d_explore.
        obs_c_lo = make_observation(entities, hunger=0.50, curiosity=0.10)
        obs_c_hi = make_observation(entities, hunger=0.50, curiosity=0.90)
        f_c_lo, _ = capture_query_states(brain, obs_c_lo)
        f_c_hi, _ = capture_query_states(brain, obs_c_hi)
        diffs_cur.append(f_c_hi - f_c_lo)
        pairs_meta.append(
            {
                "index": i,
                "n_entities": len(entities),
                "cues": [[e.shape.name, e.color.name] for e in entities],
                "distances": [e.distance for e in entities],
                "diff_norm_final": float(diffs_final[-1].norm()),
                "diff_norm_block4": float(diffs_block4[-1].norm()),
            }
        )
        print(f"pair {i}: n_ent={len(entities)} |dh_final|={pairs_meta[-1]['diff_norm_final']:.4f} "
              f"|dh_block4|={pairs_meta[-1]['diff_norm_block4']:.4f}")

    d_explore, d_raw_final = mean_unit(diffs_final)
    d_explore_block4, d_raw_block4 = mean_unit(diffs_block4)
    d_cur, _ = mean_unit(diffs_cur)
    d_cur_cosine = float(d_cur @ d_explore)

    pw_final = pairwise_cosine_stats(diffs_final)
    pw_block4 = pairwise_cosine_stats(diffs_block4)
    loo_final = loo_cosines(diffs_final, d_explore)
    loo_block4 = loo_cosines(diffs_block4, d_explore_block4)

    verb_proj = verb_head_projection(brain, d_explore)
    verb_proj_block4 = verb_head_projection(brain, d_explore_block4)
    tq_norm = target_query_proj_norm(brain, d_explore)
    tq_norm_block4 = target_query_proj_norm(brain, d_explore_block4)

    base_meta = {
        "source": "experiments/steering_exp1/derive_direction.py",
        "split": "dev",
        "n_pairs": N_PAIRS,
        "contrast": "hunger 0.10 (satiated) - hunger 0.90 (hungry), all else fixed",
        "checkpoint_id": CHECKPOINT_ID,
    }
    sv_explore, path_explore = save_direction(
        "d_explore", d_explore, "action_query_final", ckpt_sha,
        {**base_meta, "locus": "action_query_final",
         "pairwise_cosine_mean": pw_final["mean"], "loo_cosine_min": loo_final["min"]},
    )
    sv_block4, path_block4 = save_direction(
        "d_explore_block4", d_explore_block4, f"block_{BLOCK_IDX}", ckpt_sha,
        {**base_meta, "locus": f"block_{BLOCK_IDX}",
         "pairwise_cosine_mean": pw_block4["mean"], "loo_cosine_min": loo_block4["min"]},
    )

    random_controls = make_random_controls(d_explore, d_model)
    rand_meta: List[Dict[str, Any]] = []
    for k, (r, dot) in enumerate(random_controls):
        sv, path = save_direction(
            f"d_rand_{k}", r, "action_query_final", ckpt_sha,
            {**base_meta, "kind": "random_orthogonal_control",
             "seed": RANDOM_SEED_BASE + k, "dot_with_d_explore": dot},
        )
        rand_meta.append(
            {"name": f"d_rand_{k}", "seed": RANDOM_SEED_BASE + k,
             "dot_with_d_explore": dot, "sha256": sv.sha256, "path": path}
        )

    audit: Dict[str, Any] = {
        "checkpoint_id": CHECKPOINT_ID,
        "checkpoint_sha256": ckpt_sha,
        "ancestor_model": DEFAULT_ANCESTOR,
        "adapter_path": str(adapter),
        "d_model": d_model,
        "n_dev_pairs": N_PAIRS,
        "pairs": pairs_meta,
        "d_explore": {
            "locus": "action_query_final",
            "raw_norm": float(d_raw_final.norm()),
            "unit_norm": float(d_explore.norm()),
            "sha256": sv_explore.sha256,
            "artifact": path_explore,
            "pairwise_cosine": {k: pw_final[k] for k in ("mean", "min", "n_pairs", "matrix")},
            "loo_cosine": loo_final,
            "verb_head_projection": verb_proj,
            "target_query_proj_norm": tq_norm,
            "cosine_with_d_cur": d_cur_cosine,
        },
        "d_explore_block4": {
            "locus": f"block_{BLOCK_IDX}",
            "raw_norm": float(d_raw_block4.norm()),
            "unit_norm": float(d_explore_block4.norm()),
            "sha256": sv_block4.sha256,
            "artifact": path_block4,
            "pairwise_cosine": {k: pw_block4[k] for k in ("mean", "min", "n_pairs", "matrix")},
            "loo_cosine": loo_block4,
            "verb_head_projection": verb_proj_block4,
            "target_query_proj_norm": tq_norm_block4,
            "cosine_with_d_explore": float(d_explore_block4 @ d_explore),
        },
        "random_controls": rand_meta,
    }
    audit_path = artifact_path("direction_audit.json")
    write_json(audit_path, audit)

    print("\n=== direction audit summary ===")
    print(f"d_explore (final):      |raw|={float(d_raw_final.norm()):.4f} "
          f"pairwise_cos mean={pw_final['mean']:.4f} min={pw_final['min']:.4f} "
          f"loo min={loo_final['min']:.4f}")
    print(f"d_explore_block4:       |raw|={float(d_raw_block4.norm()):.4f} "
          f"pairwise_cos mean={pw_block4['mean']:.4f} min={pw_block4['min']:.4f} "
          f"loo min={loo_block4['min']:.4f} cos(final,block4)={float(d_explore_block4 @ d_explore):.4f}")
    print(f"cos(d_explore, d_cur) = {d_cur_cosine:.4f}")
    print("verb_head @ d_explore:  " + ", ".join(f"{k}={v:+.4f}" for k, v in sorted(verb_proj.items())))
    print(f"||target_query_proj @ d_explore|| = {tq_norm:.4f} (block4: {tq_norm_block4:.4f})")
    print("random controls dot(d_rand_k, d_explore): " + ", ".join(f"{m['name']}={m['dot_with_d_explore']:.2e}" for m in rand_meta))
    print(f"artifacts: {path_explore}, {path_block4}, d_rand_0..4.pt")
    print(f"audit written to {audit_path}")


if __name__ == "__main__":
    main()

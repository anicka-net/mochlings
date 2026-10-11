import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import torch

from mochi.checkpoints import sha256_file
from mochi.experiments.terrarium_dialogue import Observation
from mochi.experiments.terrarium_repair import interaction_failures, trial
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.session import TerrariumSession


def sanitize(val):
    if isinstance(val, (list, tuple)):
        return [sanitize(v) for v in val]
    if isinstance(val, dict):
        return {k: sanitize(v) for k, v in val.items()}
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def get_tensors(data, prefix=""):
    out = {}
    for k, v in data.items():
        if not prefix and (k.startswith("speech_") or k == "metadata"):
            continue
        full_k = f"{prefix}.{k}" if prefix else k
        if "speech_classifier" in full_k:
            continue
        if isinstance(v, torch.Tensor):
            out[full_k] = v
        elif isinstance(v, dict):
            out.update(get_tensors(v, full_k))
    return out


def run_trials(session, seeds):
    trials, captured = [], []
    orig_step = session.step
    for seed in seeds:
        for words in (None, "hello", "look at the red circle"):
            tick = 0

            def wrapped_step(*args, **kwargs):
                nonlocal tick
                if tick == 20:
                    ctx = session.brain.context.to_tensor(session.brain.device)
                    captured.append({
                        "seed": seed, "words": words,
                        "observation": session.habitat.get_observation().to_dict(),
                        "context_tokens": ctx.cpu().tolist() if ctx is not None else None,
                    })
                tick += 1
                return orig_step(*args, **kwargs)

            try:
                session.step = wrapped_step
                trials.append(trial(session, seed, 1.0, True, words=words, interactions=True))
            finally:
                session.step = orig_step
    return trials, captured


def eval_obs(brain, obs_dict, tokens):
    brain.eval()
    if hasattr(brain, "model"):
        brain.model.eval()
    batch = brain.encoder.encode([Observation.from_dict(obs_dict)])
    res = {}
    with torch.no_grad():
        for mode, ids in [("captured", tokens), ("empty", None)]:
            t_ids = torch.tensor(ids, dtype=torch.long, device=brain.device) if ids is not None else None
            v_log, t_log, _ = brain.forward_prefix_and_text(
                batch, text_ids=t_ids, memory_embeds=None, memory_mask=None, query_type="action"
            )
            res[mode] = {"verb": v_log.detach().cpu(), "target": t_log.detach().cpu()}
    return res


def compare_logits(l1, l2):
    diff = (l1 - l2).abs()
    fin = diff[torch.isfinite(diff)]
    return {"equal": bool(torch.equal(l1, l2)), "max_finite_abs_diff": float(fin.max()) if fin.numel() > 0 else 0.0}


def main():
    parser = argparse.ArgumentParser(description="Terrarium context diagnostic")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11201])
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)

    s_base = TerrariumSession(checkpoint_path=args.baseline, habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    s_cand = TerrariumSession(checkpoint_path=args.candidate, habitat_profile=TerrariumHabitat.PROFILE_LAYERED_HABITAT)
    t_base, cap_base = run_trials(s_base, args.seeds)
    t_cand, cap_cand = run_trials(s_cand, args.seeds)

    obs_comp = []
    for cap in cap_base + cap_cand:
        b_res, c_res = eval_obs(s_base.brain, cap["observation"], cap["context_tokens"]), eval_obs(s_cand.brain, cap["observation"], cap["context_tokens"])
        entry = {"seed": cap["seed"], "words": cap["words"], "explicit_memories": None, "modes": {}}
        for mode in ("captured", "empty"):
            vb, vc = b_res[mode]["verb"], c_res[mode]["verb"]
            tb, tc = b_res[mode]["target"], c_res[mode]["target"]
            entry["modes"][mode] = {
                "verb_comparison": compare_logits(vb, vc), "target_comparison": compare_logits(tb, tc),
                "baseline_verb_logits": sanitize(vb.tolist()), "candidate_verb_logits": sanitize(vc.tolist()),
                "baseline_target_logits": sanitize(tb.tolist()), "candidate_target_logits": sanitize(tc.tolist()),
            }
        obs_comp.append(entry)

    tb_dict, tc_dict = (get_tensors(torch.load(p, map_location="cpu")) for p in (args.baseline, args.candidate))
    kb, kc = set(tb_dict.keys()), set(tc_dict.keys())
    results = {
        "hashes": {"baseline_sha256": sha256_file(args.baseline), "candidate_sha256": sha256_file(args.candidate), "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "trial_source_hash": hashlib.sha256(Path(inspect.getfile(trial)).read_bytes()).hexdigest()},
        "config": {"profile": TerrariumHabitat.PROFILE_LAYERED_HABITAT, "seeds": args.seeds},
        "trials": {"baseline": {"trials": t_base, "failures": interaction_failures(t_base)}, "candidate": {"trials": t_cand, "failures": interaction_failures(t_cand)}},
        "captured_observations": {"baseline": cap_base, "candidate": cap_cand}, "observation_comparisons": obs_comp,
        "payload_comparison": {"missing_in_candidate": sorted(kb - kc), "missing_in_baseline": sorted(kc - kb), "shared_tensors": {k: bool(torch.equal(tb_dict[k], tc_dict[k])) for k in sorted(kb & kc)}},
    }
    (args.output / "results.json").write_text(json.dumps(sanitize(results), indent=2), encoding="utf-8")
    print(f"Diagnostic completed for {len(args.seeds)} seed(s). Baseline failures: {results['trials']['baseline']['failures']}; Candidate failures: {results['trials']['candidate']['failures']}")

if __name__ == "__main__":
    main()

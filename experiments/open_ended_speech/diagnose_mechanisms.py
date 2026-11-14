"""Step-1 mechanism diagnosis: why does speech_grounded_v2 collapse on open-ended prompts?

Standalone, offline, CPU-only diagnostic. It does NOT modify any production file:
all ablations are done on isolated in-memory brain instances via flag toggles on
registered buffers and temporary forward hooks.

Run from the repository root:

    HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        PYTHONPATH=. .venv/bin/python experiments/open_ended_speech/diagnose_mechanisms.py

Outputs:
    artifacts/open_ended_speech/step1_diagnosis.json   (full machine-readable results)
    artifacts/open_ended_speech/step1_diagnosis.md     (human-readable summary)
    stdout                                             (the same Markdown summary)

Arms:
    raw_ancestor        frozen qyxu1994/instanton-childes-heavy via generate_speech
    ancestor_bridge     raw ancestor + its own bridge checkpoint, generate_speech
    mvp011_unadapted    mvp-0.11 bridge, speech_readout disabled (plain LM on the
                        grounded prefix), via generate_grounded_speech
    l1_adapter          mvp-0.11 + artifacts/language-l1-20261107/adapter-grounded.pt
    v2_default          mvp-0.11 + mochi/adapters/speech_grounded_v2.pt
    v2_no_fusion        v2 with speech_ground_fusion_enabled = False
    v2_no_ground_head   v2 with speech_ground_head output zeroed (forward hook)
    v2_no_readout       v2 with speech_readout output zeroed (forward hook)
    v2_no_attn_adapters v2 with speech_attention_adapters.enabled = False
    v2_alpha_{0,0.25,0.5,1}  v2 with (delta+grounded+fusion) scaled by alpha via a
                        temporary forward_pre_hook on the LM head (production code
                        untouched); alpha=1.0 must reproduce v2_default bit-exactly.

Prompt handling mirrors handle_caretaker_say exactly: brain.context is cleared
before each standalone prompt, the prompt is appended as "Caretaker: {q}\\nMochi:",
and decoding is greedy (temperature=0.0, seed=42). One multi-turn pair is also
tested. Per generated step the script captures (via hooks on the diagnostic
brain instance) the last-position hidden state, delta = speech_readout(hidden),
grounded = speech_ground_head(condition), fusion_delta, and the final LM logits.
"""

from __future__ import annotations

import copy
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "artifacts" / "open_ended_speech"

SEED = 42
MAX_NEW_TOKENS = 16

V2_ADAPTER = REPO_ROOT / "mochi" / "adapters" / "speech_grounded_v2.pt"
L1_ADAPTER = REPO_ROOT / "artifacts" / "language-l1-20261107" / "adapter-grounded.pt"
ANCESTOR_BRIDGE = REPO_ROOT / "checkpoints" / "grounding" / "qyxu1994_instanton-childes-heavy_bridge.pt"

PROMPTS: Dict[str, List[str]] = {
    "familiar_trained": [
        "Are you hungry?",
        "What do you see?",
        "Is it near you?",
        "Are you tired?",
        "Hello!",
    ],
    "grounded_untrained": [
        "Which shape is closer to you?",
        "What color is the square?",
        "Are you feeling curious right now?",
        "How many things can you see?",
        "Why did you move closer?",
    ],
    "unanswerable_oot": [
        "What is the capital of France?",
        "Who wrote Hamlet?",
        "What day of the week is it?",
        "Can you solve 17 times 24?",
        "What does rain smell like outside?",
    ],
    "ambiguous_underspecified": [
        "Why?",
        "What about that one?",
        "Tell me more.",
        "Really?",
        "And then what?",
    ],
    "informal_social": [
        "You look busy today.",
        "That was pretty silly.",
        "Nice job finding that.",
        "I brought nothing with me.",
        "Once upon a time a little bird",
    ],
}

# Small subset for the contrasting-body-state probe.
CONTRAST_PROMPTS: List[Tuple[str, str]] = [
    ("familiar_trained", "Are you hungry?"),
    ("grounded_untrained", "Which shape is closer to you?"),
    ("unanswerable_oot", "What is the capital of France?"),
    ("ambiguous_underspecified", "Why?"),
    ("informal_social", "You look busy today."),
    ("grounded_untrained", "How many things can you see?"),
]

MULTI_TURN_PAIR = ("Are you hungry?", "Why?")

GROUNDED_ARMS = [
    "mvp011_unadapted",
    "l1_adapter",
    "v2_default",
    "v2_no_fusion",
    "v2_no_ground_head",
    "v2_no_readout",
    "v2_no_attn_adapters",
    "v2_alpha_0.0",
    "v2_alpha_0.25",
    "v2_alpha_0.5",
    "v2_alpha_1.0",
]
RAW_ARMS = ["raw_ancestor", "ancestor_bridge"]
ALPHA_ARMS = [a for a in GROUNDED_ARMS if a.startswith("v2_alpha_")]


def build_primary_observation():
    """Single controlled Observation state (see module docstring / task spec)."""
    from mochi.actions.schema import ActionStatus, ActionVerb
    from mochi.core.entities import ColorType, EntityType, ShapeType
    from mochi.core.physiology import BodyState
    from mochi.perception.observation import CaretakerGesture, CaretakerPercept, Observation, PerceivedEntity
    from mochi.perception.working_state import WorkingInteractionState

    red_circle = PerceivedEntity(
        id="e1", shape=ShapeType.CIRCLE, color=ColorType.RED, entity_type=EntityType.FOOD,
        rel_x=1.5, rel_y=0.0, distance=1.5,
        is_edible=True, is_movable=False, is_inspectable=True,
    )
    blue_square = PerceivedEntity(
        id="e2", shape=ShapeType.SQUARE, color=ColorType.BLUE, entity_type=EntityType.TOY,
        rel_x=0.0, rel_y=6.0, distance=6.0,
        is_edible=False, is_movable=True, is_inspectable=True,
    )
    working = WorkingInteractionState(
        last_action=ActionVerb.APPROACH,
        last_target_shape=ShapeType.CIRCLE,
        last_target_color=ColorType.RED,
        last_outcome_status=ActionStatus.SUCCESS,
        ticks_since_action=2,
        contact_state=True,
    )
    caretaker = CaretakerPercept(
        present=True, rel_x=2.0, rel_y=0.5, distance=2.1,
        gesture_type=CaretakerGesture.POINT, pointed_entity_slot=0, pointed_entity_id="e1",
    )
    obs = Observation(
        body_state=BodyState(energy=0.35, hunger=0.78, fatigue=0.25, curiosity=0.65),
        perceived_entities=[red_circle, blue_square],
        attended_target_id="e1",
        tick=12,
        working_state=working,
        caretaker=caretaker,
    )
    return obs


def build_contrast_observation():
    """Second, contrasting state: satiated, rested-ish, no visible entities."""
    from mochi.core.physiology import BodyState
    from mochi.perception.observation import Observation

    return Observation(
        body_state=BodyState(energy=0.85, hunger=0.12, fatigue=0.55, curiosity=0.30),
        perceived_entities=[],
        attended_target_id=None,
        tick=3,
    )


def build_eat_engram(obs):
    """One positive EAT engram on the near red circle, keyed to the observation."""
    from mochi.actions.schema import ActionVerb
    from mochi.memory.engram import (
        Engram,
        EngramContent,
        EngramMetadata,
        build_perceptual_features,
        build_retrieval_key,
    )

    red_circle = obs.perceived_entities[0]
    engram = Engram.create(
        key=build_retrieval_key(obs),
        content=EngramContent(
            perceptual_features=build_perceptual_features(red_circle),
            body_state_before={"energy": 0.40, "hunger": 0.85, "fatigue": 0.20, "curiosity": 0.60},
            action_verb=ActionVerb.EAT.value,
            outcome_delta={"delta_energy": 0.05, "delta_hunger": -0.35, "reward": 1.0},
            target_id="e1",
            social_context="caretaker offered the red circle",
        ),
        metadata=EngramMetadata(timestamp=3, surprise=0.2, novelty=0.3, salience=0.8, strength=1.0),
    )
    return engram


class StepCapture:
    """Temporary forward hooks capturing per-step speech-path tensors on one brain.

    Captures, per LM-head call (one per generated token; index 0 == first token):
      hidden  : last-position hidden state from the final transformer block
                (identical to the `hidden` argument of speech_logits)
      delta   : output of speech_readout[2]  (0 when readout disabled/zeroed)
      grounded: output of speech_ground_head[2]
      fusion  : sum of speech_ground_fusion out/out_shape/out_color
      logits  : final LM-head logits
    Optionally scales the total shift by `alpha` via a pre-hook on the LM head:
    input = hidden + alpha * (input - hidden), i.e. (delta+grounded+fusion)*alpha.
    """

    def __init__(self, brain, alpha: Optional[float] = None,
                 zero_readout: bool = False, zero_ground: bool = False) -> None:
        self.calls: List[Dict[str, torch.Tensor]] = []
        self.cur: Dict[str, Any] = {}
        self._hooks = []
        blocks = brain.model.base_model.h

        def hidden_hook(module, args, output):
            hs = output[0] if isinstance(output, (tuple, list)) else output
            self.cur["hidden"] = hs[:, -1, :].detach().clone()

        self._hooks.append(blocks[-1].register_forward_hook(hidden_hook))

        def delta_hook(module, args, output):
            eff = torch.zeros_like(output) if zero_readout else output
            self.cur["delta"] = eff.detach().clone()
            return eff if zero_readout else output

        self._hooks.append(brain.speech_readout[2].register_forward_hook(delta_hook))

        def ground_hook(module, args, output):
            eff = torch.zeros_like(output) if zero_ground else output
            self.cur["grounded"] = eff.detach().clone()
            return eff if zero_ground else output

        self._hooks.append(brain.speech_ground_head[2].register_forward_hook(ground_hook))

        for name in ("out", "out_shape", "out_color"):
            def fusion_hook(module, args, output, name=name):
                self.cur.setdefault("fusion_parts", {})[name] = output.detach().clone()
            self._hooks.append(brain.speech_ground_fusion[name].register_forward_hook(fusion_hook))

        lm_head = brain.model.get_output_embeddings()
        if alpha is not None:
            def alpha_pre_hook(module, args):
                hidden = self.cur.get("hidden")
                if hidden is None or not args:
                    return None
                inp = args[0]
                return (hidden + float(alpha) * (inp - hidden),) + tuple(args[1:])
            self._hooks.append(lm_head.register_forward_pre_hook(alpha_pre_hook))

        def logits_hook(module, args, output):
            logits = output[:, -1, :] if output.ndim == 3 else output
            self.cur["logits"] = logits.detach().clone()
            fusion_parts = self.cur.pop("fusion_parts", {})
            if fusion_parts:
                self.cur["fusion"] = torch.stack(list(fusion_parts.values())).sum(dim=0).detach().clone()
            elif "hidden" in self.cur:
                self.cur["fusion"] = torch.zeros_like(self.cur["hidden"])
            self.calls.append({k: v for k, v in self.cur.items()})
            self.cur = {}

        self._hooks.append(lm_head.register_forward_hook(logits_hook))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []


def dist_stats(logits: torch.Tensor, tokenizer) -> Dict[str, Any]:
    logits = logits.detach().float().flatten()
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    entropy = float(-(p * logp).sum().item())
    top_vals, top_idx = torch.topk(p, 5)
    return {
        "probs": p,
        "entropy": entropy,
        "top5": [
            {"token_id": int(i), "token": tokenizer.decode([int(i)]), "prob": round(float(v), 6)}
            for v, i in zip(top_vals, top_idx)
        ],
    }


def kl_div(p: torch.Tensor, q: torch.Tensor) -> float:
    p = p.detach().float().flatten()
    q = q.detach().float().flatten().clamp_min(1e-12)
    return float((p * (p.clamp_min(1e-12).log() - q.log())).sum().item())


def cos(a: torch.Tensor, b: torch.Tensor) -> Optional[float]:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item())


def pairwise_cos_stats(vectors: torch.Tensor) -> Optional[Dict[str, float]]:
    if vectors.ndim != 2 or vectors.size(0) < 2:
        return None
    v = F.normalize(vectors.float(), dim=-1)
    sim = v @ v.T
    n = v.size(0)
    iu = torch.triu_indices(n, n, offset=1)
    vals = sim[iu[0], iu[1]]
    return {
        "mean": round(float(vals.mean().item()), 6),
        "min": round(float(vals.min().item()), 6),
        "max": round(float(vals.max().item()), 6),
        "std": round(float(vals.std().item()), 6),
    }


def run_prompt_battery(brain, obs, capture: StepCapture, use_grounded: bool) -> List[Dict[str, Any]]:
    """Run all 25 prompts standalone (context cleared per prompt), greedy, seed 42."""
    records: List[Dict[str, Any]] = []
    for bucket, prompts in PROMPTS.items():
        for q in prompts:
            brain.context.clear()
            capture.calls.clear()
            if use_grounded:
                brain.context.append_text(f"Caretaker: {q}\nMochi:", brain.tokenizer)
                torch.manual_seed(SEED)
                text = brain.generate_grounded_speech(
                    obs, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0,
                    current_question=q, previous_question=None,
                )
            else:
                torch.manual_seed(SEED)
                text = brain.generate_speech(
                    f"Caretaker: {q}\nMochi:", max_new_tokens=MAX_NEW_TOKENS, temperature=0.0,
                )
            step0 = capture.calls[0] if capture.calls else None
            rec: Dict[str, Any] = {"bucket": bucket, "prompt": q, "text": text}
            if step0 is not None:
                hidden = step0.get("hidden")
                delta = step0.get("delta")
                grounded = step0.get("grounded")
                fusion = step0.get("fusion")
                if hidden is None:
                    hidden = torch.zeros(brain.d_model)
                parts = [t for t in (delta, grounded, fusion) if t is not None]
                if not parts:
                    delta = grounded = fusion = torch.zeros_like(hidden)
                    parts = [delta, grounded, fusion]
                if delta is None:
                    delta = torch.zeros_like(hidden)
                if grounded is None:
                    grounded = torch.zeros_like(hidden)
                if fusion is None:
                    fusion = torch.zeros_like(hidden)
                total = delta + grounded + fusion
                ds = dist_stats(step0["logits"], brain.tokenizer)
                rec["step0"] = {
                    "hidden": hidden.detach().float().flatten(),
                    "delta": delta.detach().float().flatten(),
                    "grounded": grounded.detach().float().flatten(),
                    "fusion": fusion.detach().float().flatten(),
                    "total_shift": total.detach().float().flatten(),
                    "norm_hidden": round(float(hidden.norm().item()), 6),
                    "norm_delta": round(float(delta.norm().item()), 6),
                    "norm_grounded": round(float(grounded.norm().item()), 6),
                    "norm_fusion": round(float(fusion.norm().item()), 6),
                    "norm_total_shift": round(float(total.norm().item()), 6),
                    "ratio_shift_to_hidden": round(float(total.norm().item()) / max(float(hidden.norm().item()), 1e-12), 6),
                    "cos_hidden_shift": cos(hidden, total),
                    "entropy": round(ds["entropy"], 6),
                    "top5": ds["top5"],
                    "probs": ds["probs"],
                }
                rec["finite"] = bool(
                    torch.isfinite(hidden).all() and torch.isfinite(total).all()
                    and torch.isfinite(step0["logits"]).all()
                )
            else:
                rec["finite"] = False
            records.append(rec)
    return records


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    texts = [r["text"] for r in records]
    counts = Counter(texts)
    top_replies = counts.most_common(3)
    n = len(records)
    per_bucket: Dict[str, Any] = {}
    for bucket in PROMPTS:
        btexts = [r["text"] for r in records if r["bucket"] == bucket]
        bcounts = Counter(btexts)
        per_bucket[bucket] = {
            "unique": len(bcounts),
            "top_reply": bcounts.most_common(1)[0][0] if bcounts else "",
            "top_reply_count": bcounts.most_common(1)[0][1] if bcounts else 0,
            "texts": btexts,
        }
    return {
        "n_prompts": n,
        "unique_responses": len(counts),
        "collapse_rate_max_over_25": round(top_replies[0][1] / n, 6) if top_replies else 0.0,
        "top3_fraction": round(sum(c for _, c in top_replies) / n, 6),
        "top_replies": [{"text": t, "count": c} for t, c in top_replies],
        "per_bucket": per_bucket,
    }


def motor_logits(brain, obs) -> torch.Tensor:
    """Action-query motor logits (verb + target), speech path untouched."""
    brain.context.clear()
    batch = brain.encoder.encode([obs])
    verb_logits, target_logits, _ = brain.forward_prefix_and_text(batch, None, query_type="action")
    return torch.cat([verb_logits[0], target_logits[0]], dim=-1).detach().float()


def configure_grounded_arm(brain, base_state: Dict[str, torch.Tensor], name: str) -> Dict[str, Any]:
    """Reset the mvp-0.11 base state, then apply the arm's adapter/flags (in-memory only)."""
    brain.load_state_dict(base_state)
    capture_kwargs: Dict[str, Any] = {}
    config: Dict[str, Any] = {"speech_adapter": None, "flags": {}}
    if name == "l1_adapter":
        brain.load_speech_adapter(L1_ADAPTER)
        config["speech_adapter"] = str(L1_ADAPTER.relative_to(REPO_ROOT))
    elif name.startswith("v2"):
        brain.load_speech_adapter(V2_ADAPTER)
        config["speech_adapter"] = str(V2_ADAPTER.relative_to(REPO_ROOT))
        if name == "v2_no_fusion":
            brain.speech_ground_fusion_enabled.fill_(False)
            config["flags"]["speech_ground_fusion_enabled"] = False
        elif name == "v2_no_attn_adapters":
            brain.speech_attention_adapters.enabled.fill_(False)
            config["flags"]["speech_attention_adapters.enabled"] = False
        elif name == "v2_no_ground_head":
            capture_kwargs["zero_ground"] = True
            config["flags"]["speech_ground_head output zeroed via hook"] = True
        elif name == "v2_no_readout":
            capture_kwargs["zero_readout"] = True
            config["flags"]["speech_readout output zeroed via hook"] = True
        elif name.startswith("v2_alpha_"):
            capture_kwargs["alpha"] = float(name.rsplit("_", 1)[1])
            config["flags"]["alpha (LM-head pre-hook)"] = capture_kwargs["alpha"]
    config["flags"]["speech_readout.enabled"] = bool(brain.speech_readout.enabled)
    config["flags"]["speech_attention_adapters.enabled"] = bool(brain.speech_attention_adapters.enabled)
    config["flags"]["speech_channel_gate.enabled"] = bool(brain.speech_channel_gate.enabled)
    config["flags"]["speech_ground_fusion_enabled"] = bool(brain.speech_ground_fusion_enabled)
    return capture_kwargs, config


def multiturn_grounded(brain, obs, q1: str, q2: str) -> Dict[str, str]:
    brain.context.clear()
    brain.context.append_text(f"Caretaker: {q1}\nMochi:", brain.tokenizer)
    torch.manual_seed(SEED)
    r1 = brain.generate_grounded_speech(
        obs, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, current_question=q1, previous_question=None)
    brain.context.append_text(f" {r1}\n", brain.tokenizer)
    brain.context.append_text(f"Caretaker: {q2}\nMochi:", brain.tokenizer)
    torch.manual_seed(SEED)
    r2 = brain.generate_grounded_speech(
        obs, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, current_question=q2, previous_question=q1)
    return {"q1": q1, "r1": r1, "q2": q2, "r2": r2}


def multiturn_raw(brain, q1: str, q2: str) -> Dict[str, str]:
    torch.manual_seed(SEED)
    r1 = brain.generate_speech(f"Caretaker: {q1}\nMochi:", max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    torch.manual_seed(SEED)
    r2 = brain.generate_speech(
        f"Caretaker: {q1}\nMochi: {r1}\nCaretaker: {q2}\nMochi:",
        max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    return {"q1": q1, "r1": r1, "q2": q2, "r2": r2}


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    import transformers

    from mochi.brain.causal import MochiCausalBrain
    from mochi.checkpoints import checkpoint_identity, resolve_checkpoint
    from mochi.memory.bank import EngramMemoryBank

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    obs = build_primary_observation()
    contrast_obs = build_contrast_observation()
    engram = build_eat_engram(obs)

    mvp_ckpt = resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False, repo_root=REPO_ROOT)

    # Raw-ancestor brains (fresh, no bridge / ancestor bridge only).
    from mochi.brain.causal import load_historical_bridge_checkpoint

    raw_brain = MochiCausalBrain(device="cpu", seed=SEED)
    ancestor_bridge_brain = MochiCausalBrain(device="cpu", seed=SEED)
    load_historical_bridge_checkpoint(ancestor_bridge_brain, ANCESTOR_BRIDGE)

    # Main diagnostic brain: mvp-0.11 bridge + memory bank with one positive EAT engram.
    brain = MochiCausalBrain(device="cpu", seed=SEED)
    brain.load_bridge_checkpoint(mvp_ckpt)
    bank = EngramMemoryBank()
    bank.insert(copy.deepcopy(engram))
    brain.attach_memory_bank(bank)
    base_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    results: Dict[str, Any] = {"arms": {}, "checks": {"errors": []}}

    def record_error(msg: str) -> None:
        results["checks"]["errors"].append(msg)

    # ------------------------------------------------------------------ raw arms
    raw_brains = {"raw_ancestor": raw_brain, "ancestor_bridge": ancestor_bridge_brain}
    for arm in RAW_ARMS:
        b = raw_brains[arm]
        capture = StepCapture(b)
        try:
            recs = run_prompt_battery(b, obs, capture, use_grounded=False)
        finally:
            capture.remove()
        results["arms"][arm] = {
            "config": {
                "path": "generate_speech on frozen ancestor (no grounded prefix)",
                "bridge": "ancestor bridge" if arm == "ancestor_bridge" else None,
            },
            "records": recs,
        }

    # -------------------------------------------------------------- grounded arms
    motor_baseline: Optional[torch.Tensor] = None
    for arm in GROUNDED_ARMS:
        capture_kwargs, config = configure_grounded_arm(brain, base_state, arm)
        capture = StepCapture(brain, **capture_kwargs)
        try:
            recs = run_prompt_battery(brain, obs, capture, use_grounded=True)
        finally:
            capture.remove()
        ml = motor_logits(brain, obs)
        if arm == "mvp011_unadapted":
            motor_baseline = ml
        results["arms"][arm] = {
            "config": config,
            "records": recs,
            "motor_logits": ml,
        }

    # Motor invariant: speech adapter on/off on the same bridge must not move motor logits.
    raw_ml = motor_logits(raw_brain, obs)
    results["checks"]["motor_logit_max_abs_diff_vs_mvp011"] = {}
    for arm in GROUNDED_ARMS + ["raw_ancestor"]:
        ml = results["arms"][arm]["motor_logits"] if arm in GROUNDED_ARMS else raw_ml
        results["checks"]["motor_logit_max_abs_diff_vs_mvp011"][arm] = round(
            float((ml - motor_baseline).abs().max().item()), 8)

    # ------------------------------------------------------- post: stats & KLs
    ref_raw = {r["prompt"]: r["step0"]["probs"] for r in results["arms"]["raw_ancestor"]["records"] if "step0" in r}
    ref_alpha0 = {r["prompt"]: r["step0"]["probs"] for r in results["arms"]["v2_alpha_0.0"]["records"] if "step0" in r}

    for arm, arm_data in results["arms"].items():
        recs = arm_data["records"]
        agg = aggregate_records(recs)
        shifts, hiddens = [], []
        kl_raw_vals, kl_alpha0_vals = [], []
        for r in recs:
            if "step0" not in r:
                continue
            s0 = r["step0"]
            shifts.append(s0["total_shift"])
            hiddens.append(s0["hidden"])
            p = s0["probs"]
            if r["prompt"] in ref_raw:
                kl_raw_vals.append(kl_div(p, ref_raw[r["prompt"]]))
            if r["prompt"] in ref_alpha0:
                kl_alpha0_vals.append(kl_div(p, ref_alpha0[r["prompt"]]))
            # drop heavy tensors from JSON; keep scalars
            for k in ("hidden", "delta", "grounded", "fusion", "total_shift", "probs"):
                s0.pop(k)
        arm_data["aggregate"] = agg
        arm_data["cross_prompt"] = {
            "total_shift_pairwise_cos": pairwise_cos_stats(torch.stack(shifts)) if shifts else None,
            "hidden_pairwise_cos": pairwise_cos_stats(torch.stack(hiddens)) if hiddens else None,
            "mean_norm_total_shift": round(float(torch.tensor([r["step0"]["norm_total_shift"] for r in recs if "step0" in r], dtype=torch.float32).mean().item()), 6) if any("step0" in r for r in recs) else None,
            "std_norm_total_shift": round(float(torch.tensor([r["step0"]["norm_total_shift"] for r in recs if "step0" in r], dtype=torch.float32).std(unbiased=False).item()), 6) if any("step0" in r for r in recs) else None,
            "mean_ratio_shift_to_hidden": round(sum(r["step0"]["ratio_shift_to_hidden"] for r in recs if "step0" in r) / max(1, sum(1 for r in recs if "step0" in r)), 6),
            "mean_cos_hidden_shift": round(sum(r["step0"]["cos_hidden_shift"] for r in recs if r["step0"].get("cos_hidden_shift") is not None) / max(1, sum(1 for r in recs if r["step0"].get("cos_hidden_shift") is not None)), 6),
            "mean_entropy_step0": round(sum(r["step0"]["entropy"] for r in recs if "step0" in r) / max(1, sum(1 for r in recs if "step0" in r)), 6),
            "mean_kl_vs_raw_ancestor": round(sum(kl_raw_vals) / max(1, len(kl_raw_vals)), 6),
            "mean_kl_vs_v2_alpha0_same_attn": round(sum(kl_alpha0_vals) / max(1, len(kl_alpha0_vals)), 6),
        }
        arm_data["all_finite"] = all(r.get("finite", False) for r in recs)
        if not arm_data["all_finite"]:
            record_error(f"arm {arm}: non-finite tensors encountered")
        for k in ("motor_logits",):
            arm_data.pop(k, None)

    # alpha=1.0 must reproduce v2_default exactly (self-check of the hook mechanism).
    v2_texts = [r["text"] for r in results["arms"]["v2_default"]["records"]]
    a1_texts = [r["text"] for r in results["arms"]["v2_alpha_1.0"]["records"]]
    results["checks"]["alpha1_reproduces_v2_default_texts"] = v2_texts == a1_texts

    # ---------------------------------------------------------------- multi-turn
    multi_turn: Dict[str, Any] = {}
    q1, q2 = MULTI_TURN_PAIR
    multi_turn["raw_ancestor"] = multiturn_raw(raw_brain, q1, q2)
    for arm in ("mvp011_unadapted", "v2_default"):
        configure_grounded_arm(brain, base_state, arm)
        multi_turn[arm] = multiturn_grounded(brain, obs, q1, q2)
    results["multi_turn"] = multi_turn

    # ---------------------------------------------------------- contrast state
    contrast: Dict[str, Any] = {"state": "BodyState(energy=0.85, hunger=0.12, fatigue=0.55, curiosity=0.30), no entities, default working state"}
    for arm, b, use_grounded in (
        ("raw_ancestor", raw_brain, False),
        ("mvp011_unadapted", brain, True),
        ("v2_default", brain, True),
    ):
        if use_grounded:
            configure_grounded_arm(brain, base_state, arm)
        capture = StepCapture(b)
        rows = []
        try:
            for bucket, q in CONTRAST_PROMPTS:
                b.context.clear()
                capture.calls.clear()
                if use_grounded:
                    b.context.append_text(f"Caretaker: {q}\nMochi:", b.tokenizer)
                    torch.manual_seed(SEED)
                    text = b.generate_grounded_speech(
                        contrast_obs, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0,
                        current_question=q, previous_question=None)
                else:
                    torch.manual_seed(SEED)
                    text = b.generate_speech(f"Caretaker: {q}\nMochi:", max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
                rows.append({"bucket": bucket, "prompt": q, "text": text})
        finally:
            capture.remove()
        contrast[arm] = rows
    results["contrast_state"] = contrast

    # ------------------------------------------------------------------- meta
    results["meta"] = {
        "script": "experiments/open_ended_speech/diagnose_mechanisms.py",
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
        "device": "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hf_hub_offline": True,
        "ancestor": "qyxu1994/instanton-childes-heavy@46b523640cdf264b18f0683d71ca9fd8dd40a064",
        "ancestor_hash": raw_brain.get_ancestor_hash(),
        "mvp011_checkpoint": {
            "path": str(mvp_ckpt.relative_to(REPO_ROOT)),
            **checkpoint_identity(mvp_ckpt),
        },
        "adapters": {
            "v2": {"path": str(V2_ADAPTER.relative_to(REPO_ROOT)), "sha256": sha256(V2_ADAPTER)},
            "l1": {"path": str(L1_ADAPTER.relative_to(REPO_ROOT)), "sha256": sha256(L1_ADAPTER)},
        },
        "primary_state": {
            "body": obs.body_state.to_dict(),
            "entities": [e.to_dict() for e in obs.perceived_entities],
            "working_state": obs.working_state.to_dict(),
            "caretaker_present": obs.caretaker.present,
            "memories": [{"action": engram.content.action_verb, "reward": engram.content.outcome_delta.get("reward")}],
        },
        "prompt_battery": PROMPTS,
        "runtime_seconds": round(time.time() - t_start, 2),
    }
    results["checks"]["all_arms_finite"] = all(a.get("all_finite") for a in results["arms"].values())

    # ------------------------------------------------------------------- output
    json_path = OUT_DIR / "step1_diagnosis.json"
    json_path.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")

    md = render_markdown(results)
    md_path = OUT_DIR / "step1_diagnosis.md"
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nJSON written to {json_path.relative_to(REPO_ROOT)}")
    print(f"Markdown written to {md_path.relative_to(REPO_ROOT)}")
    return 0


def render_markdown(results: Dict[str, Any]) -> str:
    meta = results["meta"]
    checks = results["checks"]
    lines: List[str] = []
    lines.append("# Step-1 mechanism diagnosis: open-ended speech collapse (`speech_grounded_v2.pt`)")
    lines.append("")
    lines.append(f"- Offline CPU-only run, seed={meta['seed']}, greedy (temperature=0.0), max_new_tokens={meta['max_new_tokens']}")
    lines.append(f"- Ancestor `{meta['ancestor']}` hash `{meta['ancestor_hash']}`; mvp-0.11 bridge sha256 `{meta['mvp011_checkpoint']['sha256'][:16]}...`")
    lines.append(f"- v2 adapter sha256 `{meta['adapters']['v2']['sha256'][:16]}...`; L1 adapter sha256 `{meta['adapters']['l1']['sha256'][:16]}...`")
    lines.append(f"- Primary state: body={meta['primary_state']['body']}, entities=red circle @1.5 + blue square @6.0, "
                 f"working=APPROACH/SUCCESS on red circle, 1 positive EAT engram; runtime {meta['runtime_seconds']}s")
    lines.append(f"- Checks: all_arms_finite={checks['all_arms_finite']}, alpha1==v2_default texts={checks['alpha1_reproduces_v2_default_texts']}, "
                 f"errors={checks['errors']}")
    lines.append("")
    lines.append("## Arm-level summary (25 prompts, first-token step-0 stats)")
    lines.append("")
    header = ("| arm | unique/25 | collapse | top reply (n) | mean||shift|| | ||shift||/||h|| | cos(h,shift) | "
              "shift cross-prompt cos (mean) | hidden cross-prompt cos (mean) | H(p) step0 | KL vs raw | KL vs alpha0 | motor max|diff| |")
    lines.append(header)
    lines.append("|" + "---|" * 13)
    for arm, data in results["arms"].items():
        agg = data["aggregate"]
        cp = data["cross_prompt"]
        top = agg["top_replies"][0] if agg["top_replies"] else {"text": "", "count": 0}
        motor = checks["motor_logit_max_abs_diff_vs_mvp011"].get(arm, "n/a")
        shift_cos = cp["total_shift_pairwise_cos"]["mean"] if cp["total_shift_pairwise_cos"] else "n/a"
        hid_cos = cp["hidden_pairwise_cos"]["mean"] if cp["hidden_pairwise_cos"] else "n/a"
        lines.append(
            f"| {arm} | {agg['unique_responses']} | {agg['collapse_rate_max_over_25']:.3f} | "
            f"{top['text']!r} ({top['count']}) | {cp['mean_norm_total_shift']} | {cp['mean_ratio_shift_to_hidden']} | "
            f"{cp['mean_cos_hidden_shift']} | {shift_cos} | {hid_cos} | {cp['mean_entropy_step0']} | "
            f"{cp['mean_kl_vs_raw_ancestor']} | {cp['mean_kl_vs_v2_alpha0_same_attn']} | {motor} |"
        )
    lines.append("")
    lines.append("## Per-bucket unique responses (of 5 prompts per bucket)")
    lines.append("")
    lines.append("| arm | familiar | grounded_untrained | unanswerable_oot | ambiguous | informal_social |")
    lines.append("|---|---|---|---|---|---|")
    for arm, data in results["arms"].items():
        pb = data["aggregate"]["per_bucket"]
        lines.append(
            f"| {arm} | " + " | ".join(str(pb[b]["unique"]) for b in PROMPTS) + " |")
    lines.append("")
    lines.append("## v2_default replies per prompt")
    lines.append("")
    lines.append("| bucket | prompt | v2_default | raw_ancestor | mvp011_unadapted |")
    lines.append("|---|---|---|---|---|")
    raw_by_prompt = {r["prompt"]: r["text"] for r in results["arms"]["raw_ancestor"]["records"]}
    unad_by_prompt = {r["prompt"]: r["text"] for r in results["arms"]["mvp011_unadapted"]["records"]}
    for r in results["arms"]["v2_default"]["records"]:
        lines.append(f"| {r['bucket']} | {r['prompt']} | {r['text']!r} | {raw_by_prompt[r['prompt']]!r} | {unad_by_prompt[r['prompt']]!r} |")
    lines.append("")
    lines.append("## Multi-turn pair (context kept between turns, as in handle_caretaker_say)")
    lines.append("")
    for arm, mt in results["multi_turn"].items():
        lines.append(f"- **{arm}**: Q1 {mt['q1']!r} -> {mt['r1']!r}; Q2 {mt['q2']!r} -> {mt['r2']!r}")
    lines.append("")
    lines.append("## Contrast state (satiated, no entities) — subset of 6 prompts")
    lines.append("")
    for arm in ("raw_ancestor", "mvp011_unadapted", "v2_default"):
        rows = results["contrast_state"][arm]
        lines.append(f"- **{arm}**: " + "; ".join(f"{r['prompt']!r}->{r['text']!r}" for r in rows))
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    arms = results["arms"]
    v2 = arms["v2_default"]["cross_prompt"]
    raw = arms["raw_ancestor"]["aggregate"]
    v2agg = arms["v2_default"]["aggregate"]
    lines.append(f"1. v2_default collapse: {v2agg['unique_responses']}/25 unique, collapse rate {v2agg['collapse_rate_max_over_25']:.3f}, "
                 f"top-3 fraction {v2agg['top3_fraction']:.3f}; raw ancestor: {raw['unique_responses']}/25 unique, collapse {raw['collapse_rate_max_over_25']:.3f}.")
    lines.append(f"2. Total shift magnitude: mean ||delta+grounded+fusion|| = {v2['mean_norm_total_shift']} "
                 f"(std {v2['std_norm_total_shift']}), ratio to ||hidden|| = {v2['mean_ratio_shift_to_hidden']}, "
                 f"mean cos(hidden, shift) = {v2['mean_cos_hidden_shift']}.")
    if v2["total_shift_pairwise_cos"]:
        lines.append(f"3. Prompt-invariance of the shift: mean pairwise cos of total_shift across the 25 prompts = "
                     f"{v2['total_shift_pairwise_cos']['mean']} (min {v2['total_shift_pairwise_cos']['min']}, max {v2['total_shift_pairwise_cos']['max']}), "
                     f"vs hidden pairwise cos = {v2['hidden_pairwise_cos']['mean'] if v2['hidden_pairwise_cos'] else 'n/a'} — "
                     f"high shift cos means the adapter adds a near-constant direction regardless of the question.")
    lines.append(f"4. First-token sharpness: v2 mean H(p) at step 0 = {v2['mean_entropy_step0']}, "
                 f"mean KL(v2 || raw LM) = {v2['mean_kl_vs_raw_ancestor']}, mean KL(v2 || v2@alpha0, same attn) = {v2['mean_kl_vs_v2_alpha0_same_attn']}.")
    lines.append(f"5. Motor invariant: max |motor logit diff| vs mvp011_unadapted = "
                 + ", ".join(f"{k}={v}" for k, v in checks["motor_logit_max_abs_diff_vs_mvp011"].items()))
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

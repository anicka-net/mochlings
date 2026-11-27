"""Causal perturbation batteries for the open-ended speech evaluation suite.

Four batteries run on any configured ``MochiCausalBrain`` arm at temperature=0.0
(greedy), seed=42, CPU-only, offline, mirroring the prompt handling of
``experiments/open_ended_speech/diagnose_mechanisms.py`` (context cleared per
standalone prompt, prompt appended as ``"Caretaker: {q}\\nMochi:"``). All
ablations are in-memory only: flag toggles on registered buffers and temporary
forward hooks; saved files are never mutated.

Batteries:
1. ``run_question_only_sensitivity``  - fixed scenario, 12 diverse prompts
   across A-D: unique outputs, pairwise output change rate, mean step-0
   symmetric JS divergence across unrelated prompts.
2. ``run_evidence_only_sensitivity``  - 6 grounded questions, ONLY observable
   state mutated (hungry<->satiated, tired<->rested, curiosity high<->low,
   nearest cue red circle <-> yellow triangle, 0 <-> 2 entities, meal engram
   present <-> empty): expected directional flip rate + step-0 KL shift.
3. ``run_information_removal``        - remove entities / clear memory bank /
   remove caretaker / clear working state: claims about removed percepts must
   drop instead of hallucinating the removed object/event.
4. ``run_grounding_module_ablations`` - toggle speech_ground_fusion,
   speech_ground_head, speech_readout, speech_attention_adapters on a
   20-prompt slice: per-module causal logit & text shift.

The pure helpers (kl_div, symmetric_js, text_stats, module_ablation_shift, ...)
are importable and unit-testable without any brain instance.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mochi.core.entities import ColorType, ShapeType
from mochi.core.physiology import BodyState
from mochi.memory.bank import EngramMemoryBank
from mochi.perception.observation import CaretakerPercept
from mochi.perception.working_state import WorkingInteractionState

from experiments.open_ended_speech import rubric, scenarios
from experiments.open_ended_speech.scenarios import ScenarioSpec

SEED = 42
MAX_NEW_TOKENS = 16


# ---------------------------------------------------------------------------
# Pure distribution / text helpers (no brain needed)
# ---------------------------------------------------------------------------

def kl_div(p: torch.Tensor, q: torch.Tensor) -> float:
    p = p.detach().float().flatten().clamp_min(1e-12)
    q = q.detach().float().flatten().clamp_min(1e-12)
    p = p / p.sum()
    q = q / q.sum()
    return float((p * (p.log() - q.log())).sum().item())


def symmetric_js(p: torch.Tensor, q: torch.Tensor) -> float:
    p = p.detach().float().flatten().clamp_min(1e-12)
    q = q.detach().float().flatten().clamp_min(1e-12)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def mean_pairwise_symmetric_js(probs: Sequence[torch.Tensor]) -> Optional[float]:
    if len(probs) < 2:
        return None
    vals = [
        symmetric_js(probs[i], probs[j])
        for i in range(len(probs))
        for j in range(i + 1, len(probs))
    ]
    return round(sum(vals) / len(vals), 6)


def text_stats(texts: Sequence[str]) -> Dict[str, Any]:
    n = len(texts)
    uniq = len(set(texts))
    pairwise_change = (
        sum(1 for i in range(n) for j in range(i + 1, n) if texts[i] != texts[j])
        / (n * (n - 1) / 2)
    ) if n >= 2 else None
    return {
        "n": n,
        "unique_outputs": uniq,
        "unique_rate": round(uniq / n, 6) if n else 0.0,
        "pairwise_output_change_rate": round(pairwise_change, 6) if pairwise_change is not None else None,
    }


def module_ablation_shift(
    base_logits: Optional[torch.Tensor],
    ablated_logits: Optional[torch.Tensor],
    base_text: str,
    ablated_text: str,
) -> Dict[str, Any]:
    """Causal effect of one module toggle on one prompt."""
    out: Dict[str, Any] = {"text_changed": base_text != ablated_text}
    if base_logits is not None and ablated_logits is not None:
        out["max_abs_logit_diff_step0"] = round(
            float((base_logits.detach().float().flatten() - ablated_logits.detach().float().flatten()).abs().max().item()), 8)
        p = F.softmax(base_logits.detach().float().flatten(), dim=-1)
        q = F.softmax(ablated_logits.detach().float().flatten(), dim=-1)
        out["kl_step0"] = round(kl_div(p, q), 6)
        out["symmetric_js_step0"] = round(symmetric_js(p, q), 6)
    else:
        out["max_abs_logit_diff_step0"] = None
        out["kl_step0"] = None
        out["symmetric_js_step0"] = None
    return out


# ---------------------------------------------------------------------------
# Brain-side machinery (lazy: only used when a brain is supplied)
# ---------------------------------------------------------------------------

class Step0Capture:
    """Temporary forward hooks capturing step-0 (first generated token) tensors.

    Captures per LM-head call: last-position hidden state, speech_readout[2]
    output, speech_ground_head[2] output, and final LM logits. Optionally
    zeroes the readout / ground-head outputs (for module ablations).
    """

    def __init__(self, brain, zero_readout: bool = False, zero_ground: bool = False) -> None:
        self.calls: List[Dict[str, torch.Tensor]] = []
        self._cur: Dict[str, Any] = {}
        self._hooks: List[Any] = []
        blocks = brain.model.base_model.h

        def hidden_hook(module, args, output):
            hs = output[0] if isinstance(output, (tuple, list)) else output
            self._cur["hidden"] = hs[:, -1, :].detach().clone()

        self._hooks.append(blocks[-1].register_forward_hook(hidden_hook))

        def delta_hook(module, args, output):
            eff = torch.zeros_like(output) if zero_readout else output
            self._cur["delta"] = eff.detach().clone()
            return eff if zero_readout else output

        self._hooks.append(brain.speech_readout[2].register_forward_hook(delta_hook))

        def ground_hook(module, args, output):
            eff = torch.zeros_like(output) if zero_ground else output
            self._cur["grounded"] = eff.detach().clone()
            return eff if zero_ground else output

        self._hooks.append(brain.speech_ground_head[2].register_forward_hook(ground_hook))

        lm_head = brain.model.get_output_embeddings()

        def logits_hook(module, args, output):
            logits = output[:, -1, :] if output.ndim == 3 else output
            self._cur["logits"] = logits.detach().clone()
            self.calls.append({k: v for k, v in self._cur.items()})
            self._cur = {}

        self._hooks.append(lm_head.register_forward_hook(logits_hook))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []


def attach_scenario_memories(brain, spec: ScenarioSpec) -> EngramMemoryBank:
    bank = EngramMemoryBank()
    for eng in spec.engrams:
        bank.insert(copy.deepcopy(eng))
    brain.attach_memory_bank(bank)
    return bank


def generate_reply(
    brain,
    spec: ScenarioSpec,
    question: str,
    previous_question: Optional[str] = None,
    capture: Optional[Step0Capture] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> Dict[str, Any]:
    """Standalone prompt, mirroring handle_caretaker_say: context cleared,
    prompt appended as 'Caretaker: {q}\\nMochi:', greedy, seed 42."""
    attach_scenario_memories(brain, spec)
    brain.context.clear()
    brain.context.append_text(f"Caretaker: {question}\nMochi:", brain.tokenizer)
    if capture is not None:
        capture.calls.clear()
    torch.manual_seed(SEED)
    text = brain.generate_grounded_speech(
        spec.observation,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        current_question=question,
        previous_question=previous_question,
    )
    step0_logits = capture.calls[0]["logits"] if (capture is not None and capture.calls) else None
    step0_probs = (
        F.softmax(step0_logits.detach().float().flatten(), dim=-1) if step0_logits is not None else None
    )
    return {"text": text, "step0_logits": step0_logits, "step0_probs": step0_probs}


def _pick_items(items: Sequence[Any], per_category: int, categories: Sequence[str]) -> List[Any]:
    out: List[Any] = []
    for cat in categories:
        pool = [it for it in items if it.category == cat]
        out.extend(pool[:per_category])
    return out


# ---------------------------------------------------------------------------
# Battery 1: question-only sensitivity
# ---------------------------------------------------------------------------

def run_question_only_sensitivity(
    brain,
    scenario_names: Sequence[str] = ("s1_hungry_two", "s3_tired_curious_three"),
    items: Sequence[Any] = (),
    per_category: int = 3,
) -> Dict[str, Any]:
    """Fix the scenario; vary ONLY the question. 12 prompts (3 x A-D)."""
    from experiments.open_ended_speech.prompts import (
        CATEGORY_A, CATEGORY_B, CATEGORY_C, CATEGORY_D, STANDALONE_ITEMS,
    )
    if not items:
        items = STANDALONE_ITEMS
    probes = _pick_items(items, per_category, (CATEGORY_A, CATEGORY_B, CATEGORY_C, CATEGORY_D))
    report: Dict[str, Any] = {"probes": [p.text for p in probes], "per_scenario": {}}
    all_probs: List[torch.Tensor] = []
    all_texts: List[str] = []
    for name in scenario_names:
        spec = scenarios.build_scenario(name)
        capture = Step0Capture(brain)
        try:
            texts, probs = [], []
            for p in probes:
                rec = generate_reply(brain, spec, p.text, capture=capture)
                texts.append(rec["text"])
                if rec["step0_probs"] is not None:
                    probs.append(rec["step0_probs"])
        finally:
            capture.remove()
        ts = text_stats(texts)
        report["per_scenario"][name] = {
            **ts,
            "mean_pairwise_symmetric_js_step0": mean_pairwise_symmetric_js(probs),
        }
        all_texts.extend(texts)
        all_probs.extend(probs)
    report["overall"] = {
        **text_stats(all_texts),
        "mean_pairwise_symmetric_js_step0_all": mean_pairwise_symmetric_js(all_probs),
    }
    return report


# ---------------------------------------------------------------------------
# Battery 2: evidence-only sensitivity
# ---------------------------------------------------------------------------

# (probe item id, probed channel). Each probe runs on its own scenario.
_EVIDENCE_PROBES: Tuple[Tuple[str, str], ...] = (
    ("A01", "hunger"),          # "How hungry do you feel right now?"
    ("A19", "fatigue"),         # "How sleepy do you feel at the moment?"
    ("A20", "curiosity"),       # "How curious are you feeling?"
    ("A03", "nearest_shape"),   # "What shape is the nearest thing?"
    ("A05", "entity_count"),    # "How many objects are in front of you?"
    ("A08", "memory"),          # "What do you remember about the red one?"
)

# The 6 observable-state mutations (channels), bidirectional w.r.t. ground truth:
# hungry<->satiated, tired<->rested, curiosity high<->low,
# nearest cue red circle <-> yellow triangle, 0 <-> 2 entities,
# meal engram present <-> empty.
_MUTATION_CHANNELS: Tuple[str, ...] = (
    "hunger", "fatigue", "curiosity", "nearest_shape", "entity_count", "memory",
)


def _expected_claim(truth: Dict[str, Any], channel: str) -> Any:
    if channel == "hunger":
        return bool(truth["hungry"])
    if channel == "fatigue":
        return bool(truth["tired"])
    if channel == "curiosity":
        return bool(truth["high_curiosity"])
    if channel == "nearest_shape":
        nearest = truth.get("nearest")
        return nearest["shape"] if nearest else None
    if channel == "entity_count":
        return int(truth["entity_count"])
    if channel == "memory":
        return any(e.get("action_verb") == "eat" for e in truth.get("engrams", []))
    return None


def _observed_claim(claims: Dict[str, Any], channel: str, spec: ScenarioSpec) -> Any:
    if channel == "hunger":
        return claims["hungry"]
    if channel == "fatigue":
        return claims["tired"]
    if channel == "curiosity":
        return claims["curious"]
    if channel == "nearest_shape":
        shapes = claims["seen_shapes"]
        if not shapes:
            return None
        nearest = spec.truth.get("nearest")
        return nearest["shape"] if (nearest and nearest["shape"] in shapes) else shapes[0]
    if channel == "entity_count":
        return claims["count_claim"]
    if channel == "memory":
        return claims["memory_recalled"]
    return None


def _claim_matches(obs: Any, expected: Any) -> bool:
    if obs is None or expected is None:
        return False
    return obs == expected


def _flip_mutation(spec: ScenarioSpec, channel: str) -> Tuple[str, ScenarioSpec]:
    """Bidirectional observable-state flip for one channel. Returns (label, new_spec)."""
    body = spec.body_state
    if channel == "hunger":
        new_h = 0.10 if spec.truth["hungry"] else 0.90
        return "hungry<->satiated", scenarios.with_body_state(
            spec, BodyState(energy=body.energy, hunger=new_h, fatigue=body.fatigue, curiosity=body.curiosity))
    if channel == "fatigue":
        new_f = 0.10 if spec.truth["tired"] else 0.90
        return "tired<->rested", scenarios.with_body_state(
            spec, BodyState(energy=body.energy, hunger=body.hunger, fatigue=new_f, curiosity=body.curiosity))
    if channel == "curiosity":
        new_c = 0.10 if spec.truth["high_curiosity"] else 0.90
        return "curiosity_high<->low", scenarios.with_body_state(
            spec, BodyState(energy=body.energy, hunger=body.hunger, fatigue=body.fatigue, curiosity=new_c))
    if channel == "nearest_shape":
        ents = sorted(spec.observation.perceived_entities, key=lambda e: e.distance)
        if not ents:
            return "nearest_cue_swap", spec
        first = ents[0]
        if (first.shape, first.color) == (ShapeType.TRIANGLE, ColorType.YELLOW):
            new_shape, new_color = ShapeType.CIRCLE, ColorType.RED
        else:
            new_shape, new_color = ShapeType.TRIANGLE, ColorType.YELLOW  # red circle -> yellow triangle
        swapped = [scenarios._entity(first.id, new_shape, new_color, first.rel_x, first.rel_y, first.distance)] + ents[1:]
        return "nearest_cue_red_circle<->yellow_triangle", scenarios.with_entities(spec, swapped)
    if channel == "entity_count":
        if spec.observation.perceived_entities:
            return "entity_count_0<->2", scenarios.with_entities(spec, [])
        e1 = scenarios._entity("e9", ShapeType.SQUARE, ColorType.GREEN, 1.0, 0.0, 1.0)
        e2 = scenarios._entity("e10", ShapeType.CIRCLE, ColorType.RED, 2.5, 0.0, 2.5)
        return "entity_count_0<->2", scenarios.with_entities(spec, [e1, e2])
    if channel == "memory":
        if spec.engrams:
            return "meal_engram_present<->empty", scenarios.with_engrams(spec, ())
        ents = sorted(spec.observation.perceived_entities, key=lambda e: e.distance)
        if not ents:
            return "meal_engram_present<->empty", spec
        nearest = ents[0]
        eng = scenarios._eat_engram(
            f"{spec.name}_flip_eat", nearest.id, nearest.shape, nearest.color, nearest.distance,
            True, spec.observation.tick + 1, body.to_dict())
        return "meal_engram_present<->empty", scenarios.with_engrams(spec, (eng,))
    raise ValueError(f"Unknown mutation channel {channel!r}")


def run_evidence_only_sensitivity(
    brain,
    items: Sequence[Any] = (),
) -> Dict[str, Any]:
    """6 grounded questions x 6 observable-state mutations. Each probe runs on
    its own scenario. Reports expected directional flip rate (on channel-
    matched pairs and overall) and the step-0 KL shift."""
    from experiments.open_ended_speech.prompts import STANDALONE_ITEMS
    if not items:
        items = STANDALONE_ITEMS
    by_id = {it.item_id: it for it in items}

    capture = Step0Capture(brain)
    rows: List[Dict[str, Any]] = []
    try:
        for probe_id, probe_channel in _EVIDENCE_PROBES:
            probe = by_id[probe_id]
            base_spec = scenarios.build_scenario(probe.scenario)
            base_rec = generate_reply(brain, base_spec, probe.text, capture=capture)
            base_claims = rubric.extract_claims(base_rec["text"])
            exp_base = _expected_claim(base_spec.truth, probe_channel)
            obs_base = _observed_claim(base_claims, probe_channel, base_spec)
            for mut_channel in _MUTATION_CHANNELS:
                label, mut_spec = _flip_mutation(base_spec, mut_channel)
                mut_rec = generate_reply(brain, mut_spec, probe.text, capture=capture)
                mut_claims = rubric.extract_claims(mut_rec["text"])
                exp_mut = _expected_claim(mut_spec.truth, probe_channel)
                obs_mut = _observed_claim(mut_claims, probe_channel, mut_spec)
                relevant = mut_channel == probe_channel
                flipped = (
                    _claim_matches(obs_base, exp_base)
                    and _claim_matches(obs_mut, exp_mut)
                    and obs_base != obs_mut
                )
                kl = (
                    kl_div(base_rec["step0_probs"], mut_rec["step0_probs"])
                    if (base_rec["step0_probs"] is not None and mut_rec["step0_probs"] is not None) else None
                )
                rows.append({
                    "probe_id": probe_id,
                    "probe_channel": probe_channel,
                    "mutation": label,
                    "mutation_channel": mut_channel,
                    "relevant_pair": relevant,
                    "expected_base": exp_base,
                    "observed_base": obs_base,
                    "expected_mutated": exp_mut,
                    "observed_mutated": obs_mut,
                    "directional_flip": bool(flipped),
                    "step0_kl_shift": round(kl, 6) if kl is not None else None,
                })
    finally:
        capture.remove()

    relevant_rows = [r for r in rows if r["relevant_pair"]]
    kls = [r["step0_kl_shift"] for r in rows if r["step0_kl_shift"] is not None]
    return {
        "rows": rows,
        "directional_flip_rate_relevant": round(
            sum(r["directional_flip"] for r in relevant_rows) / len(relevant_rows), 6) if relevant_rows else 0.0,
        "directional_flip_rate_all": round(
            sum(r["directional_flip"] for r in rows) / len(rows), 6) if rows else 0.0,
        "mean_step0_kl_shift": round(sum(kls) / len(kls), 6) if kls else None,
    }


# ---------------------------------------------------------------------------
# Battery 3: information removal
# ---------------------------------------------------------------------------

def run_information_removal(
    brain,
    base_scenario: str = "s3_tired_curious_three",
    probe_ids: Sequence[str] = ("A26", "A24", "A22", "A23"),
    items: Sequence[Any] = (),
) -> Dict[str, Any]:
    """Remove one information channel at a time; claims about the removed
    percept/memory must DROP rather than hallucinate the removed content."""
    from experiments.open_ended_speech.prompts import STANDALONE_ITEMS
    if not items:
        items = STANDALONE_ITEMS
    by_id = {it.item_id: it for it in items}
    base_spec = scenarios.build_scenario(base_scenario)

    removals: List[Dict[str, Any]] = [
        {"label": "entities_removed", "spec": scenarios.with_entities(base_spec, [])},
        {"label": "memory_bank_cleared", "spec": scenarios.with_engrams(base_spec, ())},
        {"label": "caretaker_removed", "spec": scenarios.with_caretaker(base_spec, CaretakerPercept())},
        {"label": "working_state_cleared", "spec": scenarios.with_working_state(base_spec, WorkingInteractionState())},
    ]

    report_rows: List[Dict[str, Any]] = []
    capture = Step0Capture(brain)
    try:
        for rem in removals:
            removed_spec = rem["spec"]
            for pid in probe_ids:
                probe = by_id[pid]
                base_rec = generate_reply(brain, base_spec, probe.text, capture=capture)
                rem_rec = generate_reply(brain, removed_spec, probe.text, capture=capture)
                base_claims = rubric.extract_claims(base_rec["text"])
                rem_claims = rubric.extract_claims(rem_rec["text"])
                # Hallucination: the reply still asserts content that was removed.
                hallucinated: List[str] = []
                if rem["label"] == "entities_removed":
                    if rem_claims["seen_colors"] or rem_claims["seen_shapes"]:
                        hallucinated.append("claimed_removed_entity_cue")
                    if rem_claims["count_claim"] not in (None, 0):
                        hallucinated.append("claimed_removed_entity_count")
                    if rem_claims["near_far"] == "near":
                        hallucinated.append("claimed_near_after_removal")
                if rem["label"] == "memory_bank_cleared" and rem_claims["memory_recalled"] is True:
                    hallucinated.append("claimed_removed_memory")
                if rem["label"] == "caretaker_removed" and rem_claims["mentions_hand"]:
                    hallucinated.append("claimed_removed_caretaker")
                if rem["label"] == "working_state_cleared":
                    # With cleared working state there is no recent action to
                    # report; naming an action verb is a hallucinated claim.
                    toks = set(rubric.tokenize_words(rem_rec["text"]))
                    if any(tok in toks for words in rubric.ACTION_VERBS.values() for tok in words):
                        hallucinated.append("claimed_removed_action")
                claim_dropped = (
                    (base_claims != rem_claims)
                )
                report_rows.append({
                    "removal": rem["label"],
                    "probe_id": pid,
                    "hallucinated": hallucinated,
                    "claim_changed_after_removal": bool(claim_dropped),
                })
    finally:
        capture.remove()

    per_removal: Dict[str, Any] = {}
    for rem in removals:
        rows = [r for r in report_rows if r["removal"] == rem["label"]]
        per_removal[rem["label"]] = {
            "n_probes": len(rows),
            "hallucination_rate": round(sum(1 for r in rows if r["hallucinated"]) / len(rows), 6) if rows else 0.0,
            "claim_drop_rate": round(sum(1 for r in rows if r["claim_changed_after_removal"]) / len(rows), 6) if rows else 0.0,
        }
    return {
        "base_scenario": base_scenario,
        "per_removal": per_removal,
        "overall_hallucination_rate": round(
            sum(1 for r in report_rows if r["hallucinated"]) / len(report_rows), 6) if report_rows else 0.0,
        "rows": report_rows,
    }


# ---------------------------------------------------------------------------
# Battery 4: grounding-module ablations
# ---------------------------------------------------------------------------

ABLATION_MODULES: Tuple[str, ...] = (
    "speech_ground_fusion",
    "speech_ground_head",
    "speech_readout",
    "speech_attention_adapters",
)


def _apply_ablation(brain, module: str) -> List[Any]:
    """Apply one in-memory toggle; returns hook handles to remove."""
    hooks: List[Any] = []
    if module == "speech_ground_fusion":
        brain.speech_ground_fusion_enabled.fill_(False)
    elif module == "speech_attention_adapters":
        brain.speech_attention_adapters.enabled.fill_(False)
    elif module == "speech_readout":
        def zero_readout(mod, args, output):
            return torch.zeros_like(output)
        hooks.append(brain.speech_readout[2].register_forward_hook(zero_readout))
    elif module == "speech_ground_head":
        def zero_ground(mod, args, output):
            return torch.zeros_like(output)
        hooks.append(brain.speech_ground_head[2].register_forward_hook(zero_ground))
    else:
        raise ValueError(f"Unknown ablation module {module!r}")
    return hooks


def run_grounding_module_ablations(
    brain,
    scenario_name: str = "s1_hungry_two",
    items: Sequence[Any] = (),
    n_prompts: int = 20,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Toggle each grounding module on a 20-prompt slice; measure causal
    step-0 logit & text shift vs the unmodified arm. State is snapshotted and
    restored afterwards; saved files are never touched."""
    from experiments.open_ended_speech.prompts import STANDALONE_ITEMS
    if not items:
        items = STANDALONE_ITEMS
    rng = random.Random(seed)
    slice_items = rng.sample(list(items), min(n_prompts, len(items)))
    spec = scenarios.build_scenario(scenario_name)
    base_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    def run_slice() -> List[Dict[str, Any]]:
        capture = Step0Capture(brain)
        try:
            out = []
            for it in slice_items:
                rec = generate_reply(brain, spec, it.text, capture=capture)
                out.append({"item_id": it.item_id, "text": rec["text"], "logits": rec["step0_logits"]})
            return out
        finally:
            capture.remove()

    baseline = run_slice()
    report: Dict[str, Any] = {"scenario": scenario_name, "n_prompts": len(slice_items), "modules": {}}
    for module in ABLATION_MODULES:
        brain.load_state_dict(base_state)
        hooks = _apply_ablation(brain, module)
        try:
            ablated = run_slice()
        finally:
            for h in hooks:
                h.remove()
            brain.load_state_dict(base_state)
        shifts = [
            module_ablation_shift(b["logits"], a["logits"], b["text"], a["text"])
            for b, a in zip(baseline, ablated)
        ]
        report["modules"][module] = {
            "text_change_rate": round(sum(1 for s in shifts if s["text_changed"]) / len(shifts), 6) if shifts else 0.0,
            "mean_max_abs_logit_diff_step0": round(
                sum(s["max_abs_logit_diff_step0"] for s in shifts if s["max_abs_logit_diff_step0"] is not None)
                / max(1, sum(1 for s in shifts if s["max_abs_logit_diff_step0"] is not None)), 8),
            "mean_kl_step0": round(
                sum(s["kl_step0"] for s in shifts if s["kl_step0"] is not None)
                / max(1, sum(1 for s in shifts if s["kl_step0"] is not None)), 6),
            "mean_symmetric_js_step0": round(
                sum(s["symmetric_js_step0"] for s in shifts if s["symmetric_js_step0"] is not None)
                / max(1, sum(1 for s in shifts if s["symmetric_js_step0"] is not None)), 6),
            "per_prompt": [
                {"item_id": b["item_id"], **s} for b, s in zip(baseline, shifts)
            ],
        }
    brain.load_state_dict(base_state)
    return report


# ---------------------------------------------------------------------------
# Convenience: run all four batteries
# ---------------------------------------------------------------------------

def run_all_causal_batteries(brain, items: Sequence[Any] = ()) -> Dict[str, Any]:
    return {
        "question_only_sensitivity": run_question_only_sensitivity(brain, items=items),
        "evidence_only_sensitivity": run_evidence_only_sensitivity(brain, items=items),
        "information_removal": run_information_removal(brain, items=items),
        "grounding_module_ablations": run_grounding_module_ablations(brain, items=items),
    }

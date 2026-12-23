"""CPU-lightweight cue-invariant motor foraging adapter for Project Mochi.

Provides a zero-initialized residual overlay for ``MochiCausalBrain`` that resolves
global negative-memory interference and cue-specific target selection using strictly
unprivileged observable features (spatial geometry, body state, working interaction
matching, caretaker gesture alignment, and cue-relational episodic engrams).

Never reads privileged simulator fields (``EntityType``, ``is_edible``, ``nutrition``,
or ``entity_type``), and bounds target logit residuals to ``[-5, +5]`` so the
``+/-10`` pointer bias continues to break ties between identically appearing cues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mochi.actions.schema import ActionStatus, ActionVerb
from mochi.actions.validator import DEFAULT_CONTACT_THRESHOLD
from mochi.memory.engram import Engram
from mochi.perception.encoder import EncodedSensoryBatch
from mochi.perception.observation import CaretakerGesture, Observation

DEFAULT_REACH_DISTANCE = 1.0

MOTOR_ADAPTER_SCHEMA = "motor_foraging_v1"
MAX_MEMORY_SLOTS = 8
SLOT_REL_DIM = 31
GLOBAL_FEAT_DIM = 57
TARGET_LOGIT_BOUND = 5.0

_VERB_LIST = list(ActionVerb)
_EAT_VERB_OFFSET = _VERB_LIST.index(ActionVerb.EAT)
_PUSH_VERB_OFFSET = _VERB_LIST.index(ActionVerb.PUSH)


def _unwrap_engram(item: Any) -> Optional[Engram]:
    engram = item[0] if isinstance(item, tuple) else item
    if hasattr(engram, "content"):
        return engram
    return None


_EDIBILITY_CONCLUDED_STATUSES = {None, "", "success", "rejected_not_edible"}
_NON_MOVABLE_STATUSES = {"rejected_not_movable"}


def _encode_memory_vectors(
    memories: Optional[Sequence[Optional[Sequence[Any]]]],
    batch_size: int,
    max_memories: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode retrieved engrams into [B, K, 24] float vectors, [B, K] masks, and [B, K] edibility-evidence masks."""
    vecs = torch.zeros((batch_size, max_memories, 24), dtype=torch.float32, device=device)
    mask = torch.zeros((batch_size, max_memories), dtype=torch.bool, device=device)
    edibility_valid = torch.zeros((batch_size, max_memories), dtype=torch.bool, device=device)
    if not memories:
        return vecs, mask, edibility_valid
    for b_idx, mem_seq in enumerate(memories):
        if b_idx >= batch_size or not mem_seq:
            continue
        slot = 0
        for item in mem_seq:
            if slot >= max_memories:
                break
            engram = _unwrap_engram(item)
            if engram is None:
                continue
            vec = engram.content.to_vector()
            if vec.numel() >= 24:
                vecs[b_idx, slot] = vec[:24].to(device=device, dtype=torch.float32)
            else:
                vecs[b_idx, slot, : vec.numel()] = vec.to(device=device, dtype=torch.float32)
            mask[b_idx, slot] = True
            status = (engram.content.outcome_delta or {}).get("status")
            reward = float((engram.content.outcome_delta or {}).get("reward", 0.0))
            if status in _EDIBILITY_CONCLUDED_STATUSES or reward < 0.0:
                edibility_valid[b_idx, slot] = True
            slot += 1
    return vecs, mask, edibility_valid


def _encode_observation_context(
    batch: EncodedSensoryBatch,
    observations: Optional[Sequence[Observation]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract strictly observable working-cue and caretaker-point slot matches [B, S, 1]."""
    bsz, max_ent = batch.shape_ids.shape
    working_match = torch.zeros((bsz, max_ent, 1), dtype=torch.float32, device=device)
    caretaker_point = torch.zeros((bsz, max_ent, 1), dtype=torch.float32, device=device)
    if not observations:
        return working_match, caretaker_point

    for b_idx, obs in enumerate(observations):
        if b_idx >= bsz or obs is None:
            continue
        entities_by_id = {e.id: e for e in obs.perceived_entities}
        pointed_id: Optional[str] = None
        caretaker = getattr(obs, "caretaker", None)
        if caretaker is not None and caretaker.present and caretaker.gesture_type == CaretakerGesture.POINT:
            if caretaker.pointed_entity_id and caretaker.pointed_entity_id in entities_by_id:
                pointed_id = caretaker.pointed_entity_id
            else:
                sorted_entities = sorted(obs.perceived_entities, key=lambda e: e.distance)
                if 0 <= caretaker.pointed_entity_slot < len(sorted_entities):
                    pointed_id = sorted_entities[caretaker.pointed_entity_slot].id

        working = getattr(obs, "working_state", None)
        slots = batch.slot_to_entity_id[b_idx]
        for s_idx, eid in enumerate(slots[:max_ent]):
            if eid is None:
                continue
            ent = entities_by_id.get(eid)
            if ent is None:
                continue
            if working is not None and hasattr(working, "matches_target") and working.matches_target(ent):
                working_match[b_idx, s_idx, 0] = 1.0
            if pointed_id is not None and eid == pointed_id:
                caretaker_point[b_idx, s_idx, 0] = 1.0

    return working_match, caretaker_point


class MotorForagingAdapter(nn.Module):
    """Cue-invariant residual adapter over MochiCausalBrain verb and target logits."""

    def __init__(
        self,
        hidden_dim: int = 64,
        max_distance: float = 15.0,
        contact_threshold: float = DEFAULT_CONTACT_THRESHOLD,
        reach_distance: float = DEFAULT_REACH_DISTANCE,
        num_verbs: int = len(_VERB_LIST),
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_distance = float(max_distance)
        self.contact_threshold = float(contact_threshold)
        self.reach_distance = float(reach_distance)
        self.num_verbs = int(num_verbs)

        self._v6_indicator_mode = "off"
        self.register_buffer("enabled", torch.tensor(False, dtype=torch.bool))

        self.mem_outcome_proj = nn.Sequential(
            nn.Linear(9, 16),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_FEAT_DIM, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.slot_encoder = nn.Sequential(
            nn.Linear(SLOT_REL_DIM + GLOBAL_FEAT_DIM, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.target_head = nn.Linear(hidden_dim, 1)
        self.verb_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_verbs),
        )
        self.reset_residual_zero()

    def reset_residual_zero(self) -> None:
        """Zero-initialize final output heads so unloaded behavior matches baseline."""
        with torch.no_grad():
            self.target_head.weight.zero_()
            self.target_head.bias.zero_()
            final_verb = self.verb_head[-1]
            final_verb.weight.zero_()
            final_verb.bias.zero_()

    def _build_features(
        self,
        batch: EncodedSensoryBatch,
        memories: Optional[Sequence[Optional[Sequence[Any]]]],
        observations: Optional[Sequence[Observation]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = batch.body_vector.device
        bsz, max_ent = batch.shape_ids.shape
        entity_mask = batch.entity_mask.to(device=device)
        entity_mask_f = entity_mask.float()

        # Spatial observables (only relative dx, dy, dist)
        spatial = batch.spatial_features.to(device=device, dtype=torch.float32)
        dist = spatial[..., 2:3] * self.max_distance
        is_contact = (dist <= (self.contact_threshold + 1e-4)).float() * entity_mask_f.unsqueeze(-1)
        is_reach = (dist <= (self.reach_distance + 1e-4)).float() * entity_mask_f.unsqueeze(-1)
        prox = (1.0 / (1.0 + dist.clamp(min=0.0))) * entity_mask_f.unsqueeze(-1)

        # Observable working cue match & caretaker pointing alignment
        working_match, caretaker_point = _encode_observation_context(batch, observations, device)

        # Cue-invariant entity <-> memory relational matching (no absolute shape/color weights)
        shape_oh = F.one_hot(batch.shape_ids.to(device=device).clamp(0, 3), 4).float()
        color_oh = F.one_hot(batch.color_ids.to(device=device).clamp(0, 3), 4).float()

        mem_vecs, mem_mask, mem_edib_valid = _encode_memory_vectors(memories, bsz, MAX_MEMORY_SLOTS, device)
        mem_mask_f = mem_mask.float()
        mem_edib_f = (mem_mask & mem_edib_valid).float()
        mem_shape = mem_vecs[..., 0:4]
        mem_color = mem_vecs[..., 4:8]
        shape_match = torch.einsum("bsf,bkf->bsk", shape_oh, mem_shape)
        color_match = torch.einsum("bsf,bkf->bsk", color_oh, mem_color)
        exact_match = shape_match * color_match * mem_mask_f.unsqueeze(1) * entity_mask_f.unsqueeze(-1)

        mem_verb = mem_vecs[..., 15:21]
        mem_delta_energy = mem_vecs[..., 21]
        mem_delta_hunger = mem_vecs[..., 22]
        mem_reward = mem_vecs[..., 23]

        mem_is_eat = mem_verb[..., _EAT_VERB_OFFSET] > 0.5
        mem_pos_any = ((mem_reward > 0.1) | (mem_delta_hunger < -0.05)).float() * mem_mask_f
        mem_pos_eat = (mem_is_eat & ((mem_reward > 0.1) | (mem_delta_hunger < -0.05))).float() * mem_mask_f
        # Only concluded eat rejections or negative rewards count as inedibility evidence;
        # transient failures like rejected_unknown_target / too_far do not poison food cues.
        mem_neg_eat = (mem_is_eat & (mem_reward <= 0.0) & (mem_delta_hunger >= 0.0)).float() * mem_edib_f
        mem_neg_other = (
            (~mem_is_eat)
            & ((mem_reward < 0.0) | ((mem_delta_energy < 0.0) & (mem_delta_hunger >= 0.0) & (mem_reward <= 0.0)))
        ).float() * mem_mask_f

        def _agg_any(flag: torch.Tensor) -> torch.Tensor:
            vals = exact_match * flag.unsqueeze(1)
            return vals.max(dim=-1).values.unsqueeze(-1)

        exact_count = exact_match.sum(dim=-1, keepdim=True)
        exact_pos_eat_any = _agg_any(mem_pos_eat)
        exact_neg_eat_any = _agg_any(mem_neg_eat)
        exact_neg_other_any = _agg_any(mem_neg_other)
        exact_pos_any = _agg_any(mem_pos_any)
        exact_count_log = torch.log1p(exact_count)
        is_novel_cue = ((exact_count < 0.5) & entity_mask.unsqueeze(-1)).float()
        exact_reward_mean = (
            (exact_match * mem_reward.unsqueeze(1)).sum(dim=-1, keepdim=True) / (1.0 + exact_count)
        ).clamp(-2.0, 2.0)

        mem_tail_embed = self.mem_outcome_proj(mem_vecs[..., 15:24])  # [B, K, 16]
        exact_mem_embed = torch.einsum("bsk,bkd->bsd", exact_match, mem_tail_embed) / (1.0 + exact_count)

        slot_feats = torch.cat(
            [
                spatial * entity_mask_f.unsqueeze(-1),
                is_contact,
                is_reach,
                prox,
                working_match * entity_mask_f.unsqueeze(-1),
                caretaker_point * entity_mask_f.unsqueeze(-1),
                exact_pos_eat_any,
                exact_neg_eat_any,
                exact_neg_other_any,
                exact_count_log,
                is_novel_cue,
                exact_reward_mean,
                exact_pos_any,
                exact_mem_embed,
            ],
            dim=-1,
        )

        # Global organism + scene summary features
        caretaker_mask_f = batch.caretaker_mask.to(device=device, dtype=torch.float32)
        caretaker_vec = batch.caretaker_vector.to(device=device, dtype=torch.float32) * caretaker_mask_f
        has_any_contact = (is_contact.squeeze(-1).sum(dim=-1, keepdim=True) > 0.5).float()
        has_any_reach = (is_reach.squeeze(-1).sum(dim=-1, keepdim=True) > 0.5).float()
        has_any_memory = (mem_mask_f.sum(dim=-1, keepdim=True) > 0.5).float()
        has_any_neg = ((mem_neg_eat + mem_neg_other).sum(dim=-1, keepdim=True) > 0.5).float()
        has_contact_pos = (is_contact * exact_pos_eat_any).max(dim=1).values
        has_contact_novel = (is_contact * is_novel_cue).max(dim=1).values
        has_contact_harmful = (
            is_contact * (exact_neg_eat_any + exact_neg_other_any).clamp(max=1.0)
        ).max(dim=1).values
        has_reach_pos = (is_reach * exact_pos_eat_any).max(dim=1).values
        has_reach_novel = (is_reach * is_novel_cue).max(dim=1).values
        has_reach_edible_cand = (
            is_reach * (1.0 - exact_neg_eat_any) * entity_mask_f.unsqueeze(-1)
        ).max(dim=1).values
        has_visible_pos = exact_pos_eat_any.max(dim=1).values
        has_visible_novel = is_novel_cue.max(dim=1).values
        has_any_entities = (entity_mask_f.sum(dim=-1, keepdim=True) > 0.5).float()

        global_feats = torch.cat(
            [
                batch.body_vector.to(device=device, dtype=torch.float32),
                batch.working_vector.to(device=device, dtype=torch.float32),
                caretaker_vec,
                caretaker_mask_f,
                has_any_contact,
                has_any_reach,
                has_any_memory,
                has_any_neg,
                has_contact_pos,
                has_contact_novel,
                has_contact_harmful,
                has_reach_pos,
                has_reach_novel,
                has_reach_edible_cand,
                has_visible_pos,
                has_visible_novel,
                has_any_entities,
            ],
            dim=-1,
        )
        # V6 folds caretaker presence and gesture NONE into the remaining
        # mask/gesture weights at training time. Older adapters need both.
        if self._v6_indicator_mode != "off":
            global_feats[:, 25] = 0
            global_feats[:, 30] = 0
            if self._v6_indicator_mode == "active" and observations is not None:
                for i, obs in enumerate(observations[:global_feats.shape[0]]):
                    state = obs.working_state if obs is not None else None
                    if state is not None:
                        global_feats[i, 25] = state.last_action == ActionVerb.PUSH
                        global_feats[i, 30] = state.last_outcome_status == ActionStatus.REJECTED_NOT_MOVABLE
        return slot_feats, global_feats, entity_mask

    def forward(
        self,
        batch: EncodedSensoryBatch,
        memories: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        observations: Optional[Sequence[Observation]] = None,
        force_active: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute residual ``(delta_verb_logits, delta_target_logits)``."""
        device = batch.body_vector.device
        bsz, max_ent = batch.shape_ids.shape
        if not force_active and not bool(self.enabled.item()):
            return (
                torch.zeros((bsz, self.num_verbs), dtype=torch.float32, device=device),
                torch.zeros((bsz, 1 + max_ent), dtype=torch.float32, device=device),
            )

        slot_feats, global_feats, entity_mask = self._build_features(batch, memories, observations)
        glob_exp = global_feats.unsqueeze(1).expand(-1, max_ent, -1)
        h_slot = self.slot_encoder(torch.cat([slot_feats, glob_exp], dim=-1))
        mask_f = entity_mask.float().unsqueeze(-1)
        h_slot = h_slot * mask_f

        # Bounded target logit residual on entity slots (slot 0 = null remains 0)
        slot_target_delta = TARGET_LOGIT_BOUND * torch.tanh(self.target_head(h_slot).squeeze(-1)) * entity_mask.float()
        delta_target = F.pad(slot_target_delta, (1, 0), value=0.0)

        # Pool slot representations + global features for verb residual
        valid_counts = entity_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean = h_slot.sum(dim=1) / valid_counts
        h_for_max = h_slot.masked_fill(~entity_mask.unsqueeze(-1), -1e4)
        h_max = h_for_max.max(dim=1).values
        no_entities = ~entity_mask.any(dim=1, keepdim=True)
        h_max = h_max.masked_fill(no_entities, 0.0)
        h_glob = self.global_proj(global_feats)

        delta_verb = self.verb_head(torch.cat([h_glob, h_max, h_mean], dim=-1))
        return delta_verb, delta_target

    def save_checkpoint(self, path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        payload: Dict[str, Any] = {
            "schema": MOTOR_ADAPTER_SCHEMA,
            "hidden_dim": self.hidden_dim,
            "max_distance": self.max_distance,
            "contact_threshold": self.contact_threshold,
            "reach_distance": self.reach_distance,
            "num_verbs": self.num_verbs,
            "state_dict": cpu_state,
            "metadata": dict(metadata or {}),
        }
        if self._v6_indicator_mode != "off":
            payload["metadata"]["v6_indicator_mode"] = self._v6_indicator_mode
        torch.save(payload, out_path)

    def load_checkpoint(self, path: str | Path) -> Dict[str, Any]:
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Motor adapter checkpoint not found: {src}")
        payload = torch.load(src, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema") != MOTOR_ADAPTER_SCHEMA:
            raise ValueError(f"Invalid motor adapter schema in {src}")
        state = payload.get("state_dict")
        expected = self.state_dict()
        if not isinstance(state, dict) or set(state.keys()) != set(expected.keys()):
            raise ValueError(f"Incompatible motor adapter keys in {src}")
        for key, tensor in state.items():
            ref = expected[key]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != ref.shape
                or tensor.dtype != ref.dtype
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Incompatible motor adapter tensor {key} in {src}")
        metadata = dict(payload.get("metadata") or {})
        mode = metadata.get("v6_indicator_mode", "off")
        if mode not in ("off", "zero", "active"):
            raise ValueError(f"Unknown V6 indicator mode {mode!r} in {src}")
        self.load_state_dict(state)
        self._v6_indicator_mode = mode
        with torch.no_grad():
            self.enabled.fill_(True)
        return metadata

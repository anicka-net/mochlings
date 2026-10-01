"""Embodied tiny-Transformer brain controller for Project Mochi organisms."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.perception.encoder import EncodedSensoryBatch, SensoryEncoder
from mochi.perception.observation import Observation


class MochiTransformerBrain(nn.Module, BrainInterface):
    """Transformer controller consuming structured sensory slots and bodily state.

    Maps multi-slot perception and internal homeostatic variables directly
    to constrained action verbs and entity pointer selections.
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        max_entities: int = 8,
        dropout: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.max_entities = max_entities
        self.encoder = SensoryEncoder(max_entities=max_entities)

        if seed is not None:
            self.reset(seed)

        # Categorical Embeddings (4 shapes, 4 colors, 4 types)
        self.shape_embed = nn.Embedding(4, d_model // 4)
        self.color_embed = nn.Embedding(4, d_model // 4)
        self.type_embed = nn.Embedding(4, d_model // 4)
        self.spatial_proj = nn.Linear(6, d_model // 4)

        # Entity slot fusion
        self.slot_proj = nn.Linear(d_model, d_model)
        self.slot_norm = nn.LayerNorm(d_model)

        # Body drive token projection (energy, hunger, fatigue, curiosity) -> d_model
        self.body_proj = nn.Linear(4, d_model)
        self.body_norm = nn.LayerNorm(d_model)

        # Transformer Backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        # Action Verb Head (projects body token to verb logits)
        self.verb_list = list(ActionVerb)
        self.verb_head = nn.Linear(d_model, len(self.verb_list))

        # Target Pointer Head (computes pointer score for each entity slot + 1 for null target)
        self.target_slot_head = nn.Linear(d_model, 1)
        self.null_target_logit = nn.Parameter(torch.zeros(1))

        self.eval()

    def reset(self, seed: Optional[int] = None) -> None:
        """Seed random generators for deterministic reproducibility."""
        if seed is not None:
            torch.manual_seed(seed)

    def parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, batch: EncodedSensoryBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through Transformer.

        Args:
            batch: EncodedSensoryBatch containing padded slots and body state.

        Returns:
            Tuple of (verb_logits: [B, num_verbs], target_logits: [B, 1 + max_entities])
            where target_logits[:, 0] is the score for None (no target),
            and target_logits[:, 1:] are scores for entity slots 0..max_entities-1.
        """
        bsz = batch.body_vector.size(0)

        # 1. Embed entity slots: [B, max_ent, d_model]
        shape_emb = self.shape_embed(batch.shape_ids)
        color_emb = self.color_embed(batch.color_ids)
        type_emb = self.type_embed(batch.type_ids)
        spatial_emb = self.spatial_proj(batch.spatial_features)

        fused_slots = torch.cat([shape_emb, color_emb, type_emb, spatial_emb], dim=-1)
        entity_tokens = self.slot_norm(self.slot_proj(fused_slots))

        # 2. Embed body vector as the primary root/context token: [B, 1, d_model]
        body_token = self.body_norm(self.body_proj(batch.body_vector)).unsqueeze(1)

        # 3. Concatenate tokens: [B, 1 + max_ent, d_model]
        all_tokens = torch.cat([body_token, entity_tokens], dim=1)

        # 4. Construct attention key padding mask: [B, 1 + max_ent]
        # True means masked (ignored by PyTorch TransformerEncoder)
        body_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=all_tokens.device)
        # In batch.entity_mask, True means valid entity -> invert for PyTorch padding mask
        slots_mask = ~batch.entity_mask.to(all_tokens.device)
        padding_mask = torch.cat([body_mask, slots_mask], dim=1)

        # 5. Transformer self-attention
        transformed = self.transformer(all_tokens, src_key_padding_mask=padding_mask)

        # 6. Verb logits from body token (index 0)
        verb_logits = self.verb_head(transformed[:, 0, :])

        # 7. Target pointer logits over slots
        slot_tokens = transformed[:, 1:, :]  # [B, max_ent, d_model]
        slot_scores = self.target_slot_head(slot_tokens).squeeze(-1)  # [B, max_ent]

        # Mask non-existent entity slots with a large negative number
        slot_scores = slot_scores.masked_fill(~batch.entity_mask, -1e9)

        # Prepend null target logit: [B, 1 + max_ent]
        null_score = self.null_target_logit.expand(bsz, 1)
        target_logits = torch.cat([null_score, slot_scores], dim=1)

        return verb_logits, target_logits

    @torch.no_grad()
    def decide(self, observation: Observation) -> Action:
        """Select action deterministically given an observation frame."""
        batch = self.encoder.encode([observation])
        verb_logits, target_logits = self.forward(batch)

        # Greedily select top verb
        verb_idx = int(torch.argmax(verb_logits[0]).item())
        selected_verb = self.verb_list[verb_idx]

        # Greedily select target pointer
        target_idx = int(torch.argmax(target_logits[0]).item())

        selected_target_id: Optional[str] = None
        if target_idx > 0:
            slot_idx = target_idx - 1
            selected_target_id = batch.slot_to_entity_id[0][slot_idx]

        # Schema consistency: If action doesn't support target, keep None;
        # if action requires target and none selected, fall back to nearest visible entity
        if selected_verb == ActionVerb.WAIT:
            selected_target_id = None
        elif selected_target_id is None and observation.perceived_entities:
            # Point to nearest perceived entity if head predicted null but verb needs target
            if selected_verb in (ActionVerb.APPROACH, ActionVerb.EAT, ActionVerb.LOOK):
                selected_target_id = observation.perceived_entities[0].id

        return Action(verb=selected_verb, target_id=selected_target_id)

    def get_model_input_summary(self, observation: Observation) -> Dict[str, Any]:
        """Telemetry snapshot of model inputs."""
        batch = self.encoder.encode([observation])
        return {
            "num_slots_active": int(batch.entity_mask.sum().item()),
            "body_vector": batch.body_vector[0].tolist(),
            "active_entity_ids": [eid for eid in batch.slot_to_entity_id[0] if eid is not None],
        }

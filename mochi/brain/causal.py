"""Embodied causal language model brain adapter for Project Mochi organisms."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.brain.selection import OrganismActionSelector, SelectionTelemetry, compute_valid_action_mask
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, build_retrieval_key
from mochi.memory.projector import MemoryPrefixProjector
from mochi.perception.encoder import EncodedSensoryBatch, SensoryEncoder
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState


class RollingInteractionContext:
    """Bounded rolling text buffer for recent social communication and dialogue."""

    def __init__(self, max_tokens: int = 128) -> None:
        self.max_tokens = max_tokens
        self.token_ids: List[int] = []

    def append_tokens(self, tokens: List[int]) -> None:
        """Append token IDs and maintain bounded window."""
        self.token_ids.extend(tokens)
        if len(self.token_ids) > self.max_tokens:
            self.token_ids = self.token_ids[-self.max_tokens:]

    def append_text(self, text: str, tokenizer: Any) -> None:
        """Tokenize and append natural language text."""
        encoded = tokenizer.encode(text, add_special_tokens=False)
        self.append_tokens(encoded)

    def clear(self) -> None:
        """Reset context on episode start or memory purge."""
        self.token_ids.clear()

    def to_tensor(self, device: torch.device) -> Optional[torch.Tensor]:
        """Return token tensor [1, seq_len] if context is non-empty."""
        if not self.token_ids:
            return None
        return torch.tensor([self.token_ids], dtype=torch.long, device=device)

    def __len__(self) -> int:
        return len(self.token_ids)


class BodyPrefixProjector(nn.Module):
    """Projects 4D continuous body state into causal LM embedding space."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(4, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, body_vector: torch.Tensor) -> torch.Tensor:
        """Args: body_vector [B, 4]. Returns: [B, 1, d_model]."""
        return self.norm(self.proj(body_vector)).unsqueeze(1)


class WorkingPrefixProjector(nn.Module):
    """Projects 21D working interaction state into causal LM embedding space."""

    def __init__(self, d_model: int, working_dim: int = 21) -> None:
        super().__init__()
        self.proj = nn.Linear(working_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, working_vector: torch.Tensor) -> torch.Tensor:
        """Args: working_vector [B, 21]. Returns: [B, 1, d_model]."""
        return self.norm(self.proj(working_vector)).unsqueeze(1)


class CaretakerPrefixProjector(nn.Module):
    """Projects 18D caretaker percept vector into causal LM embedding space."""

    def __init__(self, d_model: int, caretaker_dim: int = 18) -> None:
        super().__init__()
        self.proj = nn.Linear(caretaker_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, caretaker_vector: torch.Tensor) -> torch.Tensor:
        """Args: caretaker_vector [B, 18]. Returns: [B, 1, d_model]."""
        return self.norm(self.proj(caretaker_vector)).unsqueeze(1)


class EntityPrefixProjector(nn.Module):
    """Projects non-privileged observable entity features into LM embedding space.

    In accordance with the perception boundary invariant, this projector
    receives strictly observable visual and geometric cues:
    - shape index
    - colour index
    - relative spatial displacement (rel_x, rel_y, distance)
    Never simulator semantic answer keys (food, edibility, nutrition).
    """

    def __init__(self, d_model: int, num_shapes: int = 4, num_colors: int = 4) -> None:
        super().__init__()
        d_shape = d_model // 4
        d_color = d_model // 4
        d_spatial = d_model - (d_shape + d_color)

        self.shape_embed = nn.Embedding(num_shapes, d_shape)
        self.color_embed = nn.Embedding(num_colors, d_color)
        self.spatial_proj = nn.Linear(3, d_spatial)

        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, shape_ids: torch.Tensor, color_ids: torch.Tensor, spatial_features: torch.Tensor
    ) -> torch.Tensor:
        """Args: shape_ids [B, N], color_ids [B, N], spatial_features [B, N, 3].
        Returns: [B, N, d_model].
        """
        shape_emb = self.shape_embed(shape_ids)
        color_emb = self.color_embed(color_ids)
        spatial_emb = self.spatial_proj(spatial_features)

        fused = torch.cat([shape_emb, color_emb, spatial_emb], dim=-1)
        return self.norm(self.out_proj(fused))


class MochiCausalBrain(nn.Module, BrainInterface):
    """Embodied causal language model brain adapter.

    Combines:
    1. Grounded sensory prefix embeddings ([BODY], [ENTITY_1], ..., [ENTITY_N]);
    2. Bounded interaction context (recent user and Mochling dialogue tokens);
    3. Action query token ([ACTION QUERY]);
    4. Constrained motor action and entity pointer heads.
    """

    DEFAULT_CHECKPOINT = "qyxu1994/instanton-childes-heavy"
    DEFAULT_ANCESTOR_REVISION = "46b523640cdf264b18f0683d71ca9fd8dd40a064"
    DEFAULT_ANCESTOR_HASH = "a46ef8a6c119f733"

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        ancestor_revision: Optional[str] = None,
        config: Optional[GPT2Config] = None,
        max_entities: int = 8,
        context_max_tokens: int = 128,
        memory_min_similarity: float = 0.60,
        device: str | torch.device = "cpu",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device)
        self.max_entities = max_entities
        self.encoder = SensoryEncoder(max_entities=max_entities)
        self.context = RollingInteractionContext(max_tokens=context_max_tokens)
        self._cached_ancestor_hash: Optional[str] = None
        self.supported_verbs: List[ActionVerb] = list(ActionVerb)
        self.has_speech_query: bool = True

        # 1. Initialize or load Hugging Face Causal LM
        if config is not None:
            # Custom / mock configuration (used for fast offline testing)
            self.model: GPT2LMHeadModel = GPT2LMHeadModel(config)
            self.tokenizer = None
            self.model_name = "custom-config"
            self.ancestor_revision = "custom"
        else:
            ckpt = model_name_or_path or self.DEFAULT_CHECKPOINT
            self.model_name = ckpt
            rev = ancestor_revision or (self.DEFAULT_ANCESTOR_REVISION if ckpt == self.DEFAULT_CHECKPOINT else None)
            self.ancestor_revision = rev
            # Fail loudly if the requested ancestral checkpoint cannot be
            # loaded. Silently substituting fresh random weights would make a
            # grounding/training run scientifically uninterpretable. Offline
            # tests should pass an explicit GPT2Config instead.
            self.model = AutoModelForCausalLM.from_pretrained(ckpt, revision=rev)
            self.tokenizer = AutoTokenizer.from_pretrained(ckpt, revision=rev)

        self.d_model = self.model.config.hidden_size

        # 2. Grounded Prefix Projectors
        self.body_projector = BodyPrefixProjector(d_model=self.d_model)
        self.entity_projector = EntityPrefixProjector(d_model=self.d_model)
        self.caretaker_projector = CaretakerPrefixProjector(d_model=self.d_model, caretaker_dim=18)
        self.working_projector = WorkingPrefixProjector(d_model=self.d_model, working_dim=21)
        self.memory_projector = MemoryPrefixProjector(d_model=self.d_model)
        self.memory_bank: Optional[EngramMemoryBank] = None
        self.max_retrieved_memories: int = 4
        self.memory_min_similarity = memory_min_similarity
        self.memory_enabled: bool = True
        self.last_memory_state: Optional[Dict[str, Any]] = None

        # 3. Dedicated Action Query and Speech Query embedding parameters
        self.action_query_embed = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.speech_query_embed = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)

        # 4. Action Heads and Organism Action Selector
        self.verb_list = list(ActionVerb)
        self.verb_head = nn.Linear(self.d_model, len(self.verb_list))
        self.action_selector = OrganismActionSelector(verb_list=self.verb_list, seed=seed)
        self.last_selection_telemetry: Optional[SelectionTelemetry] = None

        # Target pointer head (projects query state and scores against entity prefix states)
        self.target_query_proj = nn.Linear(self.d_model, self.d_model)
        self.target_entity_proj = nn.Linear(self.d_model, self.d_model)
        self.null_target_logit = nn.Parameter(torch.zeros(1))

        if seed is not None:
            self.reset(seed)

        self.to(self.device)
        self.eval()

    def attach_memory_bank(self, bank: EngramMemoryBank) -> None:
        """Attach an episodic memory bank to this brain."""
        self.memory_bank = bank

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal episodic state and context buffer."""
        if seed is not None:
            torch.manual_seed(seed)
            if hasattr(self, "action_selector"):
                self.action_selector.set_seed(seed)
        self.context.clear()
        self.last_memory_state = None
        self.last_selection_telemetry = None

    def parameter_count(self) -> int:
        """Return total parameter count."""
        return sum(p.numel() for p in self.parameters())

    def trainable_parameter_count(self) -> int:
        """Return total bridge parameter count, including the experimental speech query.

        This is a structural parameter count, not proof that every parameter received
        gradient from the current training objective.
        """
        bridge_modules = [
            self.body_projector,
            self.entity_projector,
            self.caretaker_projector,
            self.working_projector,
            self.memory_projector,
            self.verb_head,
            self.target_query_proj,
            self.target_entity_proj,
        ]
        count = sum(sum(p.numel() for p in m.parameters()) for m in bridge_modules)
        count += self.action_query_embed.numel() + self.speech_query_embed.numel() + self.null_target_logit.numel()
        return count

    def forward_prefix_and_text(
        self,
        batch: EncodedSensoryBatch,
        text_ids: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        memory_embeds: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        query_type: str = "action",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct multimodal prefix sequence and perform forward pass.

        Sequence layout:
            [BODY] [ENTITY 1 ... N] [CARETAKER] [WORKING_INTERACTION] [MEMORY 1 ... K] [TEXT ...] [ACTION / SPEECH QUERY]

        Returns:
            Tuple of (verb_logits [B, num_verbs], target_logits [B, 1 + max_entities], last_hidden_states).
        """
        bsz = batch.body_vector.size(0)

        # Move sensory inputs to device
        body_vec = batch.body_vector.to(self.device)
        shape_ids = batch.shape_ids.to(self.device)
        color_ids = batch.color_ids.to(self.device)
        spatial_features = batch.spatial_features.to(self.device)
        entity_mask = batch.entity_mask.to(self.device)

        # 1. Project non-linguistic body and entity prefixes
        body_prefix = self.body_projector(body_vec)                 # [B, 1, d_model]
        entity_prefix = self.entity_projector(                      # [B, max_ent, d_model]
            shape_ids, color_ids, spatial_features
        )

        # 2. Project caretaker prefix
        if hasattr(batch, "caretaker_vector") and batch.caretaker_vector is not None:
            caretaker_vec = batch.caretaker_vector.to(self.device)
            caretaker_mask = batch.caretaker_mask.to(self.device)
        else:
            caretaker_vec = torch.zeros((bsz, 18), dtype=torch.float32, device=self.device)
            caretaker_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=self.device)

        caretaker_prefix = self.caretaker_projector(caretaker_vec)  # [B, 1, d_model]
        # Preserve positional stability: if caretaker is absent, mask it out and zero it
        if not caretaker_mask.any():
            caretaker_prefix = torch.zeros_like(caretaker_prefix)

        # 3. Project working interaction state
        if hasattr(batch, "working_vector") and batch.working_vector is not None:
            working_vec = batch.working_vector.to(self.device)
        else:
            working_vec = torch.zeros((bsz, 21), dtype=torch.float32, device=self.device)
        working_prefix = self.working_projector(working_vec)        # [B, 1, d_model]

        # 4. Project or format retrieved episodic memory embeddings if present
        if memory_embeds is not None and memory_embeds.size(1) > 0:
            memory_embeds = memory_embeds.to(self.device)
            if memory_mask is None:
                memory_mask = torch.ones(
                    (bsz, memory_embeds.size(1)), dtype=torch.bool, device=self.device
                )
            else:
                memory_mask = memory_mask.to(self.device)
        else:
            # Always reserve a fixed block of memory positions. Without this,
            # toggling memory on/off shifts the absolute GPT-2 position of all
            # following text and ACTION_QUERY tokens, confounding memory
            # ablations with positional-embedding changes.
            memory_embeds = torch.zeros(
                (bsz, self.max_retrieved_memories, self.d_model),
                dtype=body_prefix.dtype,
                device=self.device,
            )
            memory_mask = torch.zeros(
                (bsz, self.max_retrieved_memories),
                dtype=torch.bool,
                device=self.device,
            )

        # 5. Embed text tokens if present
        wte = self.model.get_input_embeddings()
        if text_ids is not None and text_ids.numel() > 0:
            text_ids = text_ids.to(self.device)
            text_embeds = wte(text_ids)                             # [B, L_text, d_model]
            if text_mask is not None:
                text_mask = text_mask.to(self.device).bool()
            else:
                text_mask = torch.ones((bsz, text_ids.size(1)), dtype=torch.bool, device=self.device)
        else:
            text_embeds = torch.empty((bsz, 0, self.d_model), device=self.device)
            text_mask = torch.empty((bsz, 0), dtype=torch.bool, device=self.device)

        # 6. Query token at the sequence terminus (action query or speech query)
        if query_type == "speech":
            query_token = self.speech_query_embed.expand(bsz, 1, -1)   # [B, 1, d_model]
        else:
            query_token = self.action_query_embed.expand(bsz, 1, -1)   # [B, 1, d_model]

        # 7. Concatenate multimodal sequence: [BODY, ENTITIES..., CARETAKER, WORKING, MEMORY..., TEXT..., QUERY]
        full_inputs_embeds = torch.cat(
            [body_prefix, entity_prefix, caretaker_prefix, working_prefix, memory_embeds, text_embeds, query_token], dim=1
        )

        # 8. Attention mask: body=1, entity=entity_mask, caretaker=caretaker_mask, working=1, memory=memory_mask, text=text_mask, query=1
        body_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        working_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        query_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        full_mask = torch.cat(
            [body_mask, entity_mask, caretaker_mask, working_mask, memory_mask, text_mask, query_mask], dim=1
        ).long()

        # 7. Causal LM forward pass
        out = self.model(
            inputs_embeds=full_inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
        )
        last_hidden = out.hidden_states[-1]

        # 8. Extract action query representation from terminus
        query_state = last_hidden[:, -1, :]                         # [B, d_model]
        verb_logits = self.verb_head(query_state)                   # [B, num_verbs]

        # 9. Compute target pointer scores against entity prefix representations
        entity_states = last_hidden[:, 1:1 + self.max_entities, :]  # [B, max_ent, d_model]
        q_proj = self.target_query_proj(query_state).unsqueeze(1)    # [B, 1, d_model]
        k_proj = self.target_entity_proj(entity_states)             # [B, max_ent, d_model]

        # Scaled dot-product pointer score
        scale = (self.d_model ** 0.5)
        slot_scores = torch.sum(q_proj * k_proj, dim=-1) / scale     # [B, max_ent]
        slot_scores = slot_scores.masked_fill(~entity_mask, -1e9)

        # Prepend null target logit (index 0)
        null_score = self.null_target_logit.expand(bsz, 1)
        target_logits = torch.cat([null_score, slot_scores], dim=1)  # [B, 1 + max_ent]

        return verb_logits, target_logits, last_hidden

    @torch.no_grad()
    def decide(self, observation: Observation) -> Action:
        """Select action via multimodal causal sequence conditioned on perception and memory."""
        batch = self.encoder.encode([observation])
        text_ids = self.context.to_tensor(self.device)

        mem_embeds = None
        mem_mask = None
        if self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(
                q_key,
                top_k=self.max_retrieved_memories,
                min_similarity=self.memory_min_similarity,
                current_tick=observation.tick,
                reinforce=False,
            )
            self.last_memory_state = {
                "engrams_retrieved": [
                    {
                        "id": e.id,
                        "similarity": round(sim, 4),
                        "strength": round(e.metadata.strength, 3),
                        "action": e.content.action_verb,
                        "outcome": e.content.outcome_delta,
                    }
                    for e, sim in retrieved
                ],
                "memory_retrieval_similarity": round(retrieved[0][1], 4) if retrieved else 0.0,
                "memory_bank_size": len(self.memory_bank),
            }
            if retrieved:
                mem_list = [e for e, _ in retrieved]
                mem_embeds, mem_mask = self.memory_projector.project_engrams(
                    [mem_list], max_memories=self.max_retrieved_memories, device=self.device
                )
        else:
            self.last_memory_state = {
                "engrams_retrieved": [],
                "memory_retrieval_similarity": 0.0,
                "memory_bank_size": len(self.memory_bank) if self.memory_bank else 0,
            }

        verb_logits, target_logits, _ = self.forward_prefix_and_text(
            batch, text_ids, memory_embeds=mem_embeds, memory_mask=mem_mask
        )

        # Check if any retrieved memory indicates known harmful
        is_known_harmful = False
        if self.last_memory_state and self.last_memory_state.get("engrams_retrieved"):
            for m in self.last_memory_state["engrams_retrieved"]:
                out = m.get("outcome", {})
                if out.get("status") == "rejected_not_edible" or out.get("reward", 0.0) < 0:
                    is_known_harmful = True
                    break

        action, telemetry = self.action_selector.select_action(
            verb_logits=verb_logits,
            target_logits=target_logits,
            observation=observation,
            slot_to_entity_id=batch.slot_to_entity_id[0],
            is_known_harmful=is_known_harmful,
            supported_verbs=self.supported_verbs,
        )
        self.last_selection_telemetry = telemetry
        return action

    def get_last_selection_telemetry(self) -> Optional[Dict[str, Any]]:
        """Return audit telemetry from the most recent action selection."""
        if self.last_selection_telemetry is not None:
            return self.last_selection_telemetry.to_dict()
        return None

    @torch.no_grad()
    def get_action_probabilities(
        self,
        observation: Observation,
        explicit_memories: Optional[List[Any]] = None,
        force_disable_memory: bool = False,
        memory_mode: str = "full",
    ) -> Dict[str, Any]:
        """Compute action and target probability distributions for causal replay and ablation analysis.

        memory_mode options:
            - 'full': memory prefix fed to neural network AND external gating active.
            - 'none': memory prefix zeroed AND external gating inactive.
            - 'neural_only': memory prefix fed to neural network, external gating inactive.
            - 'gating_only': memory prefix zeroed, external gating active.
        """
        if force_disable_memory:
            memory_mode = "none"

        use_neural_mem = memory_mode in ("full", "neural_only")
        use_gating_mem = memory_mode in ("full", "gating_only")

        batch = self.encoder.encode([observation])
        text_ids = self.context.to_tensor(self.device)
        mem_embeds = None
        mem_mask = None

        if use_neural_mem:
            if explicit_memories is not None:
                if len(explicit_memories) > 0:
                    mem_embeds, mem_mask = self.memory_projector.project_engrams(
                        [explicit_memories], max_memories=self.max_retrieved_memories, device=self.device
                    )
            elif self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
                q_key = build_retrieval_key(observation)
                retrieved = self.memory_bank.retrieve(
                    q_key,
                    top_k=self.max_retrieved_memories,
                    min_similarity=self.memory_min_similarity,
                    current_tick=observation.tick,
                    reinforce=False,
                )
                if retrieved:
                    mem_list = [e for e, _ in retrieved]
                    mem_embeds, mem_mask = self.memory_projector.project_engrams(
                        [mem_list], max_memories=self.max_retrieved_memories, device=self.device
                    )

        verb_logits, target_logits, _ = self.forward_prefix_and_text(
            batch, text_ids, memory_embeds=mem_embeds, memory_mask=mem_mask
        )

        is_known_harmful = False
        if use_gating_mem:
            mems_to_check = explicit_memories
            if mems_to_check is None and self.memory_bank is not None and len(self.memory_bank) > 0:
                q_key = build_retrieval_key(observation)
                ret = self.memory_bank.retrieve(
                    q_key,
                    top_k=self.max_retrieved_memories,
                    min_similarity=self.memory_min_similarity,
                    current_tick=observation.tick,
                    reinforce=False,
                )
                mems_to_check = [e for e, _ in ret]
            if mems_to_check:
                for m in mems_to_check:
                    out = getattr(m.content, "outcome_delta", {}) if hasattr(m, "content") else (m.get("outcome", {}) if isinstance(m, dict) else {})
                    if out.get("status") == "rejected_not_edible" or out.get("reward", 0.0) < 0:
                        is_known_harmful = True
                        break

        verb_mask = compute_valid_action_mask(
            observation, self.verb_list, is_known_harmful=is_known_harmful, supported_verbs=self.supported_verbs
        )
        masked_v = verb_logits[0].detach().cpu().clone()
        masked_v[~verb_mask] = -1e9
        post_mask_probs = torch.softmax(masked_v, dim=0).cpu().numpy().tolist()

        verb_probs = torch.softmax(verb_logits[0], dim=0).cpu().numpy().tolist()
        target_probs = torch.softmax(target_logits[0], dim=0).cpu().numpy().tolist()

        slots = batch.slot_to_entity_id[0]
        selected_verb_idx = int(torch.argmax(masked_v).item())
        selected_slot_idx = int(torch.argmax(target_logits[0]).item())
        selected_target_id = None
        if selected_slot_idx > 0 and (selected_slot_idx - 1) < len(slots):
            selected_target_id = slots[selected_slot_idx - 1]

        return {
            "memory_mode": memory_mode,
            "is_known_harmful": is_known_harmful,
            "raw_verb_probabilities": {v.value: round(verb_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "verb_probabilities": {v.value: round(verb_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "valid_verb_mask": {v.value: bool(verb_mask[i].item()) for i, v in enumerate(self.verb_list)},
            "post_mask_verb_probabilities": {v.value: round(post_mask_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "target_probabilities": [round(p, 4) for p in target_probs],
            "selected_verb": self.verb_list[selected_verb_idx].value,
            "selected_slot": selected_slot_idx,
            "selected_target_id": selected_target_id,
        }

    @torch.no_grad()
    def generate_grounded_speech(
        self,
        observation: Observation,
        max_new_tokens: int = 16,
        temperature: float = 0.7,
        top_k: int = 40,
        explicit_memories: Optional[List[Any]] = None,
    ) -> str:
        """Generate experimental speech conditioned on the multimodal prefix.

        The ancestral LM and grounded sensory projectors condition this path, but as of
        MVP-0.10 there is no supervised next-token speech objective. Do not interpret
        generated utterances as a separately trained grounded speech policy.
        """
        if self.tokenizer is None:
            return ""

        batch = self.encoder.encode([observation])
        bsz = 1

        # 1. Project sensory prefix
        body_vec = batch.body_vector.to(self.device)
        shape_ids = batch.shape_ids.to(self.device)
        color_ids = batch.color_ids.to(self.device)
        spatial_features = batch.spatial_features.to(self.device)
        entity_mask = batch.entity_mask.to(self.device)

        body_prefix = self.body_projector(body_vec)
        entity_prefix = self.entity_projector(shape_ids, color_ids, spatial_features)

        if hasattr(batch, "caretaker_vector") and batch.caretaker_vector is not None:
            caretaker_vec = batch.caretaker_vector.to(self.device)
            caretaker_mask = batch.caretaker_mask.to(self.device)
        else:
            caretaker_vec = torch.zeros((bsz, 18), dtype=torch.float32, device=self.device)
            caretaker_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=self.device)
        caretaker_prefix = self.caretaker_projector(caretaker_vec)
        if not caretaker_mask.any():
            caretaker_prefix = torch.zeros_like(caretaker_prefix)

        if hasattr(batch, "working_vector") and batch.working_vector is not None:
            working_vec = batch.working_vector.to(self.device)
        else:
            working_vec = torch.zeros((bsz, 21), dtype=torch.float32, device=self.device)
        working_prefix = self.working_projector(working_vec)

        # 2. Episodic memories
        mem_embeds = None
        mem_mask = None
        if explicit_memories is not None and len(explicit_memories) > 0:
            mem_embeds, mem_mask = self.memory_projector.project_engrams(
                [explicit_memories], max_memories=self.max_retrieved_memories, device=self.device
            )
        elif self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(
                q_key, top_k=self.max_retrieved_memories, min_similarity=self.memory_min_similarity, current_tick=observation.tick, reinforce=False
            )
            if retrieved:
                mem_list = [e for e, _ in retrieved]
                mem_embeds, mem_mask = self.memory_projector.project_engrams(
                    [mem_list], max_memories=self.max_retrieved_memories, device=self.device
                )

        if mem_embeds is None:
            mem_embeds = torch.zeros(
                (bsz, self.max_retrieved_memories, self.d_model),
                dtype=body_prefix.dtype,
                device=self.device,
            )
            mem_mask = torch.zeros(
                (bsz, self.max_retrieved_memories),
                dtype=torch.bool,
                device=self.device,
            )

        # 3. Rolling context text tokens
        wte = self.model.get_input_embeddings()
        text_ids = self.context.to_tensor(self.device)
        if text_ids is not None and text_ids.numel() > 0:
            text_embeds = wte(text_ids)
            text_mask = torch.ones((bsz, text_ids.size(1)), dtype=torch.bool, device=self.device)
        else:
            text_embeds = torch.empty((bsz, 0, self.d_model), device=self.device)
            text_mask = torch.empty((bsz, 0), dtype=torch.bool, device=self.device)

        # 4. Speech query token
        speech_query = self.speech_query_embed.expand(bsz, 1, -1)
        query_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)

        body_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        working_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)

        inputs_embeds = torch.cat(
            [body_prefix, entity_prefix, caretaker_prefix, working_prefix, mem_embeds, text_embeds, speech_query], dim=1
        )
        attn_mask = torch.cat(
            [body_mask, entity_mask, caretaker_mask, working_mask, mem_mask, text_mask, query_mask], dim=1
        ).long()

        generated_tokens = []
        for _ in range(max_new_tokens):
            out = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
            )
            next_token_logits = out.logits[:, -1, :]  # [1, vocab_size]
            if temperature <= 0.0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_token_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            token_id = int(next_token.item())
            if token_id == self.tokenizer.eos_token_id:
                break
            generated_tokens.append(token_id)
            decoded_part = self.tokenizer.decode([token_id])
            if "\n" in decoded_part and len(generated_tokens) > 3:
                break

            tok_emb = wte(next_token)  # [1, 1, d_model]
            inputs_embeds = torch.cat([inputs_embeds, tok_emb], dim=1)
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)], dim=1)

        result = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return result

    @torch.no_grad()
    def generate_speech(
        self, prompt_text: str, max_new_tokens: int = 16, temperature: float = 0.8
    ) -> str:
        """Generate conversational continuation using the underlying causal LM."""
        if self.tokenizer is None:
            return ""

        input_ids = self.tokenizer.encode(prompt_text, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output_ids[0][input_ids.shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def save_weights(self, filepath: str | Path) -> None:
        """Save brain adapter weights and projection layers cleanly on CPU."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save(cpu_state, path)

    def load_weights(
        self, filepath: str | Path, map_location: str | torch.device = "cpu"
    ) -> None:
        """Load weights ensuring safe CPU mapping by default."""
        state = torch.load(filepath, map_location=map_location, weights_only=True)
        self.load_state_dict(state)
        self.to(self.device)

    def get_ancestor_hash(self) -> str:
        """Compute or return cached sha256 hash of frozen ancestor weights for provenance verification."""
        if self._cached_ancestor_hash is not None:
            return self._cached_ancestor_hash
        import hashlib
        h = hashlib.sha256()
        with torch.no_grad():
            for p in self.model.parameters():
                h.update(p.detach().cpu().numpy().tobytes())
        self._cached_ancestor_hash = h.hexdigest()[:16]
        return self._cached_ancestor_hash

    def save_bridge_checkpoint(
        self,
        filepath: str | Path,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save ONLY trainable sensorimotor bridge weights without duplicating 27M ancestor."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "ancestor_model_name": self.model_name,
            "ancestor_hash": self.get_ancestor_hash(),
            "bridge_parameter_count": self.trainable_parameter_count(),
            "body_projector": {k: v.cpu() for k, v in self.body_projector.state_dict().items()},
            "entity_projector": {k: v.cpu() for k, v in self.entity_projector.state_dict().items()},
            "caretaker_projector": {k: v.cpu() for k, v in self.caretaker_projector.state_dict().items()},
            "working_projector": {k: v.cpu() for k, v in self.working_projector.state_dict().items()},
            "memory_projector": {k: v.cpu() for k, v in self.memory_projector.state_dict().items()},
            "verb_head": {k: v.cpu() for k, v in self.verb_head.state_dict().items()},
            "target_query_proj": {k: v.cpu() for k, v in self.target_query_proj.state_dict().items()},
            "target_entity_proj": {k: v.cpu() for k, v in self.target_entity_proj.state_dict().items()},
            "action_query_embed": self.action_query_embed.data.cpu(),
            "speech_query_embed": self.speech_query_embed.data.cpu(),
            "null_target_logit": self.null_target_logit.data.cpu(),
            "metadata": extra_meta or {},
        }
        torch.save(payload, path)

    def load_bridge_checkpoint(
        self, filepath: str | Path, map_location: Optional[str | torch.device] = None
    ) -> None:
        """Load trainable bridge weights into the brain with backward compatibility and strict validation."""
        loc = map_location if map_location is not None else self.device
        state = torch.load(filepath, map_location=loc, weights_only=True)

        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint: expected dict, got {type(state).__name__}")
        if not state:
            raise ValueError("Invalid checkpoint: checkpoint dictionary is empty")

        # Validate ancestor identity
        if "ancestor_model_name" in state:
            expected = state["ancestor_model_name"]
            if self.model_name == "custom-config":
                if expected != "custom-config":
                    raise ValueError(
                        f"CRITICAL MISMATCH: Checkpoint was trained for ancestor '{expected}', "
                        f"cannot be loaded on custom-config test brain"
                    )
            else:
                if expected == "custom-config":
                    raise ValueError(
                        f"CRITICAL MISMATCH: Checkpoint was trained with mock 'custom-config', "
                        f"cannot be loaded on production brain '{self.model_name}'"
                    )
                elif expected != self.model_name:
                    raise ValueError(
                        f"CRITICAL MISMATCH: Checkpoint was trained for ancestor '{expected}', "
                        f"but current brain is using '{self.model_name}'!"
                    )

        if self.model_name != "custom-config" and "ancestor_hash" in state:
            expected_hash = state["ancestor_hash"]
            actual_hash = self.get_ancestor_hash()
            if expected_hash != actual_hash:
                raise ValueError(
                    f"CRITICAL ANCESTOR HASH MISMATCH: Checkpoint expects ancestor hash '{expected_hash}', "
                    f"but current brain has '{actual_hash}'!"
                )

        if "verb_head" in state and isinstance(state["verb_head"], dict):
            # Pure bridge checkpoint
            required_modules = [
                "body_projector",
                "entity_projector",
                "caretaker_projector",
                "working_projector",
                "memory_projector",
                "verb_head",
                "target_query_proj",
                "target_entity_proj",
                "action_query_embed",
                "null_target_logit",
            ]
            missing = [k for k in required_modules if k not in state]
            if missing:
                raise ValueError(f"Incomplete bridge checkpoint: missing required modules: {missing}")

            self.body_projector.load_state_dict(state["body_projector"])
            self.entity_projector.load_state_dict(state["entity_projector"])
            self.caretaker_projector.load_state_dict(state["caretaker_projector"])
            self.working_projector.load_state_dict(state["working_projector"])

            # Memory projector with 23->24 content dim migration support
            mp_state = state["memory_projector"]
            if mp_state["proj.weight"].shape[1] == 23 and self.memory_projector.proj.weight.shape[1] == 24:
                new_w = self.memory_projector.proj.weight.data.clone()
                old_w = mp_state["proj.weight"]
                new_w[:, 0:19] = old_w[:, 0:19]
                new_w[:, 19] = 0.0
                new_w[:, 20] = old_w[:, 19]
                new_w[:, 21:24] = old_w[:, 20:23]
                self.memory_projector.proj.weight.data.copy_(new_w)
                self.memory_projector.proj.bias.data.copy_(mp_state["proj.bias"])
                if "norm.weight" in mp_state:
                    self.memory_projector.norm.weight.data.copy_(mp_state["norm.weight"])
                if "norm.bias" in mp_state:
                    self.memory_projector.norm.bias.data.copy_(mp_state["norm.bias"])
                if "memory_type_embed" in mp_state:
                    self.memory_projector.memory_type_embed.data.copy_(mp_state["memory_type_embed"])
            else:
                self.memory_projector.load_state_dict(mp_state)

            # Verb head with 5->6 verb migration support
            vh_state = state["verb_head"]
            if vh_state["weight"].shape[0] == 5 and self.verb_head.weight.shape[0] == 6:
                w6 = self.verb_head.weight.data.clone()
                b6 = self.verb_head.bias.data.clone()
                w6[0:4] = vh_state["weight"][0:4]
                b6[0:4] = vh_state["bias"][0:4]
                w6[4] = 0.0
                b6[4] = -10000.0
                w6[5] = vh_state["weight"][4]
                b6[5] = vh_state["bias"][4]
                self.verb_head.weight.data.copy_(w6)
                self.verb_head.bias.data.copy_(b6)
                self.supported_verbs = [
                    ActionVerb.LOOK,
                    ActionVerb.APPROACH,
                    ActionVerb.RETREAT,
                    ActionVerb.EAT,
                    ActionVerb.WAIT,
                ]
            elif vh_state["weight"].shape[0] == 6:
                self.verb_head.load_state_dict(vh_state)
                self.supported_verbs = list(ActionVerb)
            else:
                raise ValueError(f"Unsupported verb_head weight shape: {vh_state['weight'].shape}")

            self.target_query_proj.load_state_dict(state["target_query_proj"])
            self.target_entity_proj.load_state_dict(state["target_entity_proj"])
            self.action_query_embed.data.copy_(state["action_query_embed"].to(self.device))
            if "speech_query_embed" in state:
                self.speech_query_embed.data.copy_(state["speech_query_embed"].to(self.device))
                self.has_speech_query = True
            else:
                self.has_speech_query = False
            self.null_target_logit.data.copy_(state["null_target_logit"].to(self.device))
        else:
            # Full model state dict migration support (MVP-0.7 full checkpoints)
            prefix_keys = [
                "body_projector",
                "entity_projector",
                "caretaker_projector",
                "working_projector",
                "memory_projector",
                "verb_head",
                "target_query_proj",
                "target_entity_proj",
            ]
            loaded_any = False
            for sub_name in prefix_keys:
                sub_state = {
                    k[len(sub_name) + 1 :]: v
                    for k, v in state.items()
                    if k.startswith(sub_name + ".")
                }
                if sub_state:
                    getattr(self, sub_name).load_state_dict(sub_state)
                    loaded_any = True
            if not loaded_any or "action_query_embed" not in state or "null_target_logit" not in state:
                raise ValueError("Invalid or incomplete checkpoint: missing essential bridge modules")
            self.action_query_embed.data.copy_(state["action_query_embed"].to(self.device))
            self.null_target_logit.data.copy_(state["null_target_logit"].to(self.device))
            self.has_speech_query = ("speech_query_embed" in state)

        self.eval()

    def evaluate(
        self, samples: List[Any], disable_memory: bool = False
    ) -> Dict[str, float]:
        """Evaluate accuracy across a list of GroundingSamples."""
        self.eval()
        if not samples:
            return {"action_acc": 0.0, "verb_acc": 0.0, "target_acc": 0.0, "total_samples": 0}

        correct_verbs = 0
        correct_targets = 0
        correct_actions = 0
        total = len(samples)

        for s in samples:
            batch = self.encoder.encode([s.observation])
            if disable_memory or not s.retrieved_memories:
                mem_embeds, mem_mask = None, None
            else:
                mem_embeds, mem_mask = self.memory_projector.project_engrams(
                    [s.retrieved_memories],
                    max_memories=self.max_retrieved_memories,
                    device=self.device,
                )

            text_ids = None
            if getattr(s, "dialogue_text", None) and self.tokenizer is not None:
                toks = self.tokenizer.encode(s.dialogue_text, add_special_tokens=False)
                if toks:
                    text_ids = torch.tensor([toks], dtype=torch.long, device=self.device)

            verb_logits, target_logits, _ = self.forward_prefix_and_text(
                batch,
                text_ids=text_ids,
                memory_embeds=mem_embeds,
                memory_mask=mem_mask,
            )

            pred_verb_idx = int(torch.argmax(verb_logits[0]).item())
            target_verb_idx = self.verb_list.index(s.target_verb)

            pred_slot_idx = int(torch.argmax(target_logits[0]).item())
            target_slot_idx = s.target_slot

            v_ok = (pred_verb_idx == target_verb_idx)
            t_ok = (pred_slot_idx == target_slot_idx)

            if v_ok:
                correct_verbs += 1
            if t_ok:
                correct_targets += 1
            if v_ok and t_ok:
                correct_actions += 1

        return {
            "verb_acc": round(correct_verbs / total, 4),
            "target_acc": round(correct_targets / total, 4),
            "action_acc": round(correct_actions / total, 4),
            "total_samples": total,
        }

    def get_last_memory_state(self) -> Optional[Dict[str, Any]]:
        """Return the episodic memory retrieval state from the last decision tick."""
        return self.last_memory_state

    def get_model_input_summary(self, observation: Observation) -> Dict[str, Any]:
        """Telemetry snapshot of model inputs, context length, and memory state."""
        batch = self.encoder.encode([observation])
        summary = {
            "model_type": "MochiCausalBrain",
            "model_checkpoint": self.model_name,
            "num_slots_active": int(batch.entity_mask.sum().item()),
            "body_vector": batch.body_vector[0].tolist(),
            "context_tokens_len": len(self.context),
            "memory_enabled": self.memory_enabled,
            "memory_bank_size": len(self.memory_bank) if self.memory_bank else 0,
            "memory_min_similarity": self.memory_min_similarity,
        }
        return summary

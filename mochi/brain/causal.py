"""Embodied causal language model brain adapter for Project Mochi organisms."""

from __future__ import annotations

from pathlib import Path
from contextvars import ContextVar
from typing import Any, Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mochi.actions.validator import within_contact
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.brain.motor_adapter import MotorForagingAdapter
from mochi.brain.steering import SteeringConfig, parse_steering_locus
from mochi.brain.selection import (
    OrganismActionSelector,
    SelectionTelemetry,
    apply_target_validity_mask,
    compute_valid_action_mask,
    preferred_visible_target_id,
)
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, build_perceptual_features, build_retrieval_key
from mochi.memory.projector import MemoryPrefixProjector
from mochi.perception.encoder import EncodedSensoryBatch, SensoryEncoder
from mochi.perception.observation import Observation
from mochi.perception.working_state import WorkingInteractionState

_speech_adapter_call = ContextVar("mochi_speech_adapter_call", default=None)
_steering_call = ContextVar("mochi_steering_call", default=None)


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
        # Optional speech-only readout; zero initialization preserves legacy
        # checkpoints and never affects the action query.
        self.speech_body_query = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, self.d_model, bias=False))
        nn.init.zeros_(self.speech_body_query[2].weight)
        # Experimental supervised vocal vocabulary. Only the first generated
        # token receives learned body logits; the frozen LM completes the word.
        self.speech_start_head = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
        self.speech_start_head.register_buffer("token_ids", torch.full((3,), -1, dtype=torch.long))
        self.speech_start_head.register_buffer("vocabulary_only", torch.tensor(False))
        nn.init.zeros_(self.speech_start_head[2].weight)
        nn.init.zeros_(self.speech_start_head[2].bias)
        # Optional residual decoder, used only for speech. Frozen ancestral
        # hidden states remain the input; motor inference never calls it.
        self.speech_readout = nn.Sequential(nn.Linear(self.d_model, 64), nn.Tanh(), nn.Linear(64, self.d_model))
        self.speech_readout.register_buffer("enabled", torch.tensor(False))
        self.speech_readout.register_buffer("use_text_query", torch.tensor(False))
        self.speech_readout.register_buffer("use_care_body_features", torch.tensor(False))
        self.speech_readout.register_buffer("use_care_body_categories", torch.tensor(False))
        nn.init.zeros_(self.speech_readout[2].weight)
        nn.init.zeros_(self.speech_readout[2].bias)
        # The same numerical observation can condition decoding directly;
        # frozen language features need not carry every visible cue faithfully.
        self.speech_readout_conditioner = nn.Linear(4 + max_entities * 12 + 18 + 21, 64, bias=False)
        nn.init.zeros_(self.speech_readout_conditioner.weight)
        self.speech_body_conditioner = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 64))
        nn.init.zeros_(self.speech_body_conditioner[2].weight)
        nn.init.zeros_(self.speech_body_conditioner[2].bias)
        # Low-rank QKV corrections exist outside the frozen ancestor and are
        # attached only during the speech forward call.
        layers = getattr(self.model.base_model, "h", [])
        self.speech_attention_adapters = nn.ModuleList([
            nn.Sequential(nn.Linear(self.d_model, 8, bias=False), nn.Linear(8, 3 * self.d_model, bias=False))
            for _ in layers[-2:]
        ])
        self.speech_attention_adapters.register_buffer("enabled", torch.tensor(False))
        for adapter in self.speech_attention_adapters:
            nn.init.zeros_(adapter[1].weight)
        self.speech_utterance_conditioner = nn.Linear(2 * self.d_model, 64, bias=False)
        nn.init.zeros_(self.speech_utterance_conditioner.weight)
        # Grounded vocabulary bias. The composed condition steers decoding through
        # its own normalized path in model space instead of being added before the
        # residual readout's Tanh: probe A (2026-11-13) measured the trained
        # utterance conditioner at norm ~18-27 against a hidden projection of ~6,
        # so Tanh(hidden_proj + condition) saturated per question and erased
        # scene differences. Zero initialization keeps legacy checkpoints that
        # lack this head bit-identical in behaviour.
        self.speech_ground_head = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, self.d_model, bias=False))
        nn.init.zeros_(self.speech_ground_head[2].weight)
        # Referent cross-attention. Follow-up questions ("Is it near you?")
        # name an object in the dialogue context, but that object's distance
        # lives in the numerical features; probe B measured the frozen hidden
        # states decoding colour at only 0.2857, so no readout of hidden alone
        # can bind the two. The query comes from hidden (which attends over the
        # dialogue tokens), keys from each entity's cue one-hots and values
        # from its full feature block; the attended summary joins the grounded
        # condition. Zero-initialized output preserves legacy checkpoints.
        self.speech_entity_stride = (self.speech_readout_conditioner.in_features
                                     - 4 - 18 - 21 - max_entities) // max_entities
        self.speech_referent_attention = nn.ModuleDict({
            "query": nn.Linear(self.d_model, 16, bias=False),
            "key": nn.Linear(8, 16, bias=False),
            "value": nn.Linear(self.speech_entity_stride, 16, bias=False),
            "out": nn.Linear(16, 64, bias=False),
        })
        nn.init.zeros_(self.speech_referent_attention["out"].weight)
        # Episodic memory cross-attention for speech. Queries from hidden
        # over up to max_retrieved_memories Engram content vectors (24 dims).
        # Zero-initialized output preserves legacy checkpoints bit-identically.
        self.speech_memory_attention = nn.ModuleDict({
            "query": nn.Linear(self.d_model, 16, bias=False),
            "key": nn.Linear(24, 16, bias=False),
            "value": nn.Linear(24, 16, bias=False),
            "out": nn.Linear(16, 64, bias=False),
        })
        nn.init.zeros_(self.speech_memory_attention["out"].weight)
        # Query-conditioned channel gate for grounded speech. When enabled,
        # hidden states modulate body, scene+working, and episodic-memory paths
        # instead of summing question-blind conditioners + static BoW history.
        self.speech_channel_gate = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 3 * 64),
        )
        self.speech_channel_gate.register_buffer("enabled", torch.tensor(False))
        # Query-conditioned bilinear sensory fusion for grounded speech.
        # Keeps speech_readout + speech_ground_head intact and defaults disabled
        # with zero-initialized output so legacy checkpoints remain bit-identical.
        fusion_dim = max(64, self.d_model // 2)
        m = self.max_entities
        work_dim = len(WorkingInteractionState().to_vector())
        # Context/referent/outcome fusion without noisy caretaker coordinates or raw cue co-adaptation.
        sensory_dim = 4 + (3 * m) + m + 3 + 16 + 1 + work_dim
        attr_dim = (4 * m) + (3 * m) + m + 4 + 1
        attr_hidden = 64
        self.speech_ground_fusion = nn.ModuleDict({
            "q_proj": nn.Linear(self.d_model, fusion_dim),
            "q_norm": nn.LayerNorm(fusion_dim),
            "s_proj": nn.Linear(sensory_dim, fusion_dim),
            "s_norm": nn.LayerNorm(fusion_dim),
            "gate_proj": nn.Linear(self.d_model, fusion_dim),
            "mix": nn.Linear(3 * fusion_dim, fusion_dim),
            "mix_norm": nn.LayerNorm(fusion_dim),
            "mix2": nn.Linear(fusion_dim, fusion_dim),
            "out": nn.Linear(fusion_dim, self.d_model, bias=False),
            "q_shape": nn.Linear(self.d_model, attr_hidden),
            "s_shape": nn.Linear(attr_dim, attr_hidden),
            "shape_norm": nn.LayerNorm(attr_hidden),
            "out_shape": nn.Linear(attr_hidden, self.d_model, bias=False),
            "q_color": nn.Linear(self.d_model, attr_hidden),
            "s_color": nn.Linear(attr_dim, attr_hidden),
            "color_norm": nn.LayerNorm(attr_hidden),
            "out_color": nn.Linear(attr_hidden, self.d_model, bias=False),
        })
        nn.init.zeros_(self.speech_ground_fusion["out"].weight)
        nn.init.zeros_(self.speech_ground_fusion["out_shape"].weight)
        nn.init.zeros_(self.speech_ground_fusion["out_color"].weight)
        self.register_buffer("speech_ground_fusion_enabled", torch.tensor(False))
        # Opt-in scalar query-relevance gate over sensory grounding shift
        # (grounded + fusion_delta); disabled by default so legacy checkpoints
        # remain bit-identical.
        self.speech_shift_gate = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.speech_shift_gate.register_buffer("enabled", torch.tensor(False))
        self.motor_adapter = MotorForagingAdapter(
            max_distance=self.encoder.max_distance,
            contact_threshold=self.action_selector.contact_threshold,
            reach_distance=self.action_selector.reach_distance,
            num_verbs=len(self.verb_list),
        )
        self.motor_adapter_path: Optional[str] = None

        # Opt-in activation steering (non-invasive; default is fully off, and a
        # sham config runs the bit-identical unmodified forward pass).
        self.steering_config: Optional[SteeringConfig] = None
        self.record_pipeline_telemetry: bool = False
        self.last_pipeline_telemetry: Optional[Dict[str, Any]] = None
        self._pending_forward_trace: Optional[Dict[str, Any]] = None

        if seed is not None:
            self.reset(seed)

        self.to(self.device)
        self.eval()

    def attach_memory_bank(self, bank: EngramMemoryBank) -> None:
        """Attach an episodic memory bank to this brain."""
        self.memory_bank = bank

    def set_steering(self, config: Optional[SteeringConfig]) -> None:
        """Attach an opt-in steering config after validating it against this brain."""
        if config is not None:
            config.validate_for_brain(self)
        self.steering_config = config

    def clear_steering(self) -> None:
        """Remove any steering config; the brain returns to the unmodified forward."""
        self.steering_config = None

    def get_last_pipeline_telemetry(self) -> Optional[Dict[str, Any]]:
        """Return the staged pipeline telemetry of the most recent decision, if recorded."""
        return self.last_pipeline_telemetry

    def _consume_pending_forward_trace(self, **stage_fields: Any) -> None:
        """Merge Stage 4-6 fields into the pending forward trace and publish it."""
        if self._pending_forward_trace is None:
            return
        trace = self._pending_forward_trace
        self._pending_forward_trace = None
        trace.update(stage_fields)
        self.last_pipeline_telemetry = trace

    @staticmethod
    def _target_bias_by_target(
        pointer_bias: Optional[torch.Tensor],
        slots: List[Optional[str]],
        n_targets: int,
    ) -> Dict[str, float]:
        """Key a target pointer bias by target id (index 0 is the null target)."""
        def key(i: int) -> str:
            if i == 0:
                return "null"
            eid = slots[i - 1] if 0 <= i - 1 < len(slots) else None
            return eid if eid is not None else f"slot_{i - 1}"
        if pointer_bias is None:
            return {key(i): 0.0 for i in range(n_targets)}
        vec = pointer_bias[0] if pointer_bias.ndim > 1 else pointer_bias
        vals = vec.detach().cpu().tolist()
        return {key(i): float(vals[i]) for i in range(min(len(vals), n_targets))}

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal episodic state and context buffer."""
        if seed is not None:
            torch.manual_seed(seed)
            if hasattr(self, "action_selector"):
                self.action_selector.set_seed(seed)
        self.context.clear()
        self.last_memory_state = None
        self.last_selection_telemetry = None
        self.last_pipeline_telemetry = None
        self._pending_forward_trace = None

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
            self.speech_body_query,
            self.speech_start_head,
            self.speech_readout,
            self.speech_readout_conditioner,
            self.speech_body_conditioner,
            self.speech_attention_adapters,
            self.speech_utterance_conditioner,
            self.speech_ground_head,
            self.speech_referent_attention,
            self.speech_memory_attention,
            self.speech_channel_gate,
            self.speech_ground_fusion,
            self.speech_shift_gate,
        ]
        count = sum(sum(p.numel() for p in m.parameters()) for m in bridge_modules)
        count += self.action_query_embed.numel() + self.speech_query_embed.numel() + self.null_target_logit.numel()
        return count

    def build_prefix_inputs(
        self,
        batch: EncodedSensoryBatch,
        text_ids: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        memory_embeds: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        query_type: str = "action",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct shared prefix embeddings, attention mask and position IDs.

        Sequence layout:
            [BODY] [ENTITY 1 ... N] [CARETAKER] [WORKING_INTERACTION] [MEMORY 1 ... K] [TEXT ...] [ACTION / SPEECH QUERY]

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
            query_token = self.speech_query_embed.expand(bsz, 1, -1) + self.speech_body_query(body_vec).unsqueeze(1)
        else:
            query_token = self.action_query_embed.expand(bsz, 1, -1)   # [B, 1, d_model]

        # 7. Concatenate multimodal sequence: [BODY, ENTITIES..., CARETAKER, WORKING, MEMORY..., TEXT..., QUERY]
        # 8. Attention mask: body=1, entity=entity_mask, caretaker=caretaker_mask, working=1, memory=memory_mask, text=text_mask, query=1
        body_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        working_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        query_mask = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
        if (query_type == "speech" and bool(self.speech_readout.enabled)
                and bool(self.speech_readout.use_text_query)
                and text_mask.size(1) > 0 and bool(text_mask.any(dim=1).all())):
            # Conversation decoding can read the native final text position.
            # The action query and legacy speech checkpoints retain their path.
            query_token = query_token[:, :0]
            query_mask = query_mask[:, :0]
        full_inputs_embeds = torch.cat(
            [body_prefix, entity_prefix, caretaker_prefix, working_prefix, memory_embeds, text_embeds, query_token], dim=1
        )
        full_mask = torch.cat(
            [body_mask, entity_mask, caretaker_mask, working_mask, memory_mask, text_mask, query_mask], dim=1
        ).long()
        positions = torch.arange(full_inputs_embeds.size(1), device=self.device).expand(bsz, -1).clone()
        if text_mask.numel():
            # Keep the reserved sensory/memory positions. Only text padding is
            # absent at inference; it must not shift the text/query positions.
            text_start = full_inputs_embeds.size(1) - text_mask.size(1) - query_mask.size(1)
            positions[:, text_start:] -= (~text_mask.bool()).sum(dim=1, keepdim=True)
            positions.clamp_(min=0)
        return full_inputs_embeds, full_mask, positions

    def forward_prefix_and_text(
        self,
        batch: EncodedSensoryBatch,
        text_ids: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        memory_embeds: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        query_type: str = "action",
        memories: Optional[List[Optional[List[Any]]]] = None,
        observations: Optional[List[Observation]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return verb logits, target logits and hidden states for a multimodal prefix."""
        bsz = batch.body_vector.size(0)
        entity_mask = batch.entity_mask.to(self.device)
        full_inputs_embeds, full_mask, positions = self.build_prefix_inputs(
            batch, text_ids, text_mask, memory_embeds, memory_mask, query_type,
        )
        action_query_pos = full_inputs_embeds.shape[1] - 1

        # Opt-in activation steering. Only active on action-query passes without
        # trailing text tokens; speech passes and sham configs (disabled or
        # alpha == 0) run the exact unmodified forward pass.
        steering_cfg = self.steering_config
        active_cfg = (
            steering_cfg
            if (steering_cfg is not None and steering_cfg.is_active and query_type == "action" and text_ids is None)
            else None
        )
        steer_kind, steer_block_idx = (
            parse_steering_locus(steering_cfg.steering_vector.locus)
            if steering_cfg is not None else (None, None)
        )
        want_trace = self.record_pipeline_telemetry or (
            steering_cfg is not None and steering_cfg.record_pipeline_telemetry
        )

        # The motor heads need hidden states, not ancestral vocabulary logits.
        if active_cfg is not None and steer_kind == "block":
            # Scoped hook on this prefix forward call only: the ContextVar marker
            # plus try/finally removal guarantee speech generation and sibling
            # actors never observe the intervention.
            delta = active_cfg.alpha * active_cfg.steering_vector.vector
            marker = object()
            token = _steering_call.set(marker)
            hooks = []
            try:
                def _steer_block_hook(module, args, output):
                    if _steering_call.get() is not marker:
                        return output
                    raw_hs = output[0] if isinstance(output, tuple) else output
                    hs = raw_hs.clone()
                    hs[:, action_query_pos, :] = hs[:, action_query_pos, :] + delta.to(
                        device=hs.device, dtype=hs.dtype
                    )
                    if isinstance(output, tuple):
                        return (hs,) + tuple(output[1:])
                    return hs

                hooks.append(
                    self.model.base_model.h[steer_block_idx].register_forward_hook(_steer_block_hook)
                )
                out = self.model.base_model(
                    inputs_embeds=full_inputs_embeds,
                    attention_mask=full_mask,
                    position_ids=positions,
                )
            finally:
                for hook in hooks:
                    hook.remove()
                _steering_call.reset(token)
        else:
            out = self.model.base_model(
                inputs_embeds=full_inputs_embeds,
                attention_mask=full_mask,
                position_ids=positions,
            )

        pre_steer_query = out.last_hidden_state[:, action_query_pos, :].detach()
        last_hidden = out.last_hidden_state
        if active_cfg is not None and steer_kind == "final":
            # Out-of-place residual at the action query position only.
            last_hidden = out.last_hidden_state.clone()
            delta = active_cfg.alpha * active_cfg.steering_vector.vector.to(
                device=last_hidden.device, dtype=last_hidden.dtype
            )
            last_hidden[:, action_query_pos, :] = last_hidden[:, action_query_pos, :] + delta

        # 8. Extract action query representation from terminus
        query_state = last_hidden[:, action_query_pos, :]           # [B, d_model]
        base_verb_logits = self.verb_head(query_state)              # [B, num_verbs]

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
        base_target_logits = torch.cat([null_score, slot_scores], dim=1)  # [B, 1 + max_ent]

        verb_logits = base_verb_logits
        target_logits = base_target_logits
        adapter_delta_v = torch.zeros_like(base_verb_logits)
        adapter_delta_t = torch.zeros_like(base_target_logits)
        if bool(self.motor_adapter.enabled.item()):
            delta_v, delta_t = self.motor_adapter(
                batch, memories=memories, observations=observations
            )
            verb_logits = verb_logits + delta_v
            # Compress noisy unadapted slot logit spread (~15-25 pts) so bounded [-5,+5]
            # cue-relational adapter residuals and +/-10 pointer bias cleanly resolve targets.
            target_logits = target_logits * 0.3 + delta_t
            adapter_delta_v = delta_v
            adapter_delta_t = delta_t

        if want_trace:
            post_steer_query = last_hidden[:, action_query_pos, :].detach()
            self._pending_forward_trace = {
                "pre_steer_query_norm": pre_steer_query.norm(dim=-1).cpu().tolist(),
                "post_steer_query_norm": post_steer_query.norm(dim=-1).cpu().tolist(),
                "base_verb_logits": {
                    v.value: float(base_verb_logits[0, i].item()) for i, v in enumerate(self.verb_list)
                },
                "base_target_logits": base_target_logits[0].detach().cpu().tolist(),
                "motor_adapter_enabled": bool(self.motor_adapter.enabled.item()),
                "adapter_delta_v": {
                    v.value: float(adapter_delta_v[0, i].item()) for i, v in enumerate(self.verb_list)
                },
                "adapter_delta_t": adapter_delta_t[0].detach().cpu().tolist(),
                "post_adapter_verb_logits": {
                    v.value: float(verb_logits[0, i].item()) for i, v in enumerate(self.verb_list)
                },
                "post_adapter_target_logits": target_logits[0].detach().cpu().tolist(),
                "steering": {
                    "active": active_cfg is not None,
                    "sham": bool(steering_cfg is not None and steering_cfg.is_sham),
                    "locus": steering_cfg.steering_vector.locus if steering_cfg is not None else None,
                    "alpha": float(steering_cfg.alpha) if steering_cfg is not None else 0.0,
                    "applied_delta_norm": abs(float(active_cfg.alpha)) if active_cfg is not None else 0.0,
                    "direction_name": (
                        steering_cfg.steering_vector.direction_name if steering_cfg is not None else None
                    ),
                    "sha256": (
                        steering_cfg.steering_vector.sha256 if steering_cfg is not None else None
                    ),
                },
            }

        return verb_logits, target_logits, last_hidden

    def _motor_context_memories(
        self,
        observation: Observation,
        primary_memories: List[Any],
    ) -> List[Any]:
        """Collect up to 8 cue-relevant engrams for the cue-invariant motor adapter.

        Preserves the exact top-k (`max_retrieved_memories`) list fed to the GPT-2
        prefix and audit telemetry while preventing >4 visible object categories
        in the terrarium from crowding out relevant rejection/food engrams.
        """
        if not bool(self.motor_adapter.enabled.item()) or self.memory_bank is None or not self.memory_enabled:
            return list(primary_memories)
        q_key = build_retrieval_key(observation)
        expanded = self.memory_bank.retrieve(
            q_key,
            top_k=8,
            min_similarity=self.memory_min_similarity,
            current_tick=observation.tick,
            reinforce=False,
            refresh_keys=False,
        )
        out: List[Engram] = []
        seen_ids = set()
        seen_sigs = set()

        def _polarity(eng: Engram) -> str:
            delta = eng.content.outcome_delta
            st = str(delta.get("status") or "")
            rw = float(delta.get("reward", 0.0))
            if rw > 0.1 or float(delta.get("delta_hunger", 0.0)) < -0.05 or st == "success":
                return "pos"
            if st in ("rejected_not_edible", "rejected_not_movable") or rw < 0.0:
                return "neg"
            return st or "neu"

        # First guarantee 1 representative engram per distinct (visible cue, verb, outcome)
        # ordered by entity distance so repeated meals on one berry cue cannot crowd out
        # negative eat/push memories on nearby peers or obstacles.
        entities = sorted(observation.perceived_entities, key=lambda e: e.distance)
        cues = [
            (tuple(1 if v > 0.5 else 0 for v in build_perceptual_features(e)[:8]),)
            for e in entities
        ]
        bank_candidates = [item[0] if isinstance(item, tuple) else item for item in list(primary_memories) + list(expanded)]
        seen_cand_ids = {e.id for e in bank_candidates}
        for e in self.memory_bank.engrams:
            if e.id not in seen_cand_ids:
                bank_candidates.append(e)

        for (cue_bits,) in cues:
            for eng in bank_candidates:
                if eng.id in seen_ids:
                    continue
                feats = eng.content.perceptual_features
                if len(feats) < 8:
                    continue
                if not all(feats[i] > 0.5 for i, bit in enumerate(cue_bits) if bit):
                    continue
                sig = (cue_bits, eng.content.action_verb, _polarity(eng))
                if sig in seen_sigs:
                    continue
                out.append(eng)
                seen_ids.add(eng.id)
                seen_sigs.add(sig)
                if len(out) >= 8:
                    return out

        for item in list(primary_memories) + list(expanded):
            eng = item[0] if isinstance(item, tuple) else item
            if eng.id not in seen_ids:
                out.append(eng)
                seen_ids.add(eng.id)
            if len(out) >= 8:
                return out
        return out

    def _contact_has_harmful_memory(self, observation: Observation, memories: List[Engram]) -> bool:
        """Scope the existing contact gate to experienced outcomes of matching visible cues."""
        if not observation.perceived_entities:
            return False
        adapter_enabled = bool(self.motor_adapter.enabled.item())
        if not adapter_enabled:
            entity = min(observation.perceived_entities, key=lambda item: item.distance)
            if not within_contact(entity.distance, self.action_selector.contact_threshold):
                return False
            cues = [build_perceptual_features(entity)[:8]]
            rejected_statuses = ("rejected_not_edible",)
        else:
            contact_entities = [
                e for e in observation.perceived_entities
                if within_contact(e.distance, self.action_selector.contact_threshold)
            ]
            if not contact_entities:
                return False
            cues = [build_perceptual_features(entity)[:8] for entity in contact_entities]
            rejected_statuses = ("rejected_not_edible", "rejected_not_movable")
        for memory in memories:
            content = getattr(memory, "content", None)
            if content is None or len(content.perceptual_features) < 8:
                continue
            outcome = content.outcome_delta
            rejected = (
                outcome.get("status") in rejected_statuses
                or outcome.get("reward", 0.0) < 0
            )
            if not rejected:
                continue
            for cue in cues:
                if all(content.perceptual_features[i] > 0.5 for i, value in enumerate(cue) if value > 0.5):
                    return True
        return False

    # Memory->target pointer bias magnitude, in logit units. The frozen 24-d
    # engram projection carries no target identity (M-B1 §3), so without this
    # channel the pointer head cannot know which perceived slot a retrieved
    # experience was about. The value has to clear the pointer's own raw
    # logit spread at every placement: measured ~2.1 between the remembered
    # plant and the nest in reach, and ~8.6 between the plant and the nearest
    # peer at the out-of-reach placement (mb1-g1, offset 1.2). It is a
    # read-side bias on target logits only and never touches the verb head,
    # so one object's failure is information about that object, not a global
    # brake on EAT.
    memory_target_bias: float = 10.0
    # Master switch for the memory->target pointer channel. NOT part of
    # `_runtime_configuration`: it is a live runtime channel, so the terrarium
    # runtime turns it off where the channel did not exist when a world's
    # decisions were recorded (legacy care profile) or outside the garden lab,
    # keeping historical replays and non-lab trajectories bit-identical.
    memory_target_bias_enabled: bool = True
    # Master switch for the retrieval-reconsolidation channel: while enabled,
    # the live decide() path refreshes a retrieved trace's retrieval cue toward
    # the current observation (bank.retrieve(refresh_keys=True)), so a memory
    # that keeps being recalled stays findable as the body state drifts
    # (M-B1 G6). Same live-channel rules as the pointer switch: off in legacy
    # and non-lab worlds, never in `_runtime_configuration`.
    memory_reconsolidation_enabled: bool = True

    def _memory_target_pointer_bias(
        self,
        memories: List[Any],
        slots: List[Optional[str]],
    ) -> Optional[torch.Tensor]:
        """Slot-aligned memory->target pointer bias over perceived entity slots.

        A retrieved engram whose recorded ``target_id`` matches a currently
        perceived entity slot biases exactly that slot's pointer logit:
        positively for a recorded success (reward > 0.1 or delta_hunger <
        -0.05), negatively for a recorded failed EAT (verb ``eat``,
        reward <= 0, delta_hunger >= 0). Engrams about absent or unnamed
        targets contribute nothing; the null target slot is never biased.

        Inputs are only what the memory itself stores — ``target_id``,
        ``outcome_delta``, ``action_verb`` — plus the retrieval that already
        passed ``memory_min_similarity``. No simulator truth (edibility,
        entity type, nutrition) is read. Returns a ``[1 + len(slots)]``
        tensor aligned with ``target_logits`` (index 0 = null target), or
        None when no retrieved memory names a perceived target (and always
        None while the runtime disabled the channel).
        """
        if not self.memory_target_bias_enabled or not memories:
            return None
        bias = torch.zeros(1 + len(slots), dtype=torch.float32)
        touched = False
        for item in memories:
            engram = item[0] if isinstance(item, tuple) else item
            content = getattr(engram, "content", None)
            if content is None:
                continue
            target_id = content.target_id
            if target_id is None or target_id not in slots:
                continue
            slot_idx = slots.index(target_id)
            outcome = content.outcome_delta or {}
            reward = float(outcome.get("reward", 0.0))
            delta_hunger = float(outcome.get("delta_hunger", 0.0))
            verb = str(content.action_verb).lower()
            if reward > 0.1 or delta_hunger < -0.05:
                bias[1 + slot_idx] += self.memory_target_bias
                touched = True
            elif verb == "eat" and reward <= 0.0 and delta_hunger >= 0.0:
                bias[1 + slot_idx] -= self.memory_target_bias
                touched = True
        if not touched:
            return None
        return bias.to(self.device)

    @torch.no_grad()
    def decide(self, observation: Observation) -> Action:
        """Select action via multimodal causal sequence conditioned on perception and memory."""
        batch = self.encoder.encode([observation])
        text_ids = self.context.to_tensor(self.device)

        mem_embeds = None
        mem_mask = None
        mem_list = []
        retrieved: List[Tuple[Engram, float]] = []
        if self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(
                q_key,
                top_k=self.max_retrieved_memories,
                min_similarity=self.memory_min_similarity,
                current_tick=observation.tick,
                reinforce=False,
                refresh_keys=self.memory_reconsolidation_enabled,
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

        motor_mems = self._motor_context_memories(observation, mem_list)
        verb_logits, target_logits, _ = self.forward_prefix_and_text(
            batch,
            text_ids,
            memory_embeds=mem_embeds,
            memory_mask=mem_mask,
            memories=[motor_mems] if motor_mems else None,
            observations=[observation],
        )

        # Memory->target pointer bias: retrieved experiences name the slot
        # they were about. Applied only on the memory-enabled path (retrieval
        # itself is gated on memory_enabled), never to the verb head.
        bias_source = motor_mems if (bool(self.motor_adapter.enabled.item()) and motor_mems) else retrieved
        pointer_bias = None
        if bias_source:
            pointer_bias = self._memory_target_pointer_bias(
                bias_source, batch.slot_to_entity_id[0]
            )
            if pointer_bias is not None:
                target_logits = target_logits + pointer_bias

        is_known_harmful = self._contact_has_harmful_memory(observation, motor_mems)

        action, telemetry = self.action_selector.select_action(
            verb_logits=verb_logits,
            target_logits=target_logits,
            observation=observation,
            slot_to_entity_id=batch.slot_to_entity_id[0],
            is_known_harmful=is_known_harmful,
            supported_verbs=self.supported_verbs,
        )
        self.last_selection_telemetry = telemetry
        self._consume_pending_forward_trace(
            memory_target_bias_enabled=pointer_bias is not None,
            memory_target_bias_by_target=self._target_bias_by_target(
                pointer_bias, batch.slot_to_entity_id[0], target_logits.shape[1]
            ),
            post_memory_target_logits=target_logits[0].detach().cpu().tolist(),
            valid_verb_mask=dict(telemetry.valid_verb_mask),
            post_mask_verb_probs=dict(telemetry.post_mask_verb_probs),
            target_probabilities=list(telemetry.target_probabilities),
            selected_verb=telemetry.selected_verb,
            selected_target_id=telemetry.selected_target_id,
        )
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
        if memory_mode not in ("full", "none", "neural_only", "gating_only"):
            raise ValueError(f"Unknown memory mode: {memory_mode}")
        if force_disable_memory or (explicit_memories is None and not self.memory_enabled):
            memory_mode = "none"

        use_neural_mem = memory_mode in ("full", "neural_only")
        use_gating_mem = memory_mode in ("full", "gating_only")

        batch = self.encoder.encode([observation])
        text_ids = self.context.to_tensor(self.device)
        mem_embeds = None
        mem_mask = None
        bias_memories: List[Any] = []

        if use_neural_mem:
            if explicit_memories is not None:
                if len(explicit_memories) > 0:
                    mem_embeds, mem_mask = self.memory_projector.project_engrams(
                        [explicit_memories], max_memories=self.max_retrieved_memories, device=self.device
                    )
                    bias_memories = list(explicit_memories)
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
                    bias_memories = self._motor_context_memories(observation, mem_list)
                    mem_embeds, mem_mask = self.memory_projector.project_engrams(
                        [mem_list], max_memories=self.max_retrieved_memories, device=self.device
                    )

        verb_logits, target_logits, _ = self.forward_prefix_and_text(
            batch,
            text_ids,
            memory_embeds=mem_embeds,
            memory_mask=mem_mask,
            memories=[bias_memories] if bias_memories else None,
            observations=[observation],
        )

        # Memory->target pointer bias, on the same condition as the memory
        # prefix: a memory-blind arm ("none") receives no bias, so ablation
        # contrasts measure exactly this channel together with the prefix.
        pointer_bias = None
        if bias_memories:
            pointer_bias = self._memory_target_pointer_bias(
                bias_memories, batch.slot_to_entity_id[0]
            )
            if pointer_bias is not None:
                target_logits = target_logits + pointer_bias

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
                mems_to_check = self._motor_context_memories(observation, [e for e, _ in ret])
            if mems_to_check:
                is_known_harmful = self._contact_has_harmful_memory(observation, mems_to_check)

        slots = batch.slot_to_entity_id[0]
        raw_selected_slot_idx = int(torch.argmax(target_logits[0]).item())
        raw_selected_target_id = slots[raw_selected_slot_idx - 1] if 0 < raw_selected_slot_idx <= len(slots) else None
        verb_mask = compute_valid_action_mask(
            observation, self.verb_list,
            contact_threshold=self.action_selector.contact_threshold,
            reach_distance=self.action_selector.reach_distance,
            is_known_harmful=is_known_harmful,
            supported_verbs=self.supported_verbs,
            preferred_target_id=preferred_visible_target_id(target_logits[0], slots),
        )
        masked_v = verb_logits[0].detach().cpu().clone()
        masked_v[~verb_mask] = -1e9
        post_mask_probs = torch.softmax(masked_v, dim=0).cpu().numpy().tolist()

        verb_probs = torch.softmax(verb_logits[0], dim=0).cpu().numpy().tolist()
        target_probs = torch.softmax(target_logits[0], dim=0).cpu().numpy().tolist()

        selected_verb_idx = int(torch.argmax(masked_v).item())
        selected_verb = self.verb_list[selected_verb_idx]

        # Raw pointer output (neural evidence) reported separately from the
        # VALID motor selection, which applies the same physical target
        # masking as the acting selector - without consuming any RNG.
        selected_slot_idx = 0
        selected_target_id = None
        if selected_verb != ActionVerb.WAIT:
            masked_t = apply_target_validity_mask(
                selected_verb,
                target_logits[0].detach().cpu(),
                observation,
                slots,
                self.action_selector.contact_threshold,
                self.action_selector.reach_distance,
            )
            if len(observation.perceived_entities) > 0:
                masked_t[0] = -1e9
            selected_slot_idx = int(torch.argmax(masked_t).item())
            if selected_slot_idx > 0 and (selected_slot_idx - 1) < len(slots):
                selected_target_id = slots[selected_slot_idx - 1]

        self._consume_pending_forward_trace(
            memory_target_bias_enabled=pointer_bias is not None,
            memory_target_bias_by_target=self._target_bias_by_target(
                pointer_bias, slots, target_logits.shape[1]
            ),
            post_memory_target_logits=target_logits[0].detach().cpu().tolist(),
            valid_verb_mask={v.value: bool(verb_mask[i].item()) for i, v in enumerate(self.verb_list)},
            post_mask_verb_probs={v.value: round(post_mask_probs[i], 4) for i, v in enumerate(self.verb_list)},
            target_probabilities=[round(p, 4) for p in target_probs],
            selected_verb=selected_verb.value,
            selected_target_id=selected_target_id,
        )

        return {
            "memory_mode": memory_mode,
            "is_known_harmful": is_known_harmful,
            "raw_verb_probabilities": {v.value: round(verb_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "verb_probabilities": {v.value: round(verb_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "valid_verb_mask": {v.value: bool(verb_mask[i].item()) for i, v in enumerate(self.verb_list)},
            "post_mask_verb_probabilities": {v.value: round(post_mask_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "target_probabilities": [round(p, 4) for p in target_probs],
            "selected_verb": selected_verb.value,
            "selected_slot": selected_slot_idx,
            "selected_target_id": selected_target_id,
            "raw_selected_slot": raw_selected_slot_idx,
            "raw_selected_target_id": raw_selected_target_id,
        }

    def speech_features(self, batch: EncodedSensoryBatch) -> torch.Tensor:
        """Flatten only the shared encoder's unprivileged numerical inputs."""
        mask = batch.entity_mask.to(self.device)
        visual = torch.cat([
            torch.nn.functional.one_hot(batch.shape_ids.to(self.device), 4).float(),
            torch.nn.functional.one_hot(batch.color_ids.to(self.device), 4).float(),
            batch.spatial_features.to(self.device),
        ], dim=-1) * mask.unsqueeze(-1)
        return torch.cat([batch.body_vector.to(self.device), visual.flatten(1), mask.float(),
                          batch.caretaker_vector.to(self.device) * batch.caretaker_mask.to(self.device),
                          batch.working_vector.to(self.device)], dim=-1)

    def speech_utterance_features(self, samples: List[dict]) -> torch.Tensor:
        """Numerical embeddings of genuine current and previous user words."""
        wte = self.model.get_input_embeddings()
        vectors = []
        for sample in samples:
            parts = []
            for name in ("question", "previous_question"):
                words = sample.get(name) or ""
                ids = self.tokenizer.encode(words, add_special_tokens=False)[-self.context.max_tokens:] if words else []
                vector = (wte(torch.tensor(ids, device=self.device)).mean(dim=0) if ids
                          else torch.zeros(self.d_model, device=self.device, dtype=wte.weight.dtype))
                parts.append(F.layer_norm(vector, (self.d_model,)))
            vectors.append(torch.cat(parts))
        return torch.stack(vectors)

    def speech_body_features(self, bodies: torch.Tensor) -> torch.Tensor:
        if bool(self.speech_readout.use_care_body_categories):
            # Brain-owned learned categories, never simulator answer labels.
            categories = F.one_hot(self.speech_start_head(bodies).argmax(-1), 3).to(bodies.dtype)
            return F.pad(torch.cat([categories, bodies], dim=-1), (0, 9))
        if bool(self.speech_readout.use_care_body_features):
            return self.speech_start_head[1](self.speech_start_head[0](bodies))
        return self.speech_body_conditioner[1](self.speech_body_conditioner[0](bodies))

    def _speech_referent_summary(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Attend from the dialogue state to the entity the dialogue names.

        Query: hidden (which has read the dialogue tokens). Keys: each
        perceived entity's cue one-hots. Values: each entity's full feature
        block (cues plus spatial). Returns a 64-dim summary of the named
        entity's features, or exactly zero when nothing is perceived.
        """
    def _speech_referent_details(
        self, hidden: torch.Tensor, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.max_entities
        s = self.speech_entity_stride
        if features.ndim == 2 and hidden.ndim == 3:
            features = features.unsqueeze(1).expand(-1, hidden.size(1), -1)
        blocks = features[..., 4:4 + m * s].unflatten(-1, (m, s))
        entity_mask = features[..., 4 + m * s:4 + m * s + m]
        keys = self.speech_referent_attention["key"](blocks[..., :8])
        values = self.speech_referent_attention["value"](blocks)
        query = self.speech_referent_attention["query"](hidden).unsqueeze(-2)
        raw_scores = (query @ keys.transpose(-1, -2)).squeeze(-2) / math.sqrt(keys.size(-1))
        mask = entity_mask
        while mask.dim() < raw_scores.dim():
            mask = mask.unsqueeze(1)
        masked_scores = raw_scores + (mask - 1.0) * 1e9
        attention = masked_scores.softmax(-1) * mask
        attended = (attention.unsqueeze(-2) @ values).squeeze(-2)
        summary = self.speech_referent_attention["out"](attended)
        q_n = F.normalize(query, dim=-1)
        k_n = F.normalize(keys, dim=-1)
        cos_sim = (q_n @ k_n.transpose(-1, -2)).squeeze(-2)
        masked_cos = torch.where(mask > 0.5, cos_sim, torch.full_like(cos_sim, -1.0))
        has_ent_exp = (mask.sum(dim=-1, keepdim=True) > 0.5).expand_as(cos_sim[..., :1])
        has_ent_f = has_ent_exp.to(hidden.dtype)
        max_cos = torch.where(
            has_ent_exp,
            masked_cos.max(dim=-1, keepdim=True).values,
            torch.full_like(has_ent_f, -1.0),
        )
        mean_cos = (masked_cos * mask).sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        match_stats = torch.cat([max_cos, mean_cos, has_ent_f], dim=-1)
        return summary, match_stats

    def _speech_referent_summary(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self._speech_referent_details(hidden, features)[0]

    def speech_memory_tensors(
        self, engrams_batch: List[List[Engram]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build padded [B, max_memories, 24] engram content tensor and [B, max_memories] mask."""
        bsz = len(engrams_batch)
        contents = torch.zeros(
            (bsz, self.max_retrieved_memories, 24), dtype=torch.float32, device=self.device
        )
        mask = torch.zeros(
            (bsz, self.max_retrieved_memories), dtype=torch.bool, device=self.device
        )
        for b_idx, engrams in enumerate(engrams_batch):
            for m_idx, engram in enumerate(engrams[:self.max_retrieved_memories]):
                contents[b_idx, m_idx] = engram.content.to_vector().to(self.device)
                mask[b_idx, m_idx] = True
        return contents, mask

    def _speech_memory_details(
        self,
        hidden: torch.Tensor,
        memory_contents: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (memory_summary, attended_raw_24d, has_memory_flag)."""
        width = self.speech_memory_attention["out"].out_features
        out_shape = hidden.shape[:-1] + (width,)
        raw_shape = hidden.shape[:-1] + (24,)
        flag_shape = hidden.shape[:-1] + (1,)
        if memory_contents is None or memory_contents.numel() == 0 or memory_mask is None:
            return hidden.new_zeros(out_shape), hidden.new_zeros(raw_shape), hidden.new_zeros(flag_shape)
        mem = memory_contents.to(self.device)
        m_mask = memory_mask.to(self.device).to(hidden.dtype)
        if not bool((m_mask > 0.5).any()):
            return hidden.new_zeros(out_shape), hidden.new_zeros(raw_shape), hidden.new_zeros(flag_shape)
        if mem.ndim == 2 and hidden.ndim == 3:
            mem = mem.unsqueeze(0).expand(hidden.size(0), -1, -1)
            m_mask = m_mask.unsqueeze(0).expand(hidden.size(0), -1)
        if hidden.ndim == 3 and mem.ndim == 3:
            mem = mem.unsqueeze(1).expand(-1, hidden.size(1), -1, -1)
            m_mask = m_mask.unsqueeze(1).expand(-1, hidden.size(1), -1)
        keys = self.speech_memory_attention["key"](mem)
        values = self.speech_memory_attention["value"](mem)
        query = self.speech_memory_attention["query"](hidden).unsqueeze(-2)
        scores = (query @ keys.transpose(-1, -2)).squeeze(-2) / math.sqrt(keys.size(-1))
        scores = scores + (m_mask - 1.0) * 1e9
        attention = scores.softmax(-1) * m_mask
        attended = (attention.unsqueeze(-2) @ values).squeeze(-2)
        raw_attended = (attention.unsqueeze(-2) @ mem).squeeze(-2)
        has_mem = (m_mask.sum(dim=-1, keepdim=True) > 0.5).to(hidden.dtype)
        return (
            self.speech_memory_attention["out"](attended) * has_mem,
            raw_attended * has_mem,
            has_mem,
        )

    def _speech_memory_summary(
        self,
        hidden: torch.Tensor,
        memory_contents: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return self._speech_memory_details(hidden, memory_contents, memory_mask)[0]

    def speech_logits(
        self,
        hidden: torch.Tensor,
        features: torch.Tensor,
        utterances: Optional[torch.Tensor] = None,
        memory_contents: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        working_vector: Optional[torch.Tensor] = None,
        shift_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        width = self.speech_readout_conditioner.weight.size(0)
        body_condition = self.speech_body_conditioner[2](self.speech_body_features(features[..., :4]))
        body_normed = F.layer_norm(body_condition, (width,))
        scene_normed = F.layer_norm(self.speech_readout_conditioner(features), (width,))
        if bool(self.speech_channel_gate.enabled):
            if hidden.ndim == 3 and features.ndim == 2:
                features_exp = features.unsqueeze(1).expand(-1, hidden.size(1), -1)
                body_normed = body_normed.unsqueeze(1)
                scene_normed = scene_normed.unsqueeze(1)
            else:
                features_exp = features
            mem_raw, mem_raw_24, has_mem_flag = self._speech_memory_details(
                hidden, memory_contents, memory_mask
            )
            if bool((has_mem_flag > 0.5).any()):
                mem_normed = torch.where(has_mem_flag > 0.5, F.layer_norm(mem_raw, (width,)), torch.zeros_like(mem_raw))
            else:
                mem_normed = torch.zeros_like(mem_raw)
            gates = torch.sigmoid(self.speech_channel_gate(hidden)).unflatten(-1, (3, width))
            fused = gates[..., 0, :] * body_normed + gates[..., 1, :] * scene_normed + gates[..., 2, :] * mem_normed
            referent_raw, ref_match = self._speech_referent_details(hidden, features)
            m = self.max_entities
            s = self.speech_entity_stride
            entity_mask = features[..., 4 + m * s:4 + m * s + m]
            has_ent = entity_mask.any(dim=-1, keepdim=True)
            if hidden.ndim == 3 and has_ent.ndim == 2:
                has_ent = has_ent.unsqueeze(1)
            referent = torch.where(has_ent, F.layer_norm(referent_raw, (width,)), torch.zeros_like(referent_raw))
            condition = F.layer_norm(fused, (width,)) + referent
            delta = self.speech_readout[2](self.speech_readout[1](self.speech_readout[0](hidden)))
            grounded = self.speech_ground_head[2](self.speech_ground_head[1](self.speech_ground_head[0](condition)))
            fusion_delta = hidden.new_zeros(hidden.shape)
            if bool(self.speech_ground_fusion_enabled):
                work_dim = self.speech_ground_fusion["s_proj"].in_features - (4 + (4 * m) + 3 + 16 + 1)
                if working_vector is None:
                    work_exp = hidden.new_zeros(hidden.shape[:-1] + (work_dim,))
                else:
                    wv = working_vector.to(device=hidden.device, dtype=hidden.dtype)
                    if hidden.ndim == 3 and wv.ndim == 2:
                        wv = wv.unsqueeze(1).expand(-1, hidden.size(1), -1)
                    work_exp = wv
                blocks_exp = features_exp[..., 4:4 + m * s].unflatten(-1, (m, s))
                mask_exp = features_exp[..., 4 + m * s:4 + m * s + m]
                spatial_scaled = (blocks_exp[..., 8:11] * 4.0) * mask_exp.unsqueeze(-1)
                mem_spatial_body_outcome = torch.cat(
                    [mem_raw_24[..., 8:11] * 4.0, mem_raw_24[..., 11:]],
                    dim=-1,
                )
                sensory_raw = torch.cat(
                    [
                        features_exp[..., :4],
                        spatial_scaled.flatten(-2),
                        mask_exp,
                        ref_match,
                        mem_spatial_body_outcome,
                        has_mem_flag,
                        work_exp,
                    ],
                    dim=-1,
                )
                q_h = torch.tanh(self.speech_ground_fusion["q_norm"](self.speech_ground_fusion["q_proj"](hidden)))
                s_h = torch.tanh(self.speech_ground_fusion["s_norm"](self.speech_ground_fusion["s_proj"](sensory_raw)))
                g_h = torch.sigmoid(self.speech_ground_fusion["gate_proj"](hidden))
                joint1 = F.gelu(
                    self.speech_ground_fusion["mix_norm"](
                        self.speech_ground_fusion["mix"](torch.cat([q_h * s_h, g_h * s_h, q_h], dim=-1))
                    )
                )
                joint = joint1 + F.gelu(self.speech_ground_fusion["mix2"](joint1))
                # Factorized attribute streams: shape stream never sees color; color stream never sees shape.
                shape_vec = torch.cat(
                    [
                        blocks_exp[..., :4].flatten(-2),
                        spatial_scaled.flatten(-2),
                        mask_exp,
                        mem_raw_24[..., :4],
                        has_mem_flag,
                    ],
                    dim=-1,
                )
                color_vec = torch.cat(
                    [
                        blocks_exp[..., 4:8].flatten(-2),
                        spatial_scaled.flatten(-2),
                        mask_exp,
                        mem_raw_24[..., 4:8],
                        has_mem_flag,
                    ],
                    dim=-1,
                )
                q_sh = torch.sigmoid(self.speech_ground_fusion["q_shape"](hidden))
                s_sh = torch.tanh(self.speech_ground_fusion["shape_norm"](self.speech_ground_fusion["s_shape"](shape_vec)))
                q_co = torch.sigmoid(self.speech_ground_fusion["q_color"](hidden))
                s_co = torch.tanh(self.speech_ground_fusion["color_norm"](self.speech_ground_fusion["s_color"](color_vec)))
                fusion_delta = (
                    self.speech_ground_fusion["out"](joint)
                    + self.speech_ground_fusion["out_shape"](q_sh * s_sh)
                    + self.speech_ground_fusion["out_color"](q_co * s_co)
                )
            if shift_scale is not None:
                shift_scale_val: Any = shift_scale
            elif bool(self.speech_shift_gate.enabled):
                shift_scale_val = torch.sigmoid(self.speech_shift_gate(hidden))
            else:
                shift_scale_val = 1.0
            return self.model.get_output_embeddings()(hidden + delta + shift_scale_val * (grounded + fusion_delta))

        # Legacy un-gated path preserved verbatim for backward compatibility.
        parts = [scene_normed, body_normed]
        if utterances is not None:
            parts.append(F.layer_norm(self.speech_utterance_conditioner(utterances), (width,)))
        condition = F.layer_norm(torch.stack(parts, dim=0).sum(dim=0), (width,))
        referent = F.layer_norm(self._speech_referent_summary(hidden, features), (width,))
        if hidden.ndim == 3:
            condition = condition.unsqueeze(1)
        condition = condition + referent
        delta = self.speech_readout[2](self.speech_readout[1](self.speech_readout[0](hidden)))
        grounded = self.speech_ground_head[2](self.speech_ground_head[1](self.speech_ground_head[0](condition)))
        return self.model.get_output_embeddings()(hidden + delta + grounded)

    def forward_speech_hidden(self, return_past: bool = False, **kwargs) -> Any:
        if not (bool(self.speech_readout.enabled) and bool(self.speech_attention_adapters.enabled)):
            out = self.model.base_model(**kwargs)
            return (out.last_hidden_state, getattr(out, "past_key_values", None)) if return_past else out.last_hidden_state
        if not len(self.speech_attention_adapters):
            raise ValueError("Speech attention adapters require a GPT-2 ancestor")
        hooks = []
        marker = object()
        token = _speech_adapter_call.set(marker)
        try:
            layers = self.model.base_model.h[-len(self.speech_attention_adapters):]
            for layer, adapter in zip(layers, self.speech_attention_adapters):
                hooks.append(layer.attn.c_attn.register_forward_hook(
                    lambda module, args, output, adapter=adapter: (
                        output + adapter(args[0]) if _speech_adapter_call.get() is marker else output
                    )
                ))
            out = self.model.base_model(**kwargs)
            return (out.last_hidden_state, getattr(out, "past_key_values", None)) if return_past else out.last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
            _speech_adapter_call.reset(token)

    @torch.no_grad()
    def generate_grounded_speech(
        self,
        observation: Observation,
        max_new_tokens: int = 16,
        temperature: float = 0.7,
        top_k: int = 40,
        explicit_memories: Optional[List[Any]] = None,
        current_question: Optional[str] = None,
        previous_question: Optional[str] = None,
    ) -> str:
        """Generate experimental speech conditioned on the multimodal prefix.

        Catalog MVP checkpoints have no supervised speech objective. Explicit
        experimental checkpoints can carry trained speech queries/readouts;
        their metadata and evaluations determine the supported vocabulary.
        """
        if self.tokenizer is None:
            return ""

        batch = self.encoder.encode([observation])

        # 2. Episodic memories
        mem_embeds = None
        mem_mask = None
        active_memories: List[Any] = []
        if explicit_memories is not None and len(explicit_memories) > 0:
            active_memories = list(explicit_memories)
            mem_embeds, mem_mask = self.memory_projector.project_engrams(
                [active_memories], max_memories=self.max_retrieved_memories, device=self.device
            )
        elif self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(
                q_key, top_k=self.max_retrieved_memories, min_similarity=self.memory_min_similarity, current_tick=observation.tick, reinforce=False
            )
            if retrieved:
                active_memories = [e for e, _ in retrieved]
                mem_embeds, mem_mask = self.memory_projector.project_engrams(
                    [active_memories], max_memories=self.max_retrieved_memories, device=self.device
                )

        inputs_embeds, attn_mask, positions = self.build_prefix_inputs(
            batch, self.context.to_tensor(self.device),
            memory_embeds=mem_embeds, memory_mask=mem_mask, query_type="speech",
        )
        wte = self.model.get_input_embeddings()

        generated_tokens = []
        speech_enabled = bool(self.speech_readout.enabled)
        speech_features = self.speech_features(batch) if speech_enabled else None
        utterance_features = self.speech_utterance_features([
            {"question": current_question, "previous_question": previous_question}
        ]) if speech_enabled else None
        if speech_enabled and bool(self.speech_channel_gate.enabled) and active_memories:
            mem_contents, speech_mem_mask = self.speech_memory_tensors([active_memories])
        else:
            mem_contents, speech_mem_mask = None, None

        past_key_values = None
        turn_shift_scale: Optional[torch.Tensor] = None
        step_embeds = inputs_embeds
        step_positions = positions
        for step in range(max_new_tokens):
            fwd_kwargs: Dict[str, Any] = {
                "inputs_embeds": step_embeds,
                "attention_mask": attn_mask,
                "position_ids": step_positions,
            }
            if past_key_values is not None:
                fwd_kwargs["past_key_values"] = past_key_values
                fwd_kwargs["use_cache"] = True
            elif step == 0:
                fwd_kwargs["use_cache"] = True
            if speech_enabled:
                hidden_seq, past_key_values = self.forward_speech_hidden(return_past=True, **fwd_kwargs)
                last_hid = hidden_seq[:, -1, :]
                if bool(self.speech_shift_gate.enabled) and turn_shift_scale is None:
                    turn_shift_scale = torch.sigmoid(self.speech_shift_gate(last_hid))
                next_token_logits = self.speech_logits(
                    last_hid,
                    speech_features,
                    utterance_features,
                    memory_contents=mem_contents,
                    memory_mask=speech_mem_mask,
                    working_vector=batch.working_vector,
                    shift_scale=turn_shift_scale,
                )
            else:
                out = self.model(**fwd_kwargs)
                past_key_values = getattr(out, "past_key_values", None)
                next_token_logits = out.logits[:, -1, :]  # [1, vocab_size]
            starts = self.speech_start_head.token_ids
            if step == 0 and bool((starts >= 0).all()):
                body_logits = self.speech_start_head(batch.body_vector.to(self.device))
                if bool(self.speech_start_head.vocabulary_only):
                    # Explicit small-vocabulary neural readout. The first word
                    # is classified from body inputs; the LM completes it.
                    next_token_logits = torch.full_like(next_token_logits, -float("inf"))
                    next_token_logits[:, starts] = body_logits
                else:
                    next_token_logits = next_token_logits.clone()
                    next_token_logits[:, starts] += body_logits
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
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)], dim=1)
            if past_key_values is not None:
                step_embeds = tok_emb
                step_positions = step_positions[:, -1:] + 1
            else:
                inputs_embeds = torch.cat([inputs_embeds, tok_emb], dim=1)
                positions = torch.cat([positions, positions[:, -1:] + 1], dim=1)
                step_embeds = inputs_embeds
                step_positions = positions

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
        self._cached_ancestor_hash = None
        self.checkpoint_identity = None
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
            "ancestor_revision": self.ancestor_revision,
            "supported_verbs": [v.value for v in self.supported_verbs],
            "has_speech_query": self.has_speech_query,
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
            "speech_body_query": {k: v.cpu() for k, v in self.speech_body_query.state_dict().items()},
            "speech_start_head": {k: v.cpu() for k, v in self.speech_start_head.state_dict().items()},
            "speech_readout": {k: v.cpu() for k, v in self.speech_readout.state_dict().items()},
            "speech_readout_conditioner": {k: v.cpu() for k, v in self.speech_readout_conditioner.state_dict().items()},
            "speech_body_conditioner": {k: v.cpu() for k, v in self.speech_body_conditioner.state_dict().items()},
            "speech_attention_adapters": {k: v.cpu() for k, v in self.speech_attention_adapters.state_dict().items()},
            "speech_utterance_conditioner": {k: v.cpu() for k, v in self.speech_utterance_conditioner.state_dict().items()},
            "speech_ground_head": {k: v.cpu() for k, v in self.speech_ground_head.state_dict().items()},
            "speech_referent_attention": {k: v.cpu() for k, v in self.speech_referent_attention.state_dict().items()},
            "speech_memory_attention": {k: v.cpu() for k, v in self.speech_memory_attention.state_dict().items()},
            "speech_channel_gate": {k: v.cpu() for k, v in self.speech_channel_gate.state_dict().items()},
            "speech_ground_fusion": {k: v.cpu() for k, v in self.speech_ground_fusion.state_dict().items()},
            "speech_ground_fusion_enabled": self.speech_ground_fusion_enabled.data.cpu(),
            "speech_shift_gate": {k: v.cpu() for k, v in self.speech_shift_gate.state_dict().items()},
            "null_target_logit": self.null_target_logit.data.cpu(),
            "metadata": extra_meta or {},
        }
        torch.save(payload, path)

    def load_bridge_checkpoint(
        self, filepath: str | Path, map_location: Optional[str | torch.device] = None
    ) -> None:
        """Validate the entire bridge before applying historical migrations or weights."""
        from mochi.checkpoints import CHECKPOINT_CATALOG, checkpoint_identity
        import io

        # Hash and deserialize one captured byte snapshot. A concurrent atomic
        # replacement of the path must not attest different bytes than we load.
        content = Path(filepath).read_bytes()
        identity = checkpoint_identity(filepath, content=content)
        state = torch.load(io.BytesIO(content), map_location=map_location or self.device, weights_only=True)
        if not isinstance(state, dict) or not state:
            raise ValueError("Invalid checkpoint: expected nonempty dictionary; empty payload")
        modules = ("body_projector", "entity_projector", "caretaker_projector", "working_projector",
                   "memory_projector", "verb_head", "target_query_proj", "target_entity_proj")
        if not isinstance(state.get("verb_head"), dict):
            # Historical full state dictionaries must contain the complete bridge, too.
            flat = state
            state = {name: {k[len(name)+1:]: v for k,v in flat.items() if k.startswith(name+".")}
                     for name in modules}
            state.update({k: flat[k] for k in ("action_query_embed", "speech_query_embed", "null_target_logit",
                          "ancestor_model_name", "ancestor_hash", "ancestor_revision", "supported_verbs") if k in flat})
            body_query = {k[len("speech_body_query."):]: v for k, v in flat.items() if k.startswith("speech_body_query.")}
            if body_query:
                state["speech_body_query"] = body_query
            start_head = {k[len("speech_start_head."):]: v for k, v in flat.items() if k.startswith("speech_start_head.")}
            if start_head:
                state["speech_start_head"] = start_head
            readout = {k[len("speech_readout."):]: v for k, v in flat.items() if k.startswith("speech_readout.")}
            if readout:
                state["speech_readout"] = readout
            conditioner = {k[len("speech_readout_conditioner."):]: v for k, v in flat.items() if k.startswith("speech_readout_conditioner.")}
            if conditioner:
                state["speech_readout_conditioner"] = conditioner
            body_conditioner = {k[len("speech_body_conditioner."):]: v for k, v in flat.items() if k.startswith("speech_body_conditioner.")}
            if body_conditioner:
                state["speech_body_conditioner"] = body_conditioner
            attention = {k[len("speech_attention_adapters."):]: v for k, v in flat.items() if k.startswith("speech_attention_adapters.")}
            if attention:
                state["speech_attention_adapters"] = attention
            utterance = {k[len("speech_utterance_conditioner."):]: v for k, v in flat.items() if k.startswith("speech_utterance_conditioner.")}
            if utterance:
                state["speech_utterance_conditioner"] = utterance
            ground = {k[len("speech_ground_head."):]: v for k, v in flat.items() if k.startswith("speech_ground_head.")}
            if ground:
                state["speech_ground_head"] = ground
            referent = {k[len("speech_referent_attention."):]: v for k, v in flat.items() if k.startswith("speech_referent_attention.")}
            if referent:
                state["speech_referent_attention"] = referent
            mem_attn = {k[len("speech_memory_attention."):]: v for k, v in flat.items() if k.startswith("speech_memory_attention.")}
            if mem_attn:
                state["speech_memory_attention"] = mem_attn
            chan_gate = {k[len("speech_channel_gate."):]: v for k, v in flat.items() if k.startswith("speech_channel_gate.")}
            if chan_gate:
                state["speech_channel_gate"] = chan_gate
            fusion = {k[len("speech_ground_fusion."):]: v for k, v in flat.items() if k.startswith("speech_ground_fusion.")}
            if fusion:
                state["speech_ground_fusion"] = fusion
            shift_gate = {k[len("speech_shift_gate."):]: v for k, v in flat.items() if k.startswith("speech_shift_gate.")}
            if shift_gate:
                state["speech_shift_gate"] = shift_gate
        missing = [k for k in (*modules, "action_query_embed", "null_target_logit") if k not in state]
        missing += [name for name in modules if not state.get(name)]
        if missing:
            raise ValueError(f"Incomplete bridge checkpoint: missing required modules: {missing}")
        if "ancestor_model_name" not in state or "ancestor_hash" not in state:
            raise ValueError("Checkpoint identity missing ancestor name/hash")
        expected_name = state["ancestor_model_name"]
        if expected_name != self.model_name:
            if expected_name == "custom-config":
                raise ValueError("Checkpoint was trained with mock 'custom-config'; cannot load on production brain")
            if self.model_name == "custom-config":
                raise ValueError("Production checkpoint cannot be loaded on custom-config test brain")
            raise ValueError(f"CRITICAL MISMATCH: ancestor {expected_name!r} != {self.model_name!r}")
        if self.model_name != "custom-config" and state["ancestor_hash"] != self.get_ancestor_hash():
            raise ValueError("CRITICAL ANCESTOR HASH MISMATCH: checkpoint identity differs")
        spec = CHECKPOINT_CATALOG.get(identity["checkpoint_id"])
        expected_revision = state.get("ancestor_revision", spec.expected_ancestor_revision if spec else None)
        if expected_revision is None and self.model_name != "custom-config":
            raise ValueError("Checkpoint identity missing ancestor revision for unpublished artifact")
        if expected_revision is not None and expected_revision != self.ancestor_revision:
            raise ValueError("Checkpoint identity ancestor revision mismatch")

        # Content: 11 observable cues, 4 body values, 5 old verbs -> 6 new verbs,
        # then 3 outcome values. Insert PUSH at column 19; move WAIT to column 20.
        mp = dict(state["memory_projector"])
        old = mp.get("proj.weight")
        if isinstance(old, torch.Tensor) and old.shape[1] == 23:
            mp["proj.weight"] = torch.cat((old[:, :19], torch.zeros_like(old[:, :1]), old[:, 19:]), dim=1)
        state["memory_projector"] = mp
        vh = dict(state["verb_head"])
        historical = isinstance(vh.get("weight"), torch.Tensor) and vh["weight"].shape[0] == 5
        if historical:
            vh["weight"] = torch.cat((vh["weight"][:4], torch.zeros_like(vh["weight"][:1]), vh["weight"][4:]), dim=0)
            vh["bias"] = torch.cat((vh["bias"][:4], torch.full_like(vh["bias"][:1], -10000), vh["bias"][4:]), dim=0)
        state["verb_head"] = vh
        capabilities = state.get("supported_verbs", [v.value for v in ActionVerb if not historical or v != ActionVerb.PUSH])
        supported = [ActionVerb(v) for v in capabilities]
        if not supported or (historical and ActionVerb.PUSH in supported):
            raise ValueError("Invalid historical action capabilities")

        # Strict keys, dimensions, dtypes, finite numbers: a late failure must not leave
        # earlier modules applied and the rest randomly initialized.
        if "speech_body_query" in state:
            payload = state["speech_body_query"]
            if isinstance(payload, dict) and set(payload) == {"weight"}:
                old_weight = payload["weight"]
                reference = self.speech_body_query[2].weight
                if (not isinstance(old_weight, torch.Tensor) or old_weight.shape != (self.d_model, 4)
                        or old_weight.dtype != reference.dtype or not torch.isfinite(old_weight).all()):
                    raise ValueError("Incompatible bridge tensor speech_body_query.weight")
                # Lossless on the bounded [0,1] BodyState domain: four identity
                # ReLU units carry the old linear map; spare units start inactive
                # at the output and retain seeded inputs for future training.
                converted = {k: v.detach().clone() for k, v in self.speech_body_query.state_dict().items()}
                converted["0.weight"][:4].zero_()
                converted["0.weight"][:4, :4] = torch.eye(4, dtype=reference.dtype, device=reference.device)
                converted["0.bias"][:4].zero_()
                converted["2.weight"].zero_()
                converted["2.weight"][:, :4] = old_weight.to(reference.device)
                state["speech_body_query"] = converted
            modules += ("speech_body_query",)
        if "speech_start_head" in state:
            if isinstance(state["speech_start_head"], dict):
                state["speech_start_head"] = dict(state["speech_start_head"])
                state["speech_start_head"].setdefault("vocabulary_only", torch.tensor(False))
            modules += ("speech_start_head",)
        if "speech_readout" in state:
            if isinstance(state["speech_readout"], dict):
                state["speech_readout"] = dict(state["speech_readout"])
                state["speech_readout"].setdefault("use_text_query", torch.tensor(False))
                state["speech_readout"].setdefault("use_care_body_features", torch.tensor(False))
                state["speech_readout"].setdefault("use_care_body_categories", torch.tensor(False))
            modules += ("speech_readout",)
        if "speech_readout_conditioner" in state:
            modules += ("speech_readout_conditioner",)
        if "speech_body_conditioner" in state:
            modules += ("speech_body_conditioner",)
        if "speech_attention_adapters" in state:
            modules += ("speech_attention_adapters",)
        if "speech_utterance_conditioner" in state:
            modules += ("speech_utterance_conditioner",)
        if "speech_ground_head" in state:
            modules += ("speech_ground_head",)
        if "speech_referent_attention" in state:
            modules += ("speech_referent_attention",)
        if "speech_memory_attention" in state:
            modules += ("speech_memory_attention",)
        if "speech_channel_gate" in state:
            modules += ("speech_channel_gate",)
        if "speech_ground_fusion" in state:
            modules += ("speech_ground_fusion",)
        if "speech_shift_gate" in state:
            modules += ("speech_shift_gate",)
        for name in modules:
            expected = getattr(self, name).state_dict()
            payload = state[name]
            if not isinstance(payload, dict) or set(payload) != set(expected):
                raise ValueError(f"Incomplete or incompatible {name} keys")
            for key, tensor in payload.items():
                reference = expected[key]
                if not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape or tensor.dtype != reference.dtype or not torch.isfinite(tensor).all():
                    raise ValueError(f"Incompatible bridge tensor {name}.{key}")
        if "speech_readout" in state and (bool(state["speech_readout"]["use_care_body_features"])
                                         or bool(state["speech_readout"]["use_care_body_categories"])):
            if not all(name in state for name in ("speech_start_head", "speech_body_conditioner")):
                raise ValueError("Care body features require the body classifier and conditioner")
        self._validate_speech_start_tokens(state)
        for name in ("action_query_embed", "null_target_logit", "speech_query_embed"):
            if name not in state and name == "speech_query_embed":
                continue
            tensor = state[name]; reference = getattr(self, name)
            if not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape or tensor.dtype != reference.dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Incompatible bridge tensor {name}")
        for name in modules:
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            if "speech_body_query" not in state:
                self.speech_body_query[2].weight.zero_()
            if "speech_start_head" not in state:
                self.speech_start_head[2].weight.zero_()
                self.speech_start_head[2].bias.zero_()
                self.speech_start_head.token_ids.fill_(-1)
                self.speech_start_head.vocabulary_only.fill_(False)
            if "speech_readout" not in state:
                self.speech_readout.enabled.fill_(False)
                self.speech_readout.use_text_query.fill_(False)
                self.speech_readout.use_care_body_features.fill_(False)
                self.speech_readout.use_care_body_categories.fill_(False)
                self.speech_readout[2].weight.zero_()
                self.speech_readout[2].bias.zero_()
            if "speech_readout_conditioner" not in state:
                self.speech_readout_conditioner.weight.zero_()
            if "speech_body_conditioner" not in state:
                self.speech_body_conditioner[2].weight.zero_()
                self.speech_body_conditioner[2].bias.zero_()
            if "speech_attention_adapters" not in state:
                self.speech_attention_adapters.enabled.fill_(False)
                for adapter in self.speech_attention_adapters:
                    adapter[1].weight.zero_()
            if "speech_utterance_conditioner" not in state:
                self.speech_utterance_conditioner.weight.zero_()
            if "speech_ground_head" not in state:
                # Legacy checkpoints predate the grounded bias head; a zero
                # output layer makes its contribution exactly zero, so their
                # speech logits are bit-identical to before the head existed.
                self.speech_ground_head[2].weight.zero_()
            if "speech_referent_attention" not in state:
                self.speech_referent_attention["out"].weight.zero_()
            if "speech_memory_attention" not in state:
                self.speech_memory_attention["out"].weight.zero_()
            if "speech_channel_gate" not in state:
                self.speech_channel_gate.enabled.fill_(False)
            if "speech_ground_fusion" not in state:
                self.speech_ground_fusion["out"].weight.zero_()
                self.speech_ground_fusion_enabled.fill_(False)
            if "speech_shift_gate" not in state:
                self.speech_shift_gate.enabled.fill_(False)
            for name in ("action_query_embed", "null_target_logit", "speech_query_embed", "speech_ground_fusion_enabled"):
                if name in state:
                    getattr(self, name).copy_(state[name].to(self.device))
        self.supported_verbs = supported
        self.has_speech_query = "speech_query_embed" in state and state.get("has_speech_query", True)
        self.checkpoint_identity = identity
        self.eval()

    def load_speech_adapter(self, adapter_path: str | Path) -> None:
        """Load grounded speech-overlay weights without modifying motor/bridge identity."""
        path = Path(adapter_path)
        if not path.exists():
            raise FileNotFoundError(f"Speech adapter not found at '{path}'")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError(f"Invalid speech adapter payload at '{path}'")
        payload = state["model"] if isinstance(state.get("model"), dict) else state
        if not payload:
            raise ValueError(f"Empty speech adapter payload at '{path}'")
        self.load_state_dict(payload, strict=False)
        if not any(k.startswith("speech_ground_fusion.") for k in payload):
            with torch.no_grad():
                self.speech_ground_fusion["out"].weight.zero_()
                self.speech_ground_fusion_enabled.fill_(False)
        if not any(k.startswith("speech_shift_gate.") for k in payload):
            with torch.no_grad():
                self.speech_shift_gate.enabled.fill_(False)
        self.eval()

    def load_motor_adapter(self, adapter_path: str | Path) -> Dict[str, Any]:
        """Load CPU motor foraging adapter overlay without mutating bridge or speech."""
        meta = self.motor_adapter.load_checkpoint(adapter_path)
        self.motor_adapter.to(self.device)
        self.motor_adapter_path = str(Path(adapter_path))
        self.eval()
        return meta

    def _validate_speech_start_tokens(self, state: dict) -> None:
        if "speech_start_head" not in state:
            return
        ids = state["speech_start_head"]["token_ids"]
        disabled = bool((ids == -1).all())
        valid = bool(((ids >= 0) & (ids < self.model.config.vocab_size)).all()) and len(ids.unique()) == 3
        if not (disabled or valid):
            raise ValueError("Incompatible speech_start_head.token_ids")
        if bool(state["speech_start_head"]["vocabulary_only"]) and disabled:
            raise ValueError("Vocabulary-only speech requires valid start token IDs")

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
                memories=[[] if disable_memory else (s.retrieved_memories or [])],
                observations=[s.observation],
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


def _read_checkpoint_bytes(path: str | Path) -> bytes:
    """Single filesystem read for historical checkpoint loading.

    The loader captures the file exactly once and derives identity, payload,
    and provenance from that one snapshot, so a path replaced between
    verification and deserialization cannot make the loader verify bytes A
    and apply bytes B.
    """
    return Path(path).read_bytes()


def load_historical_bridge_checkpoint(brain: "MochiCausalBrain", path: str | Path) -> None:
    """Load a historical bridge checkpoint for re-measurement or data collection.

    Historical artifacts (pre-caretaker/pre-working-state era, 5-verb
    vocabulary) carry no ``ancestor_revision`` and cannot pass the strict
    production loader, which refuses to invent revisions for unpublished
    artifacts. This loader keeps every check that can still be made honestly:

    - the file is read EXACTLY ONCE; identity verification, deserialization,
      and provenance all derive from that single captured byte snapshot, so
      a replaced path cannot be verified as one artifact and loaded as
      another;
    - a file carrying a catalogue-reserved canonical filename must match its
      trusted digest (no side-door for substituted canonical artifacts);
    - ``ancestor_model_name`` must match the live brain's ancestor;
    - ``ancestor_hash`` must match the live ancestor's computed hash
      (historical payloads may store the full 64-char digest while
      ``get_ancestor_hash`` returns its 16-char prefix);
    - all era-essential modules and query parameters must be present; only
      the documented later additions (``caretaker_projector``,
      ``working_projector``, ``speech_query_embed``) may be absent;
    - capabilities are resolved, validated, and converted BEFORE any
      mutation: unknown or empty capability sets raise without touching
      weights, identity, or provenance;
    - every payload tensor is preflighted against the live module (exact key
      set, shape, dtype, finiteness) BEFORE anything is applied, so ANY
      failed load - schema, capability, or tensor - leaves the brain
      bit-identical, including its previous checkpoint identity;
    - the historical 5-verb -> 6-verb migrations (PUSH row sentinel and the
      23-dim memory-content column) replicate ``load_bridge_checkpoint``,
      including rejection of contradictory historical PUSH capabilities.

    A successful load INVALIDATES ``brain.checkpoint_identity``: a layout
    port must never inherit an earlier strict load's exact-continuation
    attestation. Provenance for research use is recorded separately in
    ``brain.historical_checkpoint_provenance`` (source digest of the
    captured bytes, schema, migrations, seeded-init modules) and is prepared
    before mutation.

    Modules absent from the artifact stay at their (seeded) initialization.
    For artifacts that predate the working/caretaker prefix tokens this is a
    layout port, not a faithful re-instantiation: the current architecture
    always emits those tokens, shifting later positions. Measured behavior
    therefore differs from the artifact's native era; use only for
    re-measurement, comparison, or rollout collection where the positional
    drift is acceptable and documented.
    """
    import io

    from mochi.checkpoints import checkpoint_identity

    path = Path(path)

    # ONE captured byte snapshot for identity, payload, and provenance.
    content = _read_checkpoint_bytes(path)
    # No side-door for substituted canonical artifacts: a reserved filename
    # must carry its trusted catalogue digest (computed from the captured
    # bytes, not a re-read).
    identity = checkpoint_identity(path, content=content)
    import hashlib

    source_sha256 = hashlib.sha256(content).hexdigest()

    state = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid historical bridge checkpoint: {path}")

    expected_name = state.get("ancestor_model_name")
    if expected_name != brain.model_name:
        raise ValueError(
            f"Historical checkpoint ancestor mismatch for {path}: {expected_name!r} != {brain.model_name!r}"
        )
    if brain.model_name != "custom-config":
        stored_hash = str(state.get("ancestor_hash", ""))
        live_hash = brain.get_ancestor_hash()
        if stored_hash != live_hash and not stored_hash.startswith(live_hash):
            raise ValueError(
                f"Historical checkpoint ancestor hash mismatch for {path}: {stored_hash!r} vs {live_hash!r}"
            )

    era_essential_modules = (
        "body_projector", "entity_projector", "memory_projector",
        "verb_head", "target_query_proj", "target_entity_proj",
    )
    later_optional_modules = ("caretaker_projector", "working_projector", "speech_body_query", "speech_start_head", "speech_readout", "speech_readout_conditioner", "speech_body_conditioner", "speech_attention_adapters", "speech_utterance_conditioner")
    era_essential_params = ("action_query_embed", "null_target_logit")
    later_optional_params = ("speech_query_embed",)

    missing_essential = [m for m in era_essential_modules if m not in state]
    missing_essential += [p for p in era_essential_params if p not in state]
    if missing_essential:
        raise ValueError(
            f"Historical checkpoint {path.name} is missing era-essential modules: {missing_essential}. "
            "A truncated artifact must not be accepted as a trained historical controller."
        )

    # 5-verb -> 6-verb migrations, mirroring load_bridge_checkpoint. Applied
    # to copies; the preflight below validates the migrated tensors.
    migrations_applied: list = []
    payload: dict = {k: v for k, v in state.items()}
    if isinstance(payload.get("speech_start_head"), dict):
        payload["speech_start_head"] = dict(payload["speech_start_head"])
        payload["speech_start_head"].setdefault("vocabulary_only", torch.tensor(False))
    if isinstance(payload.get("speech_readout"), dict):
        payload["speech_readout"] = dict(payload["speech_readout"])
        payload["speech_readout"].setdefault("use_text_query", torch.tensor(False))
        payload["speech_readout"].setdefault("use_care_body_features", torch.tensor(False))
        payload["speech_readout"].setdefault("use_care_body_categories", torch.tensor(False))

    mp = dict(payload["memory_projector"])
    old_mp = mp.get("proj.weight")
    if isinstance(old_mp, torch.Tensor) and old_mp.shape[1] == 23:
        mp["proj.weight"] = torch.cat((old_mp[:, :19], torch.zeros_like(old_mp[:, :1]), old_mp[:, 19:]), dim=1)
        payload["memory_projector"] = mp
        migrations_applied.append("memory_projector:23to24")

    vh = dict(payload["verb_head"])
    historical = isinstance(vh.get("weight"), torch.Tensor) and vh["weight"].shape[0] == 5
    if historical:
        vh["weight"] = torch.cat((vh["weight"][:4], torch.zeros_like(vh["weight"][:1]), vh["weight"][4:]), dim=0)
        vh["bias"] = torch.cat((vh["bias"][:4], torch.full_like(vh["bias"][:1], -10000), vh["bias"][4:]), dim=0)
        payload["verb_head"] = vh
        migrations_applied.append("verb_head:5to6")

    # Resolve, validate, and convert capabilities BEFORE any mutation.
    supported_verbs_raw = payload.get("supported_verbs")
    if supported_verbs_raw is None:
        supported_verbs_raw = [v.value for v in ActionVerb if not historical or v != ActionVerb.PUSH]
    if not isinstance(supported_verbs_raw, (list, tuple)) or len(supported_verbs_raw) == 0:
        raise ValueError(f"Invalid historical action capabilities in {path}: {supported_verbs_raw!r}")
    try:
        supported_verbs = [ActionVerb(v) for v in supported_verbs_raw]
    except ValueError as err:
        raise ValueError(
            f"Invalid historical action capabilities in {path}: {supported_verbs_raw!r}"
        ) from err
    if historical and ActionVerb.PUSH in supported_verbs:
        raise ValueError(f"Invalid historical action capabilities in {path}: 5-verb payload declares PUSH")

    # Preflight every tensor against the live brain BEFORE any mutation:
    # exact key sets, shapes, dtypes, finiteness. A failure here leaves the
    # brain bit-identical, including its previous identity and provenance.
    present_modules = [m for m in era_essential_modules + later_optional_modules if m in payload]
    for mod_name in present_modules:
        expected = getattr(brain, mod_name).state_dict()
        module_payload = payload[mod_name]
        if not isinstance(module_payload, dict) or set(module_payload) != set(expected):
            raise ValueError(f"Incomplete or incompatible historical {mod_name} keys in {path}")
        for key, tensor in module_payload.items():
            reference = expected[key]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != reference.shape
                or tensor.dtype != reference.dtype
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"Incompatible historical tensor {mod_name}.{key} in {path}")

    if "speech_readout" in payload and (bool(payload["speech_readout"]["use_care_body_features"])
                                        or bool(payload["speech_readout"]["use_care_body_categories"])):
        if not all(name in payload for name in ("speech_start_head", "speech_body_conditioner")):
            raise ValueError("Care body features require the body classifier and conditioner")
    brain._validate_speech_start_tokens(payload)
    for p_name in era_essential_params + later_optional_params:
        if p_name not in payload:
            continue
        tensor = payload[p_name]
        reference = getattr(brain, p_name)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != reference.shape
            or tensor.dtype != reference.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Incompatible historical tensor {p_name} in {path}")

    seeded_init_modules = [m for m in later_optional_modules if m not in payload]
    seeded_init_modules += [p for p in later_optional_params if p not in payload]

    # Provenance is prepared from the captured snapshot before mutation.
    provenance = {
        "source_path": str(path),
        "source_sha256": source_sha256,
        "resolved_checkpoint_id": identity.get("checkpoint_id"),
        "schema": "historical-5verb" if historical else "current-layout",
        "migrations_applied": migrations_applied,
        "modules_from_seeded_init": seeded_init_modules,
    }

    # All checks passed: apply.
    for mod_name in present_modules:
        getattr(brain, mod_name).load_state_dict(payload[mod_name])

    with torch.no_grad():
        if "speech_body_query" not in payload:
            brain.speech_body_query[2].weight.zero_()
        if "speech_start_head" not in payload:
            brain.speech_start_head[2].weight.zero_()
            brain.speech_start_head[2].bias.zero_()
            brain.speech_start_head.token_ids.fill_(-1)
            brain.speech_start_head.vocabulary_only.fill_(False)
        if "speech_readout" not in payload:
            brain.speech_readout.enabled.fill_(False)
            brain.speech_readout.use_text_query.fill_(False)
            brain.speech_readout.use_care_body_features.fill_(False)
            brain.speech_readout.use_care_body_categories.fill_(False)
            brain.speech_readout[2].weight.zero_()
            brain.speech_readout[2].bias.zero_()
        if "speech_readout_conditioner" not in payload:
            brain.speech_readout_conditioner.weight.zero_()
        if "speech_body_conditioner" not in payload:
            brain.speech_body_conditioner[2].weight.zero_()
            brain.speech_body_conditioner[2].bias.zero_()
        if "speech_attention_adapters" not in payload:
            brain.speech_attention_adapters.enabled.fill_(False)
            for adapter in brain.speech_attention_adapters:
                adapter[1].weight.zero_()
        if "speech_utterance_conditioner" not in payload:
            brain.speech_utterance_conditioner.weight.zero_()
        if "speech_memory_attention" not in payload:
            brain.speech_memory_attention["out"].weight.zero_()
        if "speech_channel_gate" not in payload:
            brain.speech_channel_gate.enabled.fill_(False)
        if "speech_ground_fusion" not in payload:
            brain.speech_ground_fusion["out"].weight.zero_()
            brain.speech_ground_fusion_enabled.fill_(False)
        if "speech_shift_gate" not in payload:
            brain.speech_shift_gate.enabled.fill_(False)
        for p_name in era_essential_params + later_optional_params:
            if p_name in payload:
                getattr(brain, p_name).copy_(payload[p_name])

    brain.supported_verbs = supported_verbs
    brain.has_speech_query = "speech_query_embed" in payload and payload.get("has_speech_query", True)

    # A layout port never inherits a strict load's exact-continuation
    # attestation; record research provenance separately instead.
    brain.checkpoint_identity = None
    brain.historical_checkpoint_provenance = provenance
    print(
        f"[historical-load] {path.name}: 5-verb-era={historical}, "
        f"modules filled from seeded init: {seeded_init_modules or 'none'}, "
        f"identity invalidated (layout port)"
    )
    brain.eval()

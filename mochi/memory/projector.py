"""Neural projector mapping episodic memory latents into causal LM prefix slots."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from mochi.memory.engram import Engram


class MemoryPrefixProjector(nn.Module):
    """Projects retrieved engram content vectors into Transformer prefix embeddings.

    Maintains explicit architectural separation between current sensory perception
    and retrieved past episodic memories via dedicated linear projection and slot bias.
    """

    def __init__(self, d_model: int, content_dim: int = 23) -> None:
        super().__init__()
        self.d_model = d_model
        self.content_dim = content_dim

        self.proj = nn.Linear(content_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

        # Learned slot type bias to distinguish [MEMORY] prefix slots from [ENTITY] perception
        self.memory_type_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, content_vectors: torch.Tensor) -> torch.Tensor:
        """Project content vectors to embedding space.

        Args:
            content_vectors: Tensor of shape [B, K, content_dim].

        Returns:
            Tensor of shape [B, K, d_model].
        """
        if content_vectors.size(1) == 0:
            bsz = content_vectors.size(0)
            return torch.empty((bsz, 0, self.d_model), device=content_vectors.device)

        projected = self.norm(self.proj(content_vectors))
        return projected + self.memory_type_embed

    def project_engrams(
        self,
        engrams_batch: List[List[Engram]],
        max_memories: int = 4,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert lists of retrieved engrams into batched prefix embeddings and mask.

        Returns:
            Tuple of:
                memory_embeds: [B, max_memories, d_model]
                memory_mask: [B, max_memories] (bool tensor where True = valid memory)
        """
        bsz = len(engrams_batch)
        content_tensors = torch.zeros(
            (bsz, max_memories, self.content_dim), dtype=torch.float32, device=device
        )
        memory_mask = torch.zeros((bsz, max_memories), dtype=torch.bool, device=device)

        for b_idx, engrams in enumerate(engrams_batch):
            for m_idx, engram in enumerate(engrams[:max_memories]):
                content_tensors[b_idx, m_idx] = engram.content.to_vector().to(device)
                memory_mask[b_idx, m_idx] = True

        embeds = self.forward(content_tensors)
        return embeds, memory_mask

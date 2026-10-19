"""Supervised trainer for frozen-ancestor sensorimotor grounding."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mochi.actions.schema import ActionVerb
from mochi.brain.causal import MochiCausalBrain
from mochi.grounding.dataset import GroundingSample


class SensorimotorTrainer:
    """Supervised training harness for grounding sensorimotor interfaces onto a frozen causal LM."""

    def __init__(
        self,
        brain: MochiCausalBrain,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        self.brain = brain
        self.device = brain.device
        self.lr = lr
        self.weight_decay = weight_decay

        # 1. Enforce strict freezing of the ancestral causal LM
        self._freeze_ancestor()

        # 2. Record backbone fingerprint to verify bit-identical invariance post-training
        self._ancestor_snapshot = self._compute_backbone_fingerprint()

        # 3. Collect trainable bridge parameters
        self.trainable_params = self._get_trainable_parameters()
        self.optimizer = torch.optim.AdamW(
            self.trainable_params, lr=self.lr, weight_decay=self.weight_decay
        )

    def _freeze_ancestor(self) -> None:
        """Freeze every parameter in the pretrained ancestral causal Transformer."""
        for name, param in self.brain.model.named_parameters():
            param.requires_grad = False

        # Programmatic assertion
        for name, param in self.brain.model.named_parameters():
            if param.requires_grad:
                raise RuntimeError(f"Ancestral parameter '{name}' is not frozen!")

    def _compute_backbone_fingerprint(self) -> Dict[str, torch.Tensor]:
        """Snapshot backbone tensors for bitwise invariance assertion."""
        return {
            name: param.detach().cpu().clone()
            for name, param in self.brain.model.named_parameters()
        }

    def verify_backbone_unchanged(self) -> bool:
        """Assert that ancestral Transformer weights remained 100% bit-identical."""
        for name, param in self.brain.model.named_parameters():
            original = self._ancestor_snapshot[name]
            current = param.detach().cpu()
            if not torch.equal(original, current):
                raise RuntimeError(
                    f"CRITICAL VIOLATION: Ancestral parameter '{name}' changed during training!"
                )
        return True

    def _get_trainable_parameters(self) -> List[nn.Parameter]:
        """Collect and enable gradients for sensorimotor projection and query heads."""
        trainable_modules = [
            self.brain.body_projector,
            self.brain.entity_projector,
            self.brain.caretaker_projector,
            self.brain.working_projector,
            self.brain.memory_projector,
            self.brain.verb_head,
            self.brain.target_query_proj,
            self.brain.target_entity_proj,
        ]
        params: List[nn.Parameter] = []
        for mod in trainable_modules:
            for p in mod.parameters():
                p.requires_grad = True
                params.append(p)

        self.brain.action_query_embed.requires_grad = True
        params.append(self.brain.action_query_embed)

        # MVP-0.10 does not define a next-token speech training objective.
        # Keep the experimental speech query fixed instead of counting it as trained.
        if hasattr(self.brain, "speech_query_embed"):
            self.brain.speech_query_embed.requires_grad = False
        if hasattr(self.brain, "speech_body_query"):
            self.brain.speech_body_query.requires_grad_(False)
        if hasattr(self.brain, "speech_start_head"):
            self.brain.speech_start_head.requires_grad_(False)
        if hasattr(self.brain, "speech_readout"):
            self.brain.speech_readout.requires_grad_(False)
        if hasattr(self.brain, "speech_readout_conditioner"):
            self.brain.speech_readout_conditioner.requires_grad_(False)
        if hasattr(self.brain, "speech_body_conditioner"):
            self.brain.speech_body_conditioner.requires_grad_(False)
        if hasattr(self.brain, "speech_attention_adapters"):
            self.brain.speech_attention_adapters.requires_grad_(False)
        if hasattr(self.brain, "speech_utterance_conditioner"):
            self.brain.speech_utterance_conditioner.requires_grad_(False)

        self.brain.null_target_logit.requires_grad = True
        params.append(self.brain.null_target_logit)

        return params

    def trainable_parameter_count(self) -> int:
        """Total trainable parameters in the sensorimotor bridge."""
        return sum(p.numel() for p in self.trainable_params if p.requires_grad)

    def total_parameter_count(self) -> int:
        """Total parameters including frozen ancestor."""
        return sum(p.numel() for p in self.brain.parameters())

    def _extract_token_ids(self, sample: GroundingSample) -> List[int]:
        token_ids = getattr(sample, "dialogue_token_ids", None)
        if token_ids is not None:
            if isinstance(token_ids, bool) or not isinstance(token_ids, list):
                raise ValueError(f"dialogue_token_ids must be a list, got {type(token_ids)}")
            vocab_size = None
            if hasattr(self.brain, "model") and hasattr(self.brain.model, "config") and getattr(self.brain.model.config, "vocab_size", None) is not None:
                vocab_size = self.brain.model.config.vocab_size
            elif self.brain.tokenizer is not None and getattr(self.brain.tokenizer, "vocab_size", None) is not None:
                vocab_size = self.brain.tokenizer.vocab_size
            elif hasattr(self.brain, "config") and getattr(self.brain.config, "vocab_size", None) is not None:
                vocab_size = self.brain.config.vocab_size

            for tok in token_ids:
                if isinstance(tok, bool) or not isinstance(tok, int):
                    raise ValueError(f"Invalid token ID {tok!r}: must be an integer, not bool")
                if tok < 0:
                    raise ValueError(f"Negative token ID {tok}")
                if vocab_size is not None and tok >= vocab_size:
                    raise ValueError(f"Token ID {tok} out of vocabulary range [0, {vocab_size})")
            ids = list(token_ids)
        elif getattr(sample, "dialogue_text", None):
            if self.brain.tokenizer is not None:
                ids = self.brain.tokenizer.encode(sample.dialogue_text, add_special_tokens=False)
            else:
                ids = []
        else:
            ids = []

        max_tokens = getattr(getattr(self.brain, "context", None), "max_tokens", None)
        if max_tokens is not None and max_tokens > 0 and len(ids) > max_tokens:
            ids = ids[-max_tokens:]
        return ids

    def train_step(self, batch: List[GroundingSample]) -> Dict[str, float]:
        """Execute a single gradient update on a batch of grounding samples."""
        self.brain.train()
        self.brain.model.eval()  # Ancestral LM always in eval mode

        # 1. Encode sensory observations
        obs_list = [s.observation for s in batch]
        enc_batch = self.brain.encoder.encode(obs_list)

        # 2. Project episodic memories
        mem_lists = [s.retrieved_memories for s in batch]
        mem_embeds, mem_mask = self.brain.memory_projector.project_engrams(
            mem_lists,
            max_memories=self.brain.max_retrieved_memories,
            device=self.device,
        )

        # 3. Extract dialogue tokens if present in batch
        tokenized_list = [self._extract_token_ids(s) for s in batch]
        max_len = max((len(t) for t in tokenized_list), default=0)
        text_ids_tensor = None
        text_mask_tensor = None
        if max_len > 0:
            pad_id = 0
            if self.brain.tokenizer is not None and getattr(self.brain.tokenizer, "pad_token_id", None) is not None:
                pad_id = self.brain.tokenizer.pad_token_id
            elif hasattr(self.brain, "model") and hasattr(self.brain.model, "config") and getattr(self.brain.model.config, "pad_token_id", None) is not None:
                pad_id = self.brain.model.config.pad_token_id
            padded_ids = []
            mask_list = []
            for t in tokenized_list:
                pad_len = max_len - len(t)
                # Left padding ensures text tokens immediately precede the query token
                padded_ids.append([pad_id] * pad_len + t)
                mask_list.append([0] * pad_len + [1] * len(t))
            text_ids_tensor = torch.tensor(padded_ids, dtype=torch.long, device=self.device)
            text_mask_tensor = torch.tensor(mask_list, dtype=torch.bool, device=self.device)

        # 4. Forward pass through multimodal sequence
        verb_logits, target_logits, _ = self.brain.forward_prefix_and_text(
            enc_batch,
            text_ids=text_ids_tensor,
            text_mask=text_mask_tensor,
            memory_embeds=mem_embeds,
            memory_mask=mem_mask,
        )

        # 4. Compute targets
        verb_targets = torch.tensor(
            [self.brain.verb_list.index(s.target_verb) for s in batch],
            dtype=torch.long,
            device=self.device,
        )
        target_slots = torch.tensor(
            [s.target_slot for s in batch],
            dtype=torch.long,
            device=self.device,
        )

        # 5. Losses
        loss_verb = F.cross_entropy(verb_logits, verb_targets)
        loss_target = F.cross_entropy(target_logits, target_slots)
        total_loss = loss_verb + loss_target

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        # Compute batch accuracies
        pred_verbs = torch.argmax(verb_logits, dim=-1)
        pred_targets = torch.argmax(target_logits, dim=-1)

        verb_acc = (pred_verbs == verb_targets).float().mean().item()
        target_acc = (pred_targets == target_slots).float().mean().item()
        action_acc = ((pred_verbs == verb_targets) & (pred_targets == target_slots)).float().mean().item()

        return {
            "loss": float(total_loss.item()),
            "loss_verb": float(loss_verb.item()),
            "loss_target": float(loss_target.item()),
            "verb_acc": verb_acc,
            "target_acc": target_acc,
            "action_acc": action_acc,
        }

    def train_epochs(
        self,
        train_samples: List[GroundingSample],
        val_samples: Optional[List[GroundingSample]] = None,
        epochs: int = 5,
        batch_size: int = 16,
        shuffle_seed: Optional[int] = None,
    ) -> List[Dict[str, float]]:
        """Train across multiple epochs with periodic validation.

        When ``shuffle_seed`` is provided, epoch shuffling uses a dedicated
        generator seeded per epoch, making the training run reproducible
        given the same data and initial weights. Without it, the global torch
        RNG is used (irreproducible if the ambient state is uncontrolled).
        """
        history: List[Dict[str, float]] = []

        for ep in range(epochs):
            # Partition samples into dialogue and non-dialogue to avoid cross-polluting sequence layouts
            dialogue_samples = []
            non_dialogue_samples = []
            for s in train_samples:
                if self._extract_token_ids(s):
                    dialogue_samples.append(s)
                else:
                    non_dialogue_samples.append(s)

            generator = None
            if shuffle_seed is not None:
                generator = torch.Generator()
                generator.manual_seed(shuffle_seed + ep)

            batches = []
            if dialogue_samples:
                d_idx = torch.randperm(len(dialogue_samples), generator=generator).tolist()
                for start in range(0, len(d_idx), batch_size):
                    batches.append([dialogue_samples[i] for i in d_idx[start : start + batch_size]])

            if non_dialogue_samples:
                nd_idx = torch.randperm(len(non_dialogue_samples), generator=generator).tolist()
                for start in range(0, len(nd_idx), batch_size):
                    batches.append([non_dialogue_samples[i] for i in nd_idx[start : start + batch_size]])

            # Shuffle batches
            batch_order = torch.randperm(len(batches), generator=generator).tolist()
            ep_losses: List[float] = []
            ep_action_accs: List[float] = []

            for b_idx in batch_order:
                batch = batches[b_idx]
                step_metrics = self.train_step(batch)
                ep_losses.append(step_metrics["loss"])
                ep_action_accs.append(step_metrics["action_acc"])

            mean_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0
            mean_acc = sum(ep_action_accs) / len(ep_action_accs) if ep_action_accs else 0.0

            ep_record: Dict[str, float] = {
                "epoch": ep + 1,
                "train_loss": round(mean_loss, 4),
                "train_action_acc": round(mean_acc, 4),
            }

            if val_samples:
                val_eval = self.evaluate(val_samples)
                ep_record["val_action_acc"] = val_eval["action_acc"]
                ep_record["val_verb_acc"] = val_eval["verb_acc"]
                ep_record["val_target_acc"] = val_eval["target_acc"]

            history.append(ep_record)
            print(f"  [Epoch {ep + 1}/{epochs}] Loss: {mean_loss:.4f} | Action Acc: {mean_acc * 100:.1f}%")

        # Assert ancestor remained untouched throughout training
        self.verify_backbone_unchanged()
        self.brain.eval()
        return history

    @torch.no_grad()
    def evaluate(
        self,
        samples: List[GroundingSample],
        disable_memory: bool = False,
    ) -> Dict[str, float]:
        """Evaluate accuracy and breakdowns across samples."""
        return self.brain.evaluate(samples, disable_memory=disable_memory)

    def save_bridge_checkpoint(self, filepath: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        """Save ONLY trainable sensorimotor bridge weights via canonical brain serializer."""
        self.brain.save_bridge_checkpoint(filepath, extra_meta=extra_meta)

    def load_bridge_checkpoint(self, filepath: str | Path) -> None:
        """Load trainable bridge weights into the brain."""
        self.brain.load_bridge_checkpoint(filepath, map_location=self.device)

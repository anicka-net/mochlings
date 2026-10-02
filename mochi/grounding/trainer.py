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

        self.brain.null_target_logit.requires_grad = True
        params.append(self.brain.null_target_logit)

        return params

    def trainable_parameter_count(self) -> int:
        """Total trainable parameters in the sensorimotor bridge."""
        return sum(p.numel() for p in self.trainable_params)

    def total_parameter_count(self) -> int:
        """Total parameters including frozen ancestor."""
        return sum(p.numel() for p in self.brain.parameters())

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

        # 3. Forward pass through multimodal sequence
        verb_logits, target_logits, _ = self.brain.forward_prefix_and_text(
            enc_batch,
            text_ids=None,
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
    ) -> List[Dict[str, float]]:
        """Train across multiple epochs with periodic validation."""
        history: List[Dict[str, float]] = []

        for ep in range(epochs):
            # Shuffle training data
            indices = torch.randperm(len(train_samples)).tolist()
            ep_losses: List[float] = []
            ep_action_accs: List[float] = []

            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                batch = [train_samples[i] for i in batch_indices]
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
        self.brain.eval()
        if not samples:
            return {"action_acc": 0.0, "verb_acc": 0.0, "target_acc": 0.0}

        correct_verbs = 0
        correct_targets = 0
        correct_actions = 0
        total = len(samples)

        for s in samples:
            batch = self.brain.encoder.encode([s.observation])
            if disable_memory or not s.retrieved_memories:
                mem_embeds, mem_mask = None, None
            else:
                mem_embeds, mem_mask = self.brain.memory_projector.project_engrams(
                    [s.retrieved_memories],
                    max_memories=self.brain.max_retrieved_memories,
                    device=self.device,
                )

            verb_logits, target_logits, _ = self.brain.forward_prefix_and_text(
                batch,
                text_ids=None,
                memory_embeds=mem_embeds,
                memory_mask=mem_mask,
            )

            pred_verb_idx = int(torch.argmax(verb_logits[0]).item())
            target_verb_idx = self.brain.verb_list.index(s.target_verb)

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

    def save_bridge_checkpoint(self, filepath: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        """Save ONLY trainable sensorimotor bridge weights without duplicating 27M ancestor."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        backbone_hash = hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes() for p in self.brain.model.parameters())
        ).hexdigest()

        bridge_state = {
            "body_projector": self.brain.body_projector.state_dict(),
            "entity_projector": self.brain.entity_projector.state_dict(),
            "memory_projector": self.brain.memory_projector.state_dict(),
            "verb_head": self.brain.verb_head.state_dict(),
            "target_query_proj": self.brain.target_query_proj.state_dict(),
            "target_entity_proj": self.brain.target_entity_proj.state_dict(),
            "action_query_embed": self.brain.action_query_embed.data.cpu(),
            "null_target_logit": self.brain.null_target_logit.data.cpu(),
            "ancestor_model_name": self.brain.model_name,
            "ancestor_hash": backbone_hash,
            "trainable_param_count": self.trainable_parameter_count(),
            "metadata": extra_meta or {},
        }
        torch.save(bridge_state, path)

    def load_bridge_checkpoint(self, filepath: str | Path) -> None:
        """Load trainable bridge weights into the brain."""
        state = torch.load(filepath, map_location=self.device, weights_only=False)

        # Invariant: Never silently load a checkpoint meant for a different ancestor
        if "ancestor_model_name" in state:
            expected = state["ancestor_model_name"]
            if expected != self.brain.model_name and self.brain.model_name != "custom-config" and expected != "custom-config":
                raise ValueError(
                    f"CRITICAL MISMATCH: Checkpoint was trained for ancestor '{expected}', "
                    f"but current brain is using '{self.brain.model_name}'!"
                )

        self.brain.body_projector.load_state_dict(state["body_projector"])
        self.brain.entity_projector.load_state_dict(state["entity_projector"])
        self.brain.memory_projector.load_state_dict(state["memory_projector"])
        self.brain.verb_head.load_state_dict(state["verb_head"])
        self.brain.target_query_proj.load_state_dict(state["target_query_proj"])
        self.brain.target_entity_proj.load_state_dict(state["target_entity_proj"])
        self.brain.action_query_embed.data.copy_(state["action_query_embed"].to(self.device))
        self.brain.null_target_logit.data.copy_(state["null_target_logit"].to(self.device))
        self.brain.eval()

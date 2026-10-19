"""Baseline controllers for frozen-ancestor grounding ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mochi.actions.schema import Action, ActionVerb
from mochi.brain.base import BrainInterface
from mochi.brain.selection import (
    OrganismActionSelector,
    SelectionTelemetry,
    apply_target_validity_mask,
    compute_valid_action_mask,
    preferred_visible_target_id,
)
from mochi.core.entities import ColorType, ShapeType
from mochi.grounding.dataset import GroundingSample
from mochi.memory.bank import EngramMemoryBank
from mochi.memory.engram import Engram, build_retrieval_key
from mochi.perception.encoder import EncodedSensoryBatch, SensoryEncoder
from mochi.perception.observation import Observation


class SimpleMLPController(nn.Module, BrainInterface):
    """Shallow non-transformer baseline controller.

    Takes identical structured inputs (body drives, entity slots, memory slots)
    through a 2-layer MLP to verb and pointer heads.
    Ablation benchmark: tests whether the ancestral Transformer adds cognitive value.
    """

    def __init__(
        self,
        max_entities: int = 8,
        max_memories: int = 4,
        hidden_dim: int = 256,
        device: str | torch.device = "cpu",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.max_entities = max_entities
        self.max_memories = max_memories
        self.encoder = SensoryEncoder(max_entities=max_entities)
        self.memory_bank: Optional[EngramMemoryBank] = None
        self.memory_enabled: bool = True
        self.last_memory_state: Optional[Dict[str, Any]] = None

        if seed is not None:
            torch.manual_seed(seed)

        # Input dimension:
        # body (4) + entities (max_entities * 11) + working_vector (21) + memories (max_memories * 24)
        self.working_dim = 21
        self.memory_content_dim = 24
        self.in_dim = 4 + (max_entities * 11) + self.working_dim + (max_memories * self.memory_content_dim)

        self.backbone = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.verb_list = list(ActionVerb)
        self.verb_head = nn.Linear(hidden_dim, len(self.verb_list))
        self.target_head = nn.Linear(hidden_dim, 1 + max_entities)
        self.action_selector = OrganismActionSelector(verb_list=self.verb_list, seed=seed)
        self.last_selection_telemetry: Optional[SelectionTelemetry] = None

        self.to(self.device)

    def attach_memory_bank(self, bank: EngramMemoryBank) -> None:
        self.memory_bank = bank

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            torch.manual_seed(seed)
            if hasattr(self, "action_selector"):
                self.action_selector.set_seed(seed)
        self.last_memory_state = None
        self.last_selection_telemetry = None

    def get_last_memory_state(self) -> Optional[Dict[str, Any]]:
        return self.last_memory_state

    def get_last_selection_telemetry(self) -> Optional[Dict[str, Any]]:
        if self.last_selection_telemetry is not None:
            return self.last_selection_telemetry.to_dict()
        return None

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_features_from_encoded(
        self,
        enc_batch: EncodedSensoryBatch,
        memories: Optional[List[List[Engram]]] = None,
        disable_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = enc_batch.body_vector.size(0)
        body_vec = enc_batch.body_vector.to(self.device)

        # Entity features [B, max_entities, 11]
        ent_feats = torch.zeros((bsz, self.max_entities, 11), device=self.device)
        for b in range(bsz):
            for s in range(self.max_entities):
                if enc_batch.entity_mask[b, s]:
                    shape_id = int(enc_batch.shape_ids[b, s].item())
                    color_id = int(enc_batch.color_ids[b, s].item())
                    s_onehot = [1.0 if i == shape_id else 0.0 for i in range(4)]
                    c_onehot = [1.0 if i == color_id else 0.0 for i in range(4)]
                    geom = enc_batch.spatial_features[b, s].tolist()
                    ent_feats[b, s] = torch.tensor(s_onehot + c_onehot + geom, device=self.device)

        # Working state features [B, 21]
        if hasattr(enc_batch, "working_vector") and enc_batch.working_vector is not None:
            working_vec = enc_batch.working_vector.to(self.device)
        else:
            working_vec = torch.zeros((bsz, self.working_dim), device=self.device)

        # Memory features [B, max_memories, memory_content_dim]
        mem_feats = torch.zeros((bsz, self.max_memories, self.memory_content_dim), device=self.device)
        if not disable_memory and memories is not None:
            for b, mem_list in enumerate(memories):
                for m_idx, eng in enumerate(mem_list[:self.max_memories]):
                    mem_feats[b, m_idx] = eng.content.to_vector().to(self.device)

        return body_vec, ent_feats, working_vec, mem_feats

    def forward(
        self,
        body_vec: torch.Tensor,
        entity_features: torch.Tensor,
        working_vec: torch.Tensor,
        memory_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = body_vec.size(0)
        flat_ent = entity_features.reshape(bsz, -1)
        flat_mem = memory_features.reshape(bsz, -1)
        x = torch.cat([body_vec, flat_ent, working_vec, flat_mem], dim=-1)

        h = self.backbone(x)
        verb_logits = self.verb_head(h)
        target_logits = self.target_head(h)
        return verb_logits, target_logits

    @torch.no_grad()
    def decide(self, observation: Observation) -> Action:
        self.eval()
        enc_batch = self.encoder.encode([observation])
        mem_list: List[Engram] = []

        if self.memory_bank is not None and self.memory_enabled and len(self.memory_bank) > 0:
            q_key = build_retrieval_key(observation)
            retrieved = self.memory_bank.retrieve(q_key, top_k=self.max_memories)
            mem_list = [e for e, _ in retrieved]
            # Include outcome so the external harmful-memory gate below can read
            # it, mirroring MochiCausalBrain.decide's retrieval state.
            self.last_memory_state = {
                "engrams_retrieved": [
                    {"id": e.id, "sim": sim, "action": e.content.action_verb, "outcome": e.content.outcome_delta}
                    for e, sim in retrieved
                ],
                "memory_retrieval_similarity": retrieved[0][1] if retrieved else 0.0,
                "memory_bank_size": len(self.memory_bank),
            }
        else:
            self.last_memory_state = {
                "engrams_retrieved": [],
                "memory_retrieval_similarity": 0.0,
                "memory_bank_size": len(self.memory_bank) if self.memory_bank else 0,
            }

        body_vec, ent_feats, working_vec, mem_feats = self._build_features_from_encoded(
            enc_batch, memories=[mem_list] if mem_list else None, disable_memory=not self.memory_enabled
        )

        verb_logits, target_logits = self.forward(body_vec, ent_feats, working_vec, mem_feats)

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
            slot_to_entity_id=enc_batch.slot_to_entity_id[0],
            is_known_harmful=is_known_harmful,
        )
        self.last_selection_telemetry = telemetry
        return action

    def get_model_input_summary(self, observation: Observation) -> Dict[str, Any]:
        return {
            "model_type": "SimpleMLPController",
            "parameter_count": self.parameter_count(),
            "memory_bank_size": len(self.memory_bank) if self.memory_bank else 0,
        }

    @torch.no_grad()
    def get_action_probabilities(
        self,
        observation: Observation,
        explicit_memories: Optional[List[Any]] = None,
        force_disable_memory: bool = False,
        memory_mode: str = "full",
    ) -> Dict[str, Any]:
        """Deterministic probability replay for causal memory analysis.

        Mirrors ``MochiCausalBrain.get_action_probabilities`` semantics:

        - ``full``: memory features fed to the network AND external
          harmful-memory gating active;
        - ``none``: memory features zeroed AND gating inactive;
        - ``neural_only``: memory features fed, gating inactive;
        - ``gating_only``: memory features zeroed, gating active.

        Consumes no RNG: the returned distributions and selections are pure
        functions of the observation and the memory condition, so identical
        real/ablated replays are possible without stochastic contamination.
        """
        if memory_mode not in ("full", "none", "neural_only", "gating_only"):
            raise ValueError(f"Unknown memory mode: {memory_mode}")
        if force_disable_memory or (explicit_memories is None and not self.memory_enabled):
            memory_mode = "none"

        use_neural = memory_mode in ("full", "neural_only")
        use_gating = memory_mode in ("full", "gating_only")

        enc_batch = self.encoder.encode([observation])
        mem_list: List[Engram] = []
        if use_neural or use_gating:
            if explicit_memories is not None:
                mem_list = [m for m in explicit_memories][: self.max_memories]
            elif self.memory_bank is not None and len(self.memory_bank) > 0:
                q_key = build_retrieval_key(observation)
                retrieved = self.memory_bank.retrieve(q_key, top_k=self.max_memories)
                mem_list = [e for e, _ in retrieved]

        body_vec, ent_feats, working_vec, mem_feats = self._build_features_from_encoded(
            enc_batch,
            memories=[mem_list] if mem_list else None,
            disable_memory=not use_neural,
        )
        verb_logits, target_logits = self.forward(body_vec, ent_feats, working_vec, mem_feats)

        is_known_harmful = False
        if use_gating and mem_list:
            for m in mem_list:
                out = getattr(m, "content", None)
                outcome = out.outcome_delta if out is not None else (m.get("outcome", {}) if isinstance(m, dict) else {})
                if outcome.get("status") == "rejected_not_edible" or outcome.get("reward", 0.0) < 0:
                    is_known_harmful = True
                    break

        verb_mask = compute_valid_action_mask(
            observation, self.verb_list,
            contact_threshold=self.action_selector.contact_threshold,
            reach_distance=self.action_selector.reach_distance,
            is_known_harmful=is_known_harmful,
            preferred_target_id=preferred_visible_target_id(target_logits[0], enc_batch.slot_to_entity_id[0]),
        )
        masked_v = verb_logits[0].detach().cpu().clone()
        masked_v[~verb_mask] = -1e9
        post_mask_probs = torch.softmax(masked_v, dim=0).tolist()
        raw_probs = torch.softmax(verb_logits[0].detach().cpu(), dim=0).tolist()
        target_probs = torch.softmax(target_logits[0].detach().cpu(), dim=-1).tolist()

        slots = enc_batch.slot_to_entity_id[0]
        selected_verb_idx = int(torch.argmax(masked_v).item())
        selected_verb = self.verb_list[selected_verb_idx]

        # Raw pointer output (neural evidence) reported separately from the
        # VALID motor selection, which applies the same physical target
        # masking as the acting selector - without consuming any RNG.
        raw_selected_slot = int(torch.argmax(target_logits[0]).item())
        raw_selected_target_id = None
        if 0 < raw_selected_slot <= len(slots):
            raw_selected_target_id = slots[raw_selected_slot - 1]

        selected_slot = 0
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
            selected_slot = int(torch.argmax(masked_t).item())
            if 0 < selected_slot <= len(slots):
                selected_target_id = slots[selected_slot - 1]

        return {
            "memory_mode": memory_mode,
            "is_known_harmful": is_known_harmful,
            "raw_verb_probabilities": {v.value: round(raw_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "verb_probabilities": {v.value: round(raw_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "valid_verb_mask": {v.value: bool(verb_mask[i].item()) for i, v in enumerate(self.verb_list)},
            "post_mask_verb_probabilities": {v.value: round(post_mask_probs[i], 4) for i, v in enumerate(self.verb_list)},
            "target_probabilities": [round(p, 4) for p in target_probs],
            "selected_verb": selected_verb.value,
            "selected_slot": selected_slot,
            "selected_target_id": selected_target_id,
            "raw_selected_slot": raw_selected_slot,
            "raw_selected_target_id": raw_selected_target_id,
        }

    def train_step(
        self,
        batch: List[GroundingSample],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        self.train()
        obs_list = [s.observation for s in batch]
        enc_batch = self.encoder.encode(obs_list)
        mem_lists = [s.retrieved_memories for s in batch]

        body_vec, ent_feats, working_vec, mem_feats = self._build_features_from_encoded(enc_batch, mem_lists)
        verb_logits, target_logits = self.forward(body_vec, ent_feats, working_vec, mem_feats)

        verb_targets = torch.tensor(
            [self.verb_list.index(s.target_verb) for s in batch],
            dtype=torch.long,
            device=self.device,
        )
        target_slots = torch.tensor(
            [s.target_slot for s in batch],
            dtype=torch.long,
            device=self.device,
        )

        loss_verb = F.cross_entropy(verb_logits, verb_targets)
        loss_target = F.cross_entropy(target_logits, target_slots)
        total_loss = loss_verb + loss_target

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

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
        lr: float = 1e-3,
        shuffle_seed: Optional[int] = None,
    ) -> List[Dict[str, float]]:
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        history: List[Dict[str, float]] = []

        for ep in range(epochs):
            generator = None
            if shuffle_seed is not None:
                generator = torch.Generator()
                generator.manual_seed(shuffle_seed + ep)
            indices = torch.randperm(len(train_samples), generator=generator).tolist()
            ep_losses: List[float] = []
            ep_action_accs: List[float] = []

            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                batch = [train_samples[i] for i in batch_indices]
                metrics = self.train_step(batch, optimizer)
                ep_losses.append(metrics["loss"])
                ep_action_accs.append(metrics["action_acc"])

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

        self.eval()
        return history

    @torch.no_grad()
    def evaluate(
        self,
        samples: List[GroundingSample],
        disable_memory: bool = False,
    ) -> Dict[str, float]:
        self.eval()
        if not samples:
            return {"action_acc": 0.0, "verb_acc": 0.0, "target_acc": 0.0}

        correct_verbs = 0
        correct_targets = 0
        correct_actions = 0
        total = len(samples)

        for s in samples:
            enc_batch = self.encoder.encode([s.observation])
            mem_lists = [s.retrieved_memories] if (not disable_memory and s.retrieved_memories) else None
            body_vec, ent_feats, working_vec, mem_feats = self._build_features_from_encoded(
                enc_batch, mem_lists, disable_memory=disable_memory
            )
            verb_logits, target_logits = self.forward(body_vec, ent_feats, working_vec, mem_feats)

            pred_verb = int(torch.argmax(verb_logits[0]).item())
            target_verb = self.verb_list.index(s.target_verb)

            pred_target = int(torch.argmax(target_logits[0]).item())
            target_slot = s.target_slot

            v_ok = (pred_verb == target_verb)
            t_ok = (pred_target == target_slot)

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

    def save_checkpoint(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "in_dim": self.in_dim,
                "max_entities": self.max_entities,
                "max_memories": self.max_memories,
                "param_count": self.parameter_count(),
            },
            path,
        )

    def load_checkpoint(self, filepath: str | Path) -> None:
        data = torch.load(filepath, map_location=self.device, weights_only=True)
        if not isinstance(data, dict) or "state_dict" not in data:
            raise ValueError(f"Invalid baseline checkpoint format in {filepath}: expected dictionary with 'state_dict'.")
        self.load_state_dict(data["state_dict"])
        self.eval()

    def load_legacy_checkpoint(self, filepath: str | Path) -> None:
        """Load a historical checkpoint for re-measurement.

        Historical checkpoints predate the 6-verb vocabulary (and, in the
        oldest layout, the 21-dim working-state block):

        - ``in_dim - 4``: 5 verbs, 23-dim engram content, working block present;
        - ``in_dim - 25``: 5 verbs, 23-dim engram content, no working block.

        Migration mirrors the causal-brain loader: a zero PUSH column is
        inserted at verb index 4 of each 23-dim memory chunk, a sentinel PUSH
        row (weight zero, bias -10000) is inserted in the verb head, and a
        missing working block is filled with zero columns. Checkpoints already
        matching the current schema are loaded untouched.
        """
        data = torch.load(filepath, map_location=self.device, weights_only=True)
        if not isinstance(data, dict) or "state_dict" not in data:
            raise ValueError(f"Invalid baseline checkpoint format in {filepath}: expected dictionary with 'state_dict'.")
        sd = dict(data["state_dict"])

        first_weight = sd["backbone.0.weight"]
        dim = first_weight.shape[1]
        n_verbs_old = sd["verb_head.weight"].shape[0]

        if dim == self.in_dim and n_verbs_old == len(self.verb_list):
            self.load_state_dict(sd)
            self.eval()
            return

        mem_offset = dim - self.max_memories * 23
        missing_working = dim == self.in_dim - 25
        expected_mem_offset = 4 + self.max_entities * 11 + (0 if missing_working else self.working_dim)
        if not (
            n_verbs_old == len(self.verb_list) - 1
            and dim in (self.in_dim - 4, self.in_dim - 25)
            and mem_offset == expected_mem_offset
        ):
            raise ValueError(
                f"Unrecognized historical MLP layout in {filepath}: input {dim}, verbs {n_verbs_old}"
            )

        rows = [first_weight[:, :mem_offset]]
        for chunk in range(self.max_memories):
            start = mem_offset + chunk * 23
            rows.append(first_weight[:, start:start + 19])
            rows.append(torch.zeros(first_weight.shape[0], 1))
            rows.append(first_weight[:, start + 19:start + 23])
        sd["backbone.0.weight"] = torch.cat(rows, dim=1)

        if missing_working:
            sd["backbone.0.weight"] = torch.cat(
                [sd["backbone.0.weight"][:, :4 + self.max_entities * 11],
                 torch.zeros(first_weight.shape[0], self.working_dim),
                 sd["backbone.0.weight"][:, 4 + self.max_entities * 11:]],
                dim=1,
            )

        vh_w = sd["verb_head.weight"]
        vh_b = sd["verb_head.bias"]
        sd["verb_head.weight"] = torch.cat((vh_w[:4], torch.zeros_like(vh_w[:1]), vh_w[4:]), dim=0)
        sd["verb_head.bias"] = torch.cat((vh_b[:4], torch.full_like(vh_b[:1], -10000.0), vh_b[4:]), dim=0)

        self.load_state_dict(sd)
        self.eval()

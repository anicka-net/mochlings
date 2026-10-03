"""Bounded in-process episodic memory bank for Project Mochi organisms."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from mochi.memory.engram import ConsolidationState, Engram


class EngramMemoryBank:
    """Bounded, content-addressable episodic memory bank operating strictly on CPU.

    Features:
    - Bounded capacity (e.g. 256-1024 traces);
    - Fast vectorized PyTorch cosine similarity search (zero external vector DB dependencies);
    - Strength tracking, usage decay, and automatic pruning;
    - Sleep consolidation (redundancy merging, reinforcement, weak trace elimination);
    - Fully deterministic tie-breaking and serialization.
    """

    def __init__(
        self,
        capacity: int = 256,
        reinforcement_rate: float = 0.05,
    ) -> None:
        self.capacity = capacity
        self.reinforcement_rate = reinforcement_rate
        self.engrams: List[Engram] = []
        self._keys_tensor: Optional[torch.Tensor] = None  # [N, d_key]
        self._next_id: int = 0

    def __len__(self) -> int:
        return len(self.engrams)

    def clear(self) -> None:
        """Clear all engrams from the memory bank."""
        self.engrams.clear()
        self._keys_tensor = None
        self._next_id = 0

    def _rebuild_keys_tensor(self) -> None:
        """Reconstruct normalized CPU tensor of all retrieval keys."""
        if not self.engrams:
            self._keys_tensor = None
            return

        key_list = [e.key for e in self.engrams]
        tensor = torch.tensor(key_list, dtype=torch.float32)  # [N, d_key]
        norms = torch.norm(tensor, dim=-1, keepdim=True).clamp(min=1e-8)
        self._keys_tensor = tensor / norms

    def allocate_id(self) -> str:
        """Allocate a deterministic per-bank engram identifier."""
        engram_id = f"eng_{self._next_id:08d}"
        self._next_id += 1
        return engram_id

    def insert(self, engram: Engram) -> bool:
        """Insert an engram into the bank.

        If capacity is reached, evicts the weakest trace (lowest strength).
        Ties are broken deterministically by oldest timestamp.
        """
        # Evict if at capacity
        if len(self.engrams) >= self.capacity:
            # Sort by (strength ASC, timestamp ASC)
            weakest_idx = min(
                range(len(self.engrams)),
                key=lambda i: (self.engrams[i].metadata.strength, self.engrams[i].metadata.timestamp),
            )
            self.engrams.pop(weakest_idx)

        self.engrams.append(engram)
        self._rebuild_keys_tensor()
        return True

    def retrieve(
        self,
        query_key: torch.Tensor | List[float],
        top_k: int = 3,
        min_similarity: float = 0.0,
        current_tick: Optional[int] = None,
        reinforce: bool = False,
    ) -> List[Tuple[Engram, float]]:
        """Retrieve top-k most similar engrams via cosine similarity.

        Retrieval is pure by default: merely being considered by similarity
        search must not strengthen a memory. Explicit rehearsal/workspace use
        may request reinforcement later with reinforce=True.

        Returns:
            List of (engram, similarity_score) sorted descending by similarity.
        """
        if not self.engrams or self._keys_tensor is None:
            return []

        if isinstance(query_key, torch.Tensor):
            q_tensor = query_key.detach().cpu().flatten()
        else:
            q_tensor = torch.tensor(query_key, dtype=torch.float32)

        q_norm = torch.norm(q_tensor)
        if q_norm > 1e-8:
            q_normalized = q_tensor / q_norm
        else:
            q_normalized = q_tensor

        # Vectorized cosine similarity: [N]
        similarities = torch.mv(self._keys_tensor, q_normalized)

        # Build candidate list with deterministic tie-breaking:
        # Sort key: (similarity DESC, strength DESC, timestamp DESC)
        scored_candidates: List[Tuple[int, float]] = []
        for i, sim_val in enumerate(similarities.tolist()):
            if sim_val >= min_similarity:
                scored_candidates.append((i, sim_val))

        scored_candidates.sort(
            key=lambda item: (
                item[1],
                self.engrams[item[0]].metadata.strength,
                self.engrams[item[0]].metadata.timestamp,
            ),
            reverse=True,
        )

        results: List[Tuple[Engram, float]] = []
        k = min(top_k, len(scored_candidates))
        for i in range(k):
            engram_idx, score = scored_candidates[i]
            engram = self.engrams[engram_idx]

            if reinforce:
                engram.metadata.retrieval_count += 1
                if current_tick is not None:
                    engram.metadata.last_retrieved_tick = current_tick
                engram.metadata.strength = min(
                    1.0, engram.metadata.strength + self.reinforcement_rate
                )

            results.append((engram, round(score, 4)))

        return results

    def decay(self, decay_rate: float = 0.05, prune_threshold: float = 0.1) -> int:
        """Apply passive decay to all engrams and prune traces below threshold."""
        pruned_count = 0
        retained: List[Engram] = []

        for e in self.engrams:
            e.metadata.strength *= (1.0 - decay_rate)
            if e.metadata.strength >= prune_threshold:
                retained.append(e)
            else:
                e.metadata.consolidation_state = ConsolidationState.PRUNED
                pruned_count += 1

        self.engrams = retained
        self._rebuild_keys_tensor()
        return pruned_count

    @staticmethod
    def _merge_compatible(a: Engram, b: Engram, epsilon: float = 0.05) -> bool:
        """Return True only when similar cues also encode compatible episodes.

        Similar sensory/body cues are not enough to declare two memories
        redundant. Opposite outcomes are precisely the distinctions episodic
        memory must preserve.
        """
        if a.content.action_verb.lower() != b.content.action_verb.lower():
            return False

        for key in ("delta_energy", "delta_hunger", "reward"):
            va = float(a.content.outcome_delta.get(key, 0.0))
            vb = float(b.content.outcome_delta.get(key, 0.0))

            a_neutral = abs(va) <= epsilon
            b_neutral = abs(vb) <= epsilon
            if a_neutral and b_neutral:
                continue
            if a_neutral != b_neutral:
                return False
            if (va > 0) != (vb > 0):
                return False

        return True

    def sleep_consolidate(
        self,
        merge_similarity_threshold: float = 0.95,
        strength_boost: float = 0.20,
        prune_threshold: float = 0.10,
    ) -> Dict[str, Any]:
        """Execute sleep consolidation phase.

        Phases:
        1. Redundancy Merging: Clusters traces with cosine similarity >= threshold.
           The stronger trace absorbs retrieval counts and gains a strength boost;
           the weaker redundant trace is merged away.
        2. Reinforcement: Highly retrieved / salient traces are marked CONSOLIDATED.
        3. Pruning: Decayed traces below prune_threshold are removed.

        Returns:
            Audit dictionary of consolidation metrics.
        """
        if not self.engrams:
            return {
                "merged_count": 0,
                "consolidated_count": 0,
                "pruned_count": 0,
                "remaining_count": 0,
            }

        merged_count = 0
        consolidated_count = 0
        pruned_count = 0

        # 1. Redundancy Merging
        # Compare pairwise similarity on keys
        active_engrams = list(self.engrams)
        n = len(active_engrams)
        merged_indices = set()

        for i in range(n):
            if i in merged_indices:
                continue
            e_i = active_engrams[i]
            k_i = torch.tensor(e_i.key, dtype=torch.float32)

            for j in range(i + 1, n):
                if j in merged_indices:
                    continue
                e_j = active_engrams[j]
                k_j = torch.tensor(e_j.key, dtype=torch.float32)

                sim = float(torch.dot(k_i, k_j).item())
                if sim >= merge_similarity_threshold and self._merge_compatible(e_i, e_j):
                    # Merge only genuinely redundant episodes. Similar cues with
                    # conflicting actions/outcomes remain separate memories.
                    # Merge weaker into stronger
                    if e_i.metadata.strength >= e_j.metadata.strength:
                        primary, secondary = e_i, e_j
                        merged_indices.add(j)
                    else:
                        primary, secondary = e_j, e_i
                        merged_indices.add(i)

                    primary.metadata.retrieval_count += secondary.metadata.retrieval_count
                    primary.metadata.strength = min(1.0, primary.metadata.strength + strength_boost)
                    primary.metadata.consolidation_state = ConsolidationState.CONSOLIDATED
                    secondary.metadata.consolidation_state = ConsolidationState.MERGED
                    merged_count += 1
                    if primary is e_j:
                        break  # e_i was absorbed

        # Retain unmerged traces
        unmerged = [active_engrams[idx] for idx in range(n) if idx not in merged_indices]

        # 2. Consolidation & Pruning
        retained: List[Engram] = []
        for e in unmerged:
            if e.metadata.strength < prune_threshold:
                e.metadata.consolidation_state = ConsolidationState.PRUNED
                pruned_count += 1
            else:
                if e.metadata.retrieval_count > 1 or e.metadata.salience > 0.5:
                    e.metadata.consolidation_state = ConsolidationState.CONSOLIDATED
                    consolidated_count += 1
                retained.append(e)

        self.engrams = retained
        self._rebuild_keys_tensor()

        return {
            "merged_count": merged_count,
            "consolidated_count": consolidated_count,
            "pruned_count": pruned_count,
            "remaining_count": len(self.engrams),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory bank to dictionary."""
        return {
            "capacity": self.capacity,
            "reinforcement_rate": self.reinforcement_rate,
            "next_id": self._next_id,
            "engrams": [e.to_dict() for e in self.engrams],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EngramMemoryBank:
        """Load memory bank from dictionary."""
        bank = cls(
            capacity=data.get("capacity", 256),
            reinforcement_rate=data.get("reinforcement_rate", 0.05),
        )
        for edata in data.get("engrams", []):
            bank.insert(Engram.from_dict(edata))
        bank._next_id = int(data.get("next_id", len(bank.engrams)))
        return bank

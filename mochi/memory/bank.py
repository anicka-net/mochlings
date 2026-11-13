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
        # Live runtime channel, deliberately not serialized: when True,
        # sleep_consolidate uses the strict `_merge_compatible` predicate
        # (which requires target_id compatibility, M-B1 §5); when False the
        # historical legacy predicate runs, so worlds recorded before the
        # garden-lab channel existed consolidate bit-identically. The
        # terrarium runtime syncs this together with the brain's
        # memory_target_bias_enabled switch.
        self.merge_requires_target_match: bool = False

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

    @staticmethod
    def _outcome_bucket(content: EngramContent) -> str:
        """Classify an engram's recorded outcome for deduplication.

        Three buckets, from the stored outcome only: a positive outcome
        (reward or nutrition gained, hunger relieved), a rejected/negative
        outcome (a rejection status or a negative reward), and everything
        else (neutral). The bucket is what makes a success and a failure
        about the same target distinct traces rather than duplicates.
        """
        outcome = content.outcome_delta or {}
        status = str(outcome.get("status", "")).lower()
        reward = float(outcome.get("reward", 0.0))
        nutrition = float(outcome.get("nutrition_gained", 0.0))
        delta_hunger = float(outcome.get("delta_hunger", 0.0))
        if reward > 0.1 or nutrition > 0.05 or delta_hunger < -0.05:
            return "positive"
        if "rejected" in status or reward < 0.0:
            return "negative"
        return "neutral"

    @classmethod
    def _dedup_key(cls, engram: Engram) -> Tuple[Optional[str], str, str]:
        """Write-path deduplication key: (target, verb, outcome bucket)."""
        return (
            engram.content.target_id,
            str(engram.content.action_verb).lower(),
            cls._outcome_bucket(engram.content),
        )

    def insert(self, engram: Engram, dedup: bool = False) -> bool:
        """Insert an engram into the bank.

        With ``dedup=False`` (the default and the historical behaviour) the
        engram is appended unconditionally: unit tests and training/eval
        pipelines that count raw insertions are unaffected.

        With ``dedup=True`` a write whose ``(target_id, action_verb,
        outcome_bucket)`` key already exists reinforces that trace instead of
        appending a duplicate: strength is refreshed by the reinforcement
        rate, the timestamp moves to the new experience, the retrieval cue
        (key) is refreshed to the new experience and the retrieval count
        gains one, so a single success is not evicted by fifty later
        writes about other targets and stays retrievable as the body state
        drifts (M-B1 G6). The trace keeps its original content.

        If capacity is reached, evicts the weakest trace (lowest strength).
        Ties are broken deterministically by oldest timestamp.
        """
        if dedup:
            self.insert_dedup(engram)
            return True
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

    def insert_dedup(self, engram: Engram) -> Engram:
        """Deduplicating write; returns the trace that now holds the experience.

        A repeat experience keyed on ``(target_id, action_verb,
        outcome_bucket)`` refreshes the existing trace (strength, timestamp,
        retrieval count, and the retrieval key, which tracks the latest
        episode so the trace stays findable as the body state drifts) instead
        of consuming capacity; a genuinely new key is inserted under the
        bank's ordinary eviction rule. The returned engram is the surviving
        trace, so callers report the id the memory actually lives under.
        """
        key = self._dedup_key(engram)
        for existing in self.engrams:
            if self._dedup_key(existing) == key:
                existing.metadata.strength = min(
                    1.0, existing.metadata.strength + self.reinforcement_rate
                )
                existing.metadata.timestamp = engram.metadata.timestamp
                existing.metadata.retrieval_count += 1
                # The retrieval cue tracks the latest episode of this kind.
                # The body dims of the 15-d key necessarily drift after the
                # very experience the trace records (M-B1 G6: at 120 s the
                # surviving harvest trace measured cosine 0.4476 against the
                # current observation — below the 0.60 retrieval gate —
                # while the same trace with the key refreshed at its last
                # repeat measured 0.607). The content the controller reads
                # is unchanged; only the cue used to find the trace moves.
                existing.key = list(engram.key)
                self._rebuild_keys_tensor()
                return existing
        self.insert(engram)
        return engram

    def retrieve(
        self,
        query_key: torch.Tensor | List[float],
        top_k: int = 3,
        min_similarity: float = 0.0,
        current_tick: Optional[int] = None,
        reinforce: bool = False,
        refresh_keys: bool = False,
    ) -> List[Tuple[Engram, float]]:
        """Retrieve top-k most similar engrams via cosine similarity.

        Retrieval is pure by default: merely being considered by similarity
        search must not strengthen a memory. Explicit rehearsal/workspace use
        may request reinforcement later with reinforce=True.

        With ``refresh_keys=True`` (a garden-lab reconsolidation channel, never
        a default) each returned trace's retrieval cue additionally tracks the
        observation it was just recalled under: the key is rewritten to the
        normalized query AFTER the similarity scores were computed, so this
        call's own results are unaffected and only later retrievals see the
        moved cue. The engram's content is untouched; as the body state drifts
        over minutes, a memory that keeps being recalled stays findable
        (M-B1 G6) instead of falling under the similarity gate purely because
        the physiology moved on.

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

        if refresh_keys and results:
            # Reconsolidation: the cue of a used trace tracks the latest
            # observation it was recalled under. Scores above were already
            # computed, so this does not change the returned ranking.
            for engram, _score in results:
                engram.key = list(q_normalized.tolist())
            self._rebuild_keys_tensor()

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
    def _outcome_compatible(a: Engram, b: Engram, epsilon: float = 0.05) -> bool:
        """Historical merge compatibility: same verb, same outcome-delta signs."""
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

    @staticmethod
    def _merge_compatible_legacy(a: Engram, b: Engram, epsilon: float = 0.05) -> bool:
        """Pre-lab merge predicate: outcome compatibility only (historical)."""
        return EngramMemoryBank._outcome_compatible(a, b, epsilon)

    @staticmethod
    def _merge_compatible(a: Engram, b: Engram, epsilon: float = 0.05) -> bool:
        """Return True only when similar cues also encode compatible episodes.

        Similar sensory/body cues are not enough to declare two memories
        redundant. Opposite outcomes are precisely the distinctions episodic
        memory must preserve, and so is the identity of the object the
        experience was about: a trace about one target never merges with a
        trace about another (M-B1 §5 — the merge predicate must require
        ``target_id`` compatibility before consolidation is trusted not to
        relabel a success). `sleep_consolidate` applies this strict predicate
        only when the runtime enabled `merge_requires_target_match` (garden
        lab); otherwise the historical `_merge_compatible_legacy` runs.
        """
        if a.content.target_id is not None or b.content.target_id is not None:
            if a.content.target_id != b.content.target_id:
                return False
        return EngramMemoryBank._outcome_compatible(a, b, epsilon)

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
                if self.merge_requires_target_match:
                    compatible = self._merge_compatible(e_i, e_j)
                else:
                    compatible = self._merge_compatible_legacy(e_i, e_j)
                if sim >= merge_similarity_threshold and compatible:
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

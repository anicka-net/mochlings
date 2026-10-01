"""Scientific telemetry recorder and JSONL audit persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from mochi.logging.schema import StepRecord


class EpisodeRecorder:
    """Collects and serializes multi-dimensional telemetry for simulation episodes."""

    def __init__(self) -> None:
        self.records: List[StepRecord] = []

    def record_step(self, record: StepRecord) -> None:
        """Append an audited tick snapshot."""
        self.records.append(record)

    def clear(self) -> None:
        """Clear recorded steps."""
        self.records.clear()

    def get_summary(self) -> Dict[str, Any]:
        """Compute high-level summary metrics across recorded steps."""
        if not self.records:
            return {"total_steps": 0}

        total_reward = sum(r.outcome.get("reward", 0.0) for r in self.records)
        total_nutrition = sum(r.outcome.get("nutrition_gained", 0.0) for r in self.records)
        avg_energy = sum(r.body_state.get("energy", 0.0) for r in self.records) / len(self.records)
        avg_hunger = sum(r.body_state.get("hunger", 0.0) for r in self.records) / len(self.records)

        action_counts: Dict[str, int] = {}
        for r in self.records:
            verb = r.executed_action.get("verb", "unknown")
            action_counts[verb] = action_counts.get(verb, 0) + 1

        return {
            "total_steps": len(self.records),
            "total_reward": round(total_reward, 3),
            "total_nutrition_gained": round(total_nutrition, 3),
            "average_energy": round(avg_energy, 3),
            "average_hunger": round(avg_hunger, 3),
            "action_counts": action_counts,
        }

    def save_jsonl(self, filepath: str | Path) -> None:
        """Save episode records as JSON Lines for scientific analysis."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for record in self.records:
                f.write(json.dumps(record.to_dict()) + "\n")

    @classmethod
    def load_jsonl(cls, filepath: str | Path) -> EpisodeRecorder:
        """Load an episode record from JSON Lines."""
        recorder = cls()
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    recorder.record_step(StepRecord.from_dict(data))
        return recorder

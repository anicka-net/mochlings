"""Data-driven phenotype appearance parameters for Mochlings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class MochlingAppearance:
    """Procedural phenotypic appearance parameters for rendering a Mochling."""

    body_scale: float = 1.0
    head_scale: float = 1.25
    eye_scale: float = 1.15
    ear_shape: str = "tuft"  # tuft, round, floppy
    ear_size: float = 0.90
    tail_shape: str = "puff"  # puff, slim, curled
    base_color: str = "#FFDFD3"  # warm mochi cream / pastel peach
    accent_color: str = "#FF9AA2"  # soft pastel rose / blush
    eye_color: str = "#2B2D42"  # dark warm charcoal
    pattern_seed: int = 42
    pattern_type: str = "dappled"  # dappled, striped, saddle, starry (recessive)

    def to_dict(self) -> Dict[str, Any]:
        """Convert appearance to serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MochlingAppearance:
        """Construct appearance from dictionary with safe fallbacks."""
        return cls(
            body_scale=float(data.get("body_scale", 1.0)),
            head_scale=float(data.get("head_scale", 1.25)),
            eye_scale=float(data.get("eye_scale", 1.15)),
            ear_shape=str(data.get("ear_shape", "tuft")),
            ear_size=float(data.get("ear_size", 0.90)),
            tail_shape=str(data.get("tail_shape", "puff")),
            base_color=str(data.get("base_color", "#FFDFD3")),
            accent_color=str(data.get("accent_color", "#FF9AA2")),
            eye_color=str(data.get("eye_color", "#2B2D42")),
            pattern_seed=int(data.get("pattern_seed", 42)),
            pattern_type=str(data.get("pattern_type", "dappled")),
        )

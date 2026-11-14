"""Opt-in, non-invasive activation steering for MochiCausalBrain.

A steering vector is a unit-norm direction in residual-stream space together
with provenance metadata (SHA-256 of its canonical float32 bytes, expected
checkpoint / ancestor identity). Steering is applied as a pure additive
residual at a single locus:

- ``action_query_final``: added to the final hidden state at the action query
  position after the frozen ancestor forward (out-of-place, weights untouched).
- ``block_<i>``: added inside transformer block ``i`` at the action query
  position via a scoped forward hook that exists only for the duration of one
  prefix forward call.

Everything here is CPU-only and never mutates model weights, the memory bank,
or dialogue context. A ``SteeringConfig`` with ``enabled=False`` or
``alpha == 0.0`` is a *sham*: the brain runs the exact unmodified forward pass
so sham runs are bit-identical to ``steering_config=None``.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

MAX_ABS_ALPHA = 25.0

ARTIFACT_SCHEMA = "mochi.steering.v1"


def compute_vector_sha256(vector: torch.Tensor) -> str:
    """SHA-256 hex digest of the contiguous CPU float32 raw bytes of ``vector``."""
    return hashlib.sha256(
        vector.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
    ).hexdigest()


def parse_steering_locus(locus: str, n_layers: Optional[int] = None) -> Tuple[str, Optional[int]]:
    """Parse a steering locus into ``(kind, block_index)``.

    Accepted forms: ``"action_query_final"`` -> ``("final", None)`` and
    ``"block_<int>"`` -> ``("block", idx)``. When ``n_layers`` is given, the
    block index must satisfy ``0 <= idx < n_layers``. Raises ``ValueError`` on
    any invalid locus.
    """
    if not isinstance(locus, str):
        raise ValueError(f"Invalid steering locus: {locus!r}")
    if locus == "action_query_final":
        return ("final", None)
    match = re.fullmatch(r"block_(\d+)", locus)
    if match is not None:
        idx = int(match.group(1))
        if n_layers is not None and not 0 <= idx < n_layers:
            raise ValueError(
                f"Steering locus {locus!r} out of range for {n_layers} transformer blocks"
            )
        return ("block", idx)
    raise ValueError(f"Invalid steering locus: {locus!r}")


@dataclass(frozen=True, eq=False)
class SteeringVector:
    """Unit-norm residual-stream direction with provenance metadata."""

    direction_name: str
    vector: torch.Tensor  # unit L2 norm, CPU float32, 1D
    sha256: str
    locus: str = "action_query_final"
    expected_d_model: Optional[int] = None
    expected_checkpoint_sha256: Optional[str] = None
    expected_ancestor_model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_tensor(
        cls,
        raw_vector: torch.Tensor,
        *,
        direction_name: str,
        locus: str = "action_query_final",
        expected_sha256: Optional[str] = None,
        expected_checkpoint_sha256: Optional[str] = None,
        expected_ancestor_model: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "SteeringVector":
        """Build a canonical unit-norm steering vector from a raw tensor."""
        if not isinstance(raw_vector, torch.Tensor):
            raise ValueError("Steering vector must be a torch.Tensor")
        if raw_vector.dim() != 1 or raw_vector.numel() == 0:
            raise ValueError("Steering vector must be a non-empty 1D tensor")
        t = raw_vector.detach().cpu().to(torch.float32).contiguous()
        if not bool(torch.isfinite(t).all()):
            raise ValueError("Steering vector contains NaN or Inf values")
        norm = float(t.norm())
        if norm <= 1e-8:
            raise ValueError("Steering vector has near-zero norm and no direction")
        unit = (t / t.norm()).contiguous()
        sha = compute_vector_sha256(unit)
        if expected_sha256 is not None and expected_sha256 != sha:
            raise ValueError(
                f"Steering vector SHA-256 mismatch: expected {expected_sha256}, got {sha}"
            )
        parse_steering_locus(locus)  # validates locus syntax
        return cls(
            direction_name=direction_name,
            vector=unit,
            sha256=sha,
            locus=locus,
            expected_d_model=int(unit.numel()),
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_ancestor_model=expected_ancestor_model,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class SteeringConfig:
    """Opt-in steering intervention. Sham when disabled or alpha == 0."""

    steering_vector: SteeringVector
    alpha: float = 0.0
    enabled: bool = True
    record_pipeline_telemetry: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or abs(self.alpha) > MAX_ABS_ALPHA:
            raise ValueError(
                f"Steering alpha must be finite with |alpha| <= {MAX_ABS_ALPHA}, got {self.alpha}"
            )

    @property
    def is_active(self) -> bool:
        """True when the intervention actually modifies activations."""
        return self.enabled and self.alpha != 0.0

    @property
    def is_sham(self) -> bool:
        """True when this config must produce bit-identical sham behavior."""
        return (not self.enabled) or self.alpha == 0.0

    def validate_for_brain(self, brain: Any) -> None:
        """Validate dimensional, locus, checkpoint and ancestor provenance against ``brain``."""
        vec = self.steering_vector
        d_model = getattr(brain, "d_model", None)
        if d_model is not None and vec.vector.numel() != d_model:
            raise ValueError(
                f"Steering vector dim {vec.vector.numel()} != brain d_model {d_model}"
            )
        base_model = getattr(getattr(brain, "model", None), "base_model", None)
        layers = getattr(base_model, "h", None) if base_model is not None else None
        n_layers = len(layers) if layers is not None and len(layers) >= 1 else None
        parse_steering_locus(vec.locus, n_layers=n_layers)
        if vec.expected_checkpoint_sha256 is not None:
            identity = getattr(brain, "checkpoint_identity", None)
            actual_sha = identity.get("sha256") if isinstance(identity, dict) else None
            if actual_sha != vec.expected_checkpoint_sha256:
                raise ValueError(
                    "Steering vector checkpoint mismatch: expected sha256 "
                    f"{vec.expected_checkpoint_sha256}, brain reports {actual_sha}"
                )
        if vec.expected_ancestor_model is not None:
            if getattr(brain, "model_name", None) != vec.expected_ancestor_model:
                raise ValueError(
                    f"Steering vector ancestor mismatch: expected {vec.expected_ancestor_model!r}, "
                    f"brain is {getattr(brain, 'model_name', None)!r}"
                )


def save_steering_artifact(filepath: str | Path, sv: SteeringVector) -> str:
    """Serialize a steering vector to a CPU-only ``torch.save`` artifact. Returns the path."""
    path = Path(filepath)
    payload = {
        "schema": ARTIFACT_SCHEMA,
        "direction_name": sv.direction_name,
        "vector": sv.vector.detach().cpu().to(torch.float32).contiguous(),
        "sha256": sv.sha256,
        "locus": sv.locus,
        "expected_d_model": sv.expected_d_model,
        "expected_checkpoint_sha256": sv.expected_checkpoint_sha256,
        "expected_ancestor_model": sv.expected_ancestor_model,
        "metadata": dict(sv.metadata),
    }
    torch.save(payload, str(path))
    return str(path)


def load_steering_artifact(
    filepath: str | Path, *, verify_sha256: bool = True
) -> SteeringVector:
    """Load a steering artifact on CPU, verifying schema, finiteness and SHA-256."""
    path = Path(filepath)
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Unreadable steering artifact {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"Not a {ARTIFACT_SCHEMA} steering artifact: {path}")
    vector = payload.get("vector")
    if not isinstance(vector, torch.Tensor) or vector.dim() != 1 or vector.numel() == 0:
        raise ValueError("Corrupt steering artifact: missing or invalid vector")
    t = vector.detach().cpu().to(torch.float32).contiguous()
    if not bool(torch.isfinite(t).all()):
        raise ValueError("Corrupt steering artifact: non-finite vector values")
    norm = float(t.norm())
    if norm <= 1e-8:
        raise ValueError("Corrupt steering artifact: near-zero vector norm")
    sha = compute_vector_sha256(t)
    if verify_sha256 and payload.get("sha256") != sha:
        raise ValueError("Steering artifact SHA-256 mismatch (tampered or corrupted bytes)")
    locus = str(payload.get("locus", "action_query_final"))
    parse_steering_locus(locus)  # validates locus syntax
    expected_d_model = payload.get("expected_d_model")
    if expected_d_model is not None and int(expected_d_model) != t.numel():
        raise ValueError("Corrupt steering artifact: expected_d_model does not match vector")
    return SteeringVector(
        direction_name=str(payload.get("direction_name", "unnamed")),
        vector=t,
        sha256=sha,
        locus=locus,
        expected_d_model=int(t.numel()) if expected_d_model is None else int(expected_d_model),
        expected_checkpoint_sha256=payload.get("expected_checkpoint_sha256"),
        expected_ancestor_model=payload.get("expected_ancestor_model"),
        metadata=dict(payload.get("metadata") or {}),
    )

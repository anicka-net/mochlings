"""Playable Terrarium vertical slice for Project Mochi organisms."""

from __future__ import annotations

from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.cli import main
from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.persistence import TerrariumSaveManager
from mochi.terrarium.protocol import (
    CaretakerView,
    EntityView,
    MochlingStateView,
    WorldState,
)
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession

__all__ = [
    "MochlingAppearance",
    "TerrariumHabitat",
    "TerrariumSaveManager",
    "TerrariumSession",
    "TerrariumServer",
    "WorldState",
    "EntityView",
    "MochlingStateView",
    "CaretakerView",
    "main",
]

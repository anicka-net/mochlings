"""Deterministic 2D spatial primitives for Project Mochi simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec2D:
    """Immutable 2D vector for spatial coordinates and velocities."""

    x: float
    y: float

    def __add__(self, other: Vec2D) -> Vec2D:
        return Vec2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2D) -> Vec2D:
        return Vec2D(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2D:
        return Vec2D(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2D:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Vec2D:
        return Vec2D(self.x / scalar, self.y / scalar)

    def norm(self) -> float:
        """Euclidean magnitude of the vector."""
        return math.hypot(self.x, self.y)

    def distance_to(self, other: Vec2D) -> float:
        """Euclidean distance between two points."""
        return math.hypot(self.x - other.x, self.y - other.y)

    def normalized(self) -> Vec2D:
        """Return unit vector in this direction. Zero vector returns Vec2D(0.0, 0.0)."""
        n = self.norm()
        if n < 1e-9:
            return Vec2D(0.0, 0.0)
        return Vec2D(self.x / n, self.y / n)

    def dot(self, other: Vec2D) -> float:
        """Dot product of two vectors."""
        return self.x * other.x + self.y * other.y

    def clamp(self, min_x: float, max_x: float, min_y: float, max_y: float) -> Vec2D:
        """Clamp coordinates within a bounded 2D box."""
        cx = max(min_x, min(self.x, max_x))
        cy = max(min_y, min(self.y, max_y))
        return Vec2D(cx, cy)

    def angle_to(self, other: Vec2D) -> float:
        """Angle in radians from self to other point relative to positive X-axis."""
        return math.atan2(other.y - self.y, other.x - self.x)

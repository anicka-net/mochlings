"""Bramblebounce: a transient horizontal arch marker and crossing state.

The arch is a small marked strip on the floor with a centre line at ``x`` and
two edges at ``x - half_width`` and ``x + half_width``.  It is deliberately
world-side presentation/play state only: no entity, collision, food value,
Observation field or controller input is created by this module.

A crossing counts only when the same released ball clears both edges in order:
left edge then right edge lights the left berry (a left-to-right crossing);
right edge then left edge lights the right berry.  Reaching the far edge after
the near edge must happen while the ball is continuously in play (not held or
teleported).  When both berries are lit the arch blooms until the player moves
it.  Repeated snapshots are pure reads; only observed ball motion or explicit
interruption changes crossing state.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Set


class Bramblebounce:
    """Transient arch marker, crossing detector and push-ripple record."""

    DEFAULT_HALF_WIDTH: float = 0.35

    def __init__(
        self,
        width: float = 16.0,
        half_width: float = DEFAULT_HALF_WIDTH,
    ) -> None:
        if not math.isfinite(float(width)) or float(width) <= 0.0:
            raise ValueError("Bramblebounce width must be a positive finite number")
        if not math.isfinite(float(half_width)) or float(half_width) <= 0.0:
            raise ValueError("Bramblebounce half_width must be a positive finite number")
        self.width: float = float(width)
        self.half_width: float = float(half_width)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Reset the whole transient marker and every attempt/event record."""
        self.active: bool = False
        self.x: float = 0.0
        self.left: bool = False
        self.right: bool = False
        self.bloom: bool = False
        self.contributors: list[str] = []
        self.push_seq: int = 0
        self.push_actor: str = ""
        self.push_x: float = 0.0
        self.push_y: float = 0.0
        # Per-ball arming side ("left" or "right") and the actor whose most
        # recent real push is still propelling that ball.
        self._armed: Dict[str, str] = {}
        self._ball_pusher: Dict[str, str] = {}

    def set_bounds(self, width: float) -> None:
        """Update the usable world width after construction/restore."""
        if not math.isfinite(float(width)) or float(width) <= 0.0:
            raise ValueError("Bramblebounce width must be a positive finite number")
        self.width = float(width)

    # ------------------------------------------------------------------- API
    def place(self, x: Optional[float]) -> Dict[str, Any]:
        """Move the arch to ``x`` (clamped inside the floor) and reset attempt.

        ``None`` disables the marker.  Moving or disabling the arch cancels any
        unfinished crossing and clears berries/bloom/contributors.  The push
        ripple event record is intentionally monotonic across placements.
        """
        self._reset_attempt()
        if x is None:
            self.active = False
            self.x = 0.0
            self._ball_pusher.clear()
            return self.snapshot()
        if not math.isfinite(float(x)):
            raise ValueError("Bramblebounce x must be finite or None")
        min_x = 0.5 + self.half_width
        max_x = self.width - 0.5 - self.half_width
        if max_x < min_x:
            min_x = max_x = self.width / 2.0
        self.x = float(max(min_x, min(max_x, float(x))))
        self.active = True
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        """Return a JSON-safe view of the current marker/crossing state."""
        return {
            "active": bool(self.active),
            "x": float(self.x),
            "half_width": float(self.half_width),
            "left": bool(self.left),
            "right": bool(self.right),
            "bloom": bool(self.bloom),
            "contributors": list(self.contributors),
            "push_seq": int(self.push_seq),
            "push_actor": str(self.push_actor),
            "push_x": float(self.push_x),
            "push_y": float(self.push_y),
        }

    # ------------------------------------------------------------- crossings
    def observe_ball(self, ball_id: str, x: float) -> None:
        """Sample one released ball's horizontal centre at a simulation step."""
        if not self.active:
            return
        left_edge = self.x - self.half_width
        right_edge = self.x + self.half_width
        previous = self._armed.get(ball_id)
        if x <= left_edge:
            if previous == "right":
                self._complete_crossing(ball_id, "right_to_left")
            self._armed[ball_id] = "left"
        elif x >= right_edge:
            if previous == "left":
                self._complete_crossing(ball_id, "left_to_right")
            self._armed[ball_id] = "right"

    def cancel_entity(self, entity_id: str, *, clear_pusher: bool = True) -> None:
        """Cancel an unfinished crossing (and optionally current push credit)."""
        self._armed.pop(entity_id, None)
        if clear_pusher:
            self._ball_pusher.pop(entity_id, None)

    def forget_entity(self, entity_id: str) -> None:
        """Forget a removed entity completely."""
        self._armed.pop(entity_id, None)
        self._ball_pusher.pop(entity_id, None)

    def prune(self, present_ball_ids: Set[str]) -> None:
        """Drop tracking for balls no longer present in the world."""
        for ball_id in list(self._armed):
            if ball_id not in present_ball_ids:
                self._armed.pop(ball_id, None)
        for ball_id in list(self._ball_pusher):
            if ball_id not in present_ball_ids:
                self._ball_pusher.pop(ball_id, None)

    def clear_pusher(self, ball_id: str) -> None:
        """Stop attributing future crossings to a ball's previous push."""
        self._ball_pusher.pop(ball_id, None)

    # ---------------------------------------------------------------- pushes
    def record_ball_push(
        self,
        ball_id: str,
        actor_id: str,
        x: float,
        y: float,
    ) -> int:
        """Record a real executed push on the ball and its ripple event."""
        self.push_seq += 1
        self.push_actor = str(actor_id or "")
        self.push_x = float(x)
        self.push_y = float(y)
        self._ball_pusher[ball_id] = self.push_actor
        return self.push_seq

    # -------------------------------------------------------------- internals
    def _reset_attempt(self) -> None:
        self.left = False
        self.right = False
        self.bloom = False
        self.contributors.clear()
        self._armed.clear()
        self._ball_pusher.clear()

    def _complete_crossing(self, ball_id: str, direction: str) -> None:
        if self.bloom:
            return
        if direction == "left_to_right":
            self.left = True
        else:
            self.right = True
        if self.left and self.right:
            self.bloom = True
        actor = self._ball_pusher.get(ball_id, "")
        if actor and actor not in self.contributors:
            self.contributors.append(actor)

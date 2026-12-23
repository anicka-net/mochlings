"""World-side causal construction devices: pressure plates and berry dispensers.

These are AUTHORED WORLD MECHANICS (docs/PLAYABILITY-CAUSAL-SANDBOX-
PROPOSAL-20261127.md, section 3B), not learned intelligence. The simulator
owns the typed devices, occupancy evaluation, signal propagation, actuator
transitions and validation; the whole device graph is deterministic under a
given world seed because it holds no RNG of its own.

Hard boundaries respected here:

- ZERO NEURAL LEAKAGE: devices live only on the world/session side. Nothing
  in this module ever touches an ``Observation``; creatures infer nothing
  about plates, dispensers or links, and the spawned berries are ordinary
  real edible world entities. Device state may be shown to the player (the
  frontend view), never fed to a controller as privileged input.
- NO SILENT PHYSIOLOGY: a dispensing berry is spawned into the world at the
  dispenser's position. No nutrition or physiological credit is injected
  into any creature; eating still requires the creature's own validated EAT.
- HONEST ATTRIBUTION: every audit event names its source explicitly as
  ``autonomous_occupancy`` (with the occupying actor ids) or
  ``caretaker_test`` (a manual player test), so player intervention and real
  occupancy are never confused.

CPU-only by construction: plain dataclasses and arithmetic, no torch, no
network, no GPU anywhere in this module.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mochi.core.geometry import Vec2D

# Authored interactive world object catalog:
# - Triggers (emit signals): pressure_plate, bramble_gate
# - Actuators (react to signals): berry_dispenser
PLATE_KIND = "pressure_plate"
DISPENSER_KIND = "berry_dispenser"
GATE_KIND = "bramble_gate"
TRIGGER_KINDS: Tuple[str, ...] = (PLATE_KIND, GATE_KIND)
ACTUATOR_KINDS: Tuple[str, ...] = (DISPENSER_KIND,)
DEVICE_KINDS: Tuple[str, ...] = (PLATE_KIND, DISPENSER_KIND, GATE_KIND)
DEVICE_PRESETS: Tuple[str, ...] = ("starter_contraption",)

# Authored limits: the construction sandbox is a small toy, not a build economy.
MAX_DEVICES = 32
MAX_LINKS = 32
MAX_STEP_EVENTS = 64
MAX_EVENT_ACTORS = 16
MAX_VIEW_EVENTS = 8

# Layered habitats evaluate occupancy with an explicit vertical band so a
# plate on one terrace is not triggered by a creature passing on another.
LAYERED_OCCUPANCY_MAX_DY = 1.2

# The one ready-to-edit example: one plate on a natural high-traffic route
# near the nest/meadow, one dispenser nearby, wired together.
PRESET_STARTER_PLATE_XY = (7.5, 12.5)
PRESET_STARTER_DISPENSER_XY = (11.0, 12.5)

# Dispensed berry: an ORDINARY real edible red berry (same world entity kind
# the bushes grow), merely one-time (no regrowth slot).
DISPENSED_BERRY_NUTRITION = 0.45

AUTONOMOUS_SOURCE = "autonomous_occupancy"
CARETAKER_SOURCE = "caretaker_test"

# Event kinds on the bounded audit stream.
EVENT_PLATE_EDGE = "plate_rising_edge"
EVENT_GATE_BLOOM = "gate_bloom"
EVENT_DISPENSE = "dispense"


def _finite_float(value: Any, name: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return number


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty string without surrounding spaces")
    return value


@dataclass
class PressurePlate:
    """Occupancy sensor: a boolean signal over a physical region."""

    id: str
    x: float
    y: float
    radius: float = 1.0
    debounce_s: float = 0.8
    active: bool = False
    occupied_by: List[str] = field(default_factory=list)
    last_edge_sim: float = -1e9
    trigger_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["kind"] = PLATE_KIND
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PressurePlate":
        return cls(
            id=_nonempty_str(data.get("id"), "Pressure plate id"),
            x=_finite_float(data.get("x"), "Pressure plate x"),
            y=_finite_float(data.get("y"), "Pressure plate y"),
            radius=_finite_float(data.get("radius", 1.0), "Pressure plate radius", minimum=0.0),
            debounce_s=_finite_float(data.get("debounce_s", 0.8), "Pressure plate debounce_s", minimum=0.0),
            active=bool(data.get("active", False)),
            occupied_by=list(data.get("occupied_by", [])),
            last_edge_sim=_finite_float(data.get("last_edge_sim", -1e9), "Pressure plate last_edge_sim"),
            trigger_count=int(data.get("trigger_count", 0)),
        )


@dataclass
class BerryDispenser:
    """Actuator: releases ordinary real edible berries with visible stock."""

    id: str
    x: float
    y: float
    stock: int = 6
    max_stock: int = 6
    cooldown_s: float = 6.0
    next_ready_sim: float = 0.0
    last_triggered_sim: float = -1e9
    dispensed_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["kind"] = DISPENSER_KIND
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BerryDispenser":
        stock = int(data.get("stock", 6))
        max_stock = int(data.get("max_stock", 6))
        if stock < 0 or max_stock < 0 or stock > max_stock:
            raise ValueError("Berry dispenser stock must stay within [0, max_stock]")
        return cls(
            id=_nonempty_str(data.get("id"), "Berry dispenser id"),
            x=_finite_float(data.get("x"), "Berry dispenser x"),
            y=_finite_float(data.get("y"), "Berry dispenser y"),
            stock=stock,
            max_stock=max_stock,
            cooldown_s=_finite_float(data.get("cooldown_s", 6.0), "Berry dispenser cooldown_s", minimum=0.0),
            next_ready_sim=_finite_float(data.get("next_ready_sim", 0.0), "Berry dispenser next_ready_sim"),
            last_triggered_sim=_finite_float(data.get("last_triggered_sim", -1e9), "Berry dispenser last_triggered_sim"),
            dispensed_count=int(data.get("dispensed_count", 0)),
        )


@dataclass
class BrambleGate:
    """Interactive floral arch placed at (x, y) on any terrace.

    Counts continuous released-ball crossings within its vertical terrace band:
    left->right lights ``left``, right->left lights ``right``; when both are
    lit the gate blooms and fires a trigger signal to any wired actuators.
    """

    id: str
    x: float
    y: float
    half_width: float = 0.35
    left: bool = False
    right: bool = False
    bloom: bool = False
    trigger_count: int = 0
    kind: str = GATE_KIND
    _armed: Dict[str, str] = field(default_factory=dict, repr=False)

    def reset_crossings(self) -> None:
        self.left = False
        self.right = False
        self.bloom = False
        self._armed.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "half_width": self.half_width,
            "left": self.left,
            "right": self.right,
            "bloom": self.bloom,
            "trigger_count": self.trigger_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrambleGate":
        return cls(
            id=_nonempty_str(data.get("id"), "Gate id"),
            x=_finite_float(data.get("x"), "Gate x"),
            y=_finite_float(data.get("y"), "Gate y"),
            half_width=_finite_float(data.get("half_width", 0.35), "Gate half_width", minimum=0.05),
            left=bool(data.get("left", False)),
            right=bool(data.get("right", False)),
            bloom=bool(data.get("bloom", False)),
            trigger_count=int(data.get("trigger_count", 0)),
        )


@dataclass
class DeviceLink:
    """One directed wiring link: a trigger's signal fires an actuator."""

    id: str
    source_id: str
    target_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


Device = Any  # PressurePlate | BerryDispenser | BrambleGate


class DeviceGraph:
    """Deterministic world-side collection of devices and their wiring.

    All operations validate up front and raise ``ValueError`` on anything
    invalid (unknown ids, wrong endpoint types, duplicates, self-links,
    cycles, out-of-bounds placements, exhausted limits), so a caller can map
    rejections to honest error acknowledgements without ever mutating state
    partially. ``step`` evaluates occupancy, propagates rising edges along
    links and triggers connected dispensers; it returns bounded audit
    events with explicit source attribution.
    """

    def __init__(self) -> None:
        self.devices: Dict[str, Device] = {}
        self.links: Dict[str, DeviceLink] = {}
        self._next_kind_number: Dict[str, int] = {kind: 1 for kind in DEVICE_KINDS}
        self._next_link_number = 1

    # --- Placement helpers -----------------------------------------------

    @staticmethod
    def _settle_position(habitat: Any, x: float, y: float) -> Vec2D:
        """Clamp inside habitat bounds, then settle onto a surface (layered)."""
        clamped = Vec2D(
            max(0.5, min(float(habitat.width) - 0.5, x)),
            max(0.5, min(float(habitat.height) - 0.5, y)),
        )
        topology = getattr(habitat, "topology", None)
        if topology is not None:
            return topology.settle_position(clamped)
        return clamped

    @staticmethod
    def _validate_bounds(habitat: Any, x: float, y: float) -> None:
        if not (0.0 <= x <= float(habitat.width) and 0.0 <= y <= float(habitat.height)):
            raise ValueError(
                f"Device placement ({x}, {y}) is outside the habitat bounds "
                f"({habitat.width}x{habitat.height})")

    def _new_device_id(self, kind: str) -> str:
        if kind == PLATE_KIND:
            prefix = "plate"
        elif kind == GATE_KIND:
            prefix = "gate"
        else:
            prefix = "dispenser"
        while True:
            candidate = f"{prefix}-{self._next_kind_number[kind]}"
            self._next_kind_number[kind] += 1
            if candidate not in self.devices:
                return candidate

    # --- Construction operations ------------------------------------------

    def place_device(self, kind: str, x: float, y: float, habitat: Any) -> Device:
        """Place one new device of ``kind`` at (x, y), settled onto the ground."""
        if kind not in DEVICE_KINDS:
            raise ValueError(f"Unknown device kind {kind!r}; supported: {list(DEVICE_KINDS)}")
        if len(self.devices) >= MAX_DEVICES:
            raise ValueError(f"The construction sandbox holds at most {MAX_DEVICES} devices")
        x = _finite_float(x, "Device x")
        y = _finite_float(y, "Device y")
        self._validate_bounds(habitat, x, y)
        position = self._settle_position(habitat, x, y)
        device_id = self._new_device_id(kind)
        if kind == PLATE_KIND:
            device: Device = PressurePlate(id=device_id, x=position.x, y=position.y)
        elif kind == GATE_KIND:
            device = BrambleGate(id=device_id, x=position.x, y=position.y)
        else:
            device = BerryDispenser(id=device_id, x=position.x, y=position.y)
        self.devices[device_id] = device
        return device

    def move_device(self, device_id: str, x: float, y: float, habitat: Any) -> Device:
        """Move one existing device to (x, y), settled onto the ground."""
        device = self._require_device(device_id)
        x = _finite_float(x, "Device x")
        y = _finite_float(y, "Device y")
        self._validate_bounds(habitat, x, y)
        position = self._settle_position(habitat, x, y)
        device.x, device.y = position.x, position.y
        if isinstance(device, BrambleGate):
            device.reset_crossings()
        return device

    def remove_device(self, device_id: str) -> Device:
        """Remove one device and every link attached to it (cascade)."""
        device = self._require_device(device_id)
        for link_id in [lid for lid, link in self.links.items()
                        if device_id in (link.source_id, link.target_id)]:
            del self.links[link_id]
        del self.devices[device_id]
        return device

    def connect(self, source_id: str, target_id: str) -> DeviceLink:
        """Wire one pressure plate's signal to one berry dispenser."""
        if source_id == target_id:
            raise ValueError("A device cannot be linked to itself")
        source = self._require_device(source_id)
        target = self._require_device(target_id)
        if not isinstance(source, (PressurePlate, BrambleGate)):
            raise ValueError("Wiring sources must be trigger devices (pressure plates or bramble gates)")
        if not isinstance(target, BerryDispenser):
            raise ValueError("Wiring targets must be berry dispensers")
        for link in self.links.values():
            if link.source_id == source_id and link.target_id == target_id:
                raise ValueError("These devices are already wired together")
        if len(self.links) >= MAX_LINKS:
            raise ValueError(f"The construction sandbox holds at most {MAX_LINKS} links")
        # Cycle guard: with the frozen two-kind catalog a cycle is structurally
        # impossible, but the check keeps the invariant explicit for any future
        # junction-style device.
        self._reject_cycle(source_id, target_id)
        link = DeviceLink(id=f"link-{self._next_link_number}",
                          source_id=source_id, target_id=target_id)
        self._next_link_number += 1
        self.links[link.id] = link
        return link

    def _reject_cycle(self, source_id: str, target_id: str) -> None:
        visited = {target_id}
        frontier = [target_id]
        while frontier:
            current = frontier.pop()
            for link in self.links.values():
                if link.source_id == current:
                    if link.target_id == source_id or link.target_id in visited:
                        raise ValueError("Wiring links must stay acyclic")
                    visited.add(link.target_id)
                    frontier.append(link.target_id)

    def disconnect(self, link_id: Optional[str] = None,
                   source_id: Optional[str] = None,
                   target_id: Optional[str] = None) -> DeviceLink:
        """Remove one wiring link, addressed by id or by its endpoints."""
        if link_id is not None:
            if source_id is not None or target_id is not None:
                raise ValueError("Disconnect accepts a link id OR endpoint ids, not both")
            link = self.links.get(link_id)
            if link is None:
                raise ValueError(f"Unknown link id {link_id!r}")
            del self.links[link_id]
            return link
        if source_id is None or target_id is None:
            raise ValueError("Disconnect requires a link id or both endpoint ids")
        for link in self.links.values():
            if link.source_id == source_id and link.target_id == target_id:
                del self.links[link.id]
                return link
        raise ValueError(f"No link between {source_id!r} and {target_id!r}")

    def manual_test(self, device_id: str, habitat: Any,
                    sim_clock: float) -> List[Dict[str, Any]]:
        """Caretaker test: fire the device signal directly, honestly labelled.

        A plate test emits a rising edge (consuming the debounce window) and
        propagates along its links; a dispenser test triggers the dispenser
        itself. Either way every emitted event carries
        ``source="caretaker_test"`` so a manual test is never mistaken for
        autonomous creature occupancy.
        """
        device = self._require_device(device_id)
        sim_clock = _finite_float(sim_clock, "sim_clock")
        events: List[Dict[str, Any]] = []
        if isinstance(device, PressurePlate):
            device.trigger_count += 1
            device.last_edge_sim = sim_clock
            events.append(self._plate_event(device, CARETAKER_SOURCE, sim_clock,
                                             habitat, actor_ids=[]))
            events.extend(self._propagate(device, habitat, sim_clock,
                                           CARETAKER_SOURCE, actor_ids=[]))
        elif isinstance(device, BrambleGate):
            device.left = True
            device.right = True
            device.bloom = True
            device.trigger_count += 1
            events.append(self._gate_event(device, CARETAKER_SOURCE, sim_clock, habitat))
            events.extend(self._propagate(device, habitat, sim_clock,
                                           CARETAKER_SOURCE, actor_ids=[]))
        else:
            events.append(self._trigger_dispenser(device, habitat, sim_clock,
                                                  CARETAKER_SOURCE,
                                                  triggered_by=None, actor_ids=[]))
        return events

    def load_preset(self, preset_name: str, habitat: Any) -> Dict[str, str]:
        """Load one ready-to-edit example contraption, replacing the graph.

        The preset coordinates describe the layered meadow route; in a smaller
        habitat they clamp into bounds and settle onto the ground, so the
        example works in every profile.
        """
        if preset_name not in DEVICE_PRESETS:
            raise ValueError(f"Unknown device preset {preset_name!r}; "
                             f"supported: {list(DEVICE_PRESETS)}")
        self.clear()

        def clamped(xy: Tuple[float, float]) -> Tuple[float, float]:
            return (max(0.5, min(float(habitat.width) - 0.5, xy[0])),
                    max(0.5, min(float(habitat.height) - 0.5, xy[1])))

        plate_x, plate_y = clamped(PRESET_STARTER_PLATE_XY)
        dispenser_x, dispenser_y = clamped(PRESET_STARTER_DISPENSER_XY)
        plate = self.place_device(PLATE_KIND, plate_x, plate_y, habitat)
        dispenser = self.place_device(DISPENSER_KIND, dispenser_x, dispenser_y, habitat)
        link = self.connect(plate.id, dispenser.id)
        return {"plate_id": plate.id, "dispenser_id": dispenser.id, "link_id": link.id}

    def clear(self) -> None:
        """Remove every device and link."""
        self.devices.clear()
        self.links.clear()
        self._next_kind_number = {kind: 1 for kind in DEVICE_KINDS}
        self._next_link_number = 1

    # --- Deterministic stepping -------------------------------------------

    def step(self, habitat: Any, actors: Iterable[Any],
             sim_clock: float) -> List[Dict[str, Any]]:
        """Evaluate occupancy, propagate edges, trigger dispensers.

        Deterministic: no RNG, iteration in insertion order, all comparisons
        on the world simulation clock. Returns bounded audit events with
        explicit source attribution (``autonomous_occupancy`` with the
        occupying actor ids, vs ``caretaker_test`` from ``manual_test``).
        """
        sim_clock = _finite_float(sim_clock, "sim_clock")
        positions: List[Tuple[str, Vec2D]] = []
        for actor in actors:
            state = getattr(actor, "state", None)
            position = getattr(state, "position", None) if state is not None else None
            if position is not None:
                positions.append((str(actor.id), position))
        layered = getattr(habitat, "topology", None) is not None
        events: List[Dict[str, Any]] = []
        for device in list(self.devices.values()):
            if isinstance(device, PressurePlate):
                occupied_ids = self._occupying_actors(device, positions, layered)
                was_active = device.active
                device.occupied_by = occupied_ids
                device.active = bool(occupied_ids)
                if device.active and not was_active \
                        and (sim_clock - device.last_edge_sim) >= device.debounce_s:
                    device.last_edge_sim = sim_clock
                    device.trigger_count += 1
                    bounded_ids = occupied_ids[:MAX_EVENT_ACTORS]
                    events.append(self._plate_event(device, AUTONOMOUS_SOURCE,
                                                    sim_clock, habitat,
                                                    actor_ids=bounded_ids))
                    events.extend(self._propagate(device, habitat, sim_clock,
                                                   AUTONOMOUS_SOURCE,
                                                   actor_ids=bounded_ids))
            elif isinstance(device, BrambleGate):
                bloomed_now = self._step_gate(device, habitat, layered)
                if bloomed_now:
                    device.trigger_count += 1
                    events.append(self._gate_event(device, AUTONOMOUS_SOURCE, sim_clock, habitat))
                    events.extend(self._propagate(device, habitat, sim_clock,
                                                   AUTONOMOUS_SOURCE, actor_ids=[]))
        return events[:MAX_STEP_EVENTS]

    @staticmethod
    def _step_gate(gate: BrambleGate, habitat: Any, layered: bool) -> bool:
        """Evaluate released-ball crossings within this gate's terrace band."""
        entities = getattr(habitat, "entities", {}) or {}
        held_id = getattr(habitat, "held_entity_id", None)
        left_edge = gate.x - gate.half_width
        right_edge = gate.x + gate.half_width
        was_bloom = gate.bloom
        seen_balls: set[str] = set()
        for eid, ent in entities.items():
            shape = getattr(ent, "shape", None)
            kind = getattr(ent, "kind", None)
            if str(getattr(shape, "value", shape)).lower() != "circle" or str(getattr(kind, "value", kind)).lower() != "toy":
                continue
            seen_balls.add(eid)
            if eid == held_id:
                gate._armed.pop(eid, None)
                continue
            pos = getattr(ent, "position", None)
            if pos is None:
                continue
            if layered and abs(pos.y - gate.y) > LAYERED_OCCUPANCY_MAX_DY:
                gate._armed.pop(eid, None)
                continue
            if pos.x <= left_edge:
                if gate._armed.get(eid) == "right":
                    gate.right = True
                gate._armed[eid] = "left"
            elif pos.x >= right_edge:
                if gate._armed.get(eid) == "left":
                    gate.left = True
                gate._armed[eid] = "right"
        for stale in list(gate._armed):
            if stale not in seen_balls:
                del gate._armed[stale]
        if gate.left and gate.right:
            gate.bloom = True
        return gate.bloom and not was_bloom

    @staticmethod
    def _gate_event(gate: BrambleGate, source: str, sim_clock: float,
                    habitat: Any) -> Dict[str, Any]:
        return {
            "event": EVENT_GATE_BLOOM,
            "device_id": gate.id,
            "device_kind": gate.kind,
            "source": source,
            "actor_ids": [],
            "tick": int(getattr(habitat, "tick_count", 0)),
            "sim_clock": sim_clock,
            "x": gate.x,
            "y": gate.y,
        }

    @staticmethod
    def _occupying_actors(plate: PressurePlate,
                          positions: List[Tuple[str, Vec2D]],
                          layered: bool) -> List[str]:
        """Ids of the living creatures currently inside the plate's region."""
        occupied: List[str] = []
        for actor_id, position in positions:
            dx = position.x - plate.x
            dy = position.y - plate.y
            if math.hypot(dx, dy) > plate.radius:
                continue
            if layered and abs(dy) > LAYERED_OCCUPANCY_MAX_DY:
                continue
            occupied.append(actor_id)
        return occupied

    def _propagate(self, trigger: Any, habitat: Any, sim_clock: float,
                   source: str, actor_ids: List[str]) -> List[Dict[str, Any]]:
        """Propagate one trigger's signal along its outgoing links, in order."""
        events: List[Dict[str, Any]] = []
        for link in self.links.values():
            if link.source_id != trigger.id:
                continue
            target = self.devices.get(link.target_id)
            if not isinstance(target, BerryDispenser):
                continue
            events.append(self._trigger_dispenser(
                target, habitat, sim_clock, source, triggered_by=trigger.id,
                actor_ids=list(actor_ids)))
        return events

    def _trigger_dispenser(self, dispenser: BerryDispenser, habitat: Any,
                           sim_clock: float, source: str,
                           triggered_by: Optional[str],
                           actor_ids: List[str]) -> Dict[str, Any]:
        """One honest trigger attempt: dispense, cooldown-block or empty."""
        entity_id = None
        if dispenser.stock <= 0:
            status = "empty"
        elif sim_clock < dispenser.next_ready_sim:
            status = "cooldown"
        else:
            # An ordinary real edible red berry, settled onto the habitat
            # surface by the world's own spawn path. One-time (no regrowth
            # slot); no nutrition or physiological credit is ever injected
            # into a creature — eating still requires a validated EAT.
            entity_id = habitat.spawn_entity(
                kind="food", shape="circle", color="red",
                x=dispenser.x, y=dispenser.y,
                nutrition=DISPENSED_BERRY_NUTRITION, regrows=False,
                movable=True, authored=True)
            dispenser.stock -= 1
            dispenser.next_ready_sim = sim_clock + dispenser.cooldown_s
            dispenser.dispensed_count += 1
            dispenser.last_triggered_sim = sim_clock
            status = "dispensed"
        return {
            "event": EVENT_DISPENSE,
            "kind": DISPENSER_KIND,
            "device_id": dispenser.id,
            "source": source,
            "actor_ids": list(actor_ids[:MAX_EVENT_ACTORS]),
            "triggered_by": triggered_by,
            "status": status,
            "entity_id": entity_id,
            "stock": dispenser.stock,
            "sim_clock": sim_clock,
            "tick": int(getattr(habitat, "tick", 0)),
        }

    def _plate_event(self, plate: PressurePlate, source: str, sim_clock: float,
                     habitat: Any, actor_ids: List[str]) -> Dict[str, Any]:
        return {
            "event": EVENT_PLATE_EDGE,
            "kind": PLATE_KIND,
            "device_id": plate.id,
            "source": source,
            "actor_ids": list(actor_ids[:MAX_EVENT_ACTORS]),
            "triggered_by": None,
            "status": "signal",
            "entity_id": None,
            "stock": plate.trigger_count,
            "sim_clock": sim_clock,
            "tick": int(getattr(habitat, "tick", 0)),
        }

    # --- Lookup ------------------------------------------------------------

    def _require_device(self, device_id: str) -> Device:
        device = self.devices.get(device_id) if isinstance(device_id, str) else None
        if device is None:
            raise ValueError(f"Unknown device id {device_id!r}")
        return device

    def links_from(self, source_id: str) -> List[DeviceLink]:
        return [link for link in self.links.values() if link.source_id == source_id]

    # --- Views and persistence ----------------------------------------------

    def view(self, sim_clock: float, recent_events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Renderer-facing snapshot of the authoritative device state.

        This is world state shown to the PLAYER (visible stock, cooldown and
        active signals); it is never a neural input and never reaches an
        ``Observation``.
        """
        return {
            "devices": [device.to_dict() for device in self.devices.values()],
            "links": [link.to_dict() for link in self.links.values()],
            "sim_clock": float(sim_clock),
            "recent_events": list((recent_events or [])[-MAX_VIEW_EVENTS:]),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Full deterministic persistence bundle of the device graph."""
        return {
            "devices": [device.to_dict() for device in self.devices.values()],
            "links": [link.to_dict() for link in self.links.values()],
            "next_kind_number": {kind: int(number)
                                 for kind, number in self._next_kind_number.items()},
            "next_link_number": self._next_link_number,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "DeviceGraph":
        """Strictly validate and rebuild a persisted device graph.

        Raises ``ValueError`` on any malformed field, unknown kind, duplicate
        or dangling id, or wiring that violates the plate->dispenser rule.
        """
        if not isinstance(data, dict):
            raise ValueError("Device graph must be an object")
        graph = cls()
        raw_devices = data.get("devices", [])
        raw_links = data.get("links", [])
        if not isinstance(raw_devices, list) or not isinstance(raw_links, list):
            raise ValueError("Device graph devices and links must be lists")
        if len(raw_devices) > MAX_DEVICES or len(raw_links) > MAX_LINKS:
            raise ValueError("Persisted device graph exceeds the sandbox limits")
        for raw in raw_devices:
            if not isinstance(raw, dict):
                raise ValueError("Each device must be an object")
            kind = raw.get("kind")
            if kind == PLATE_KIND:
                device = PressurePlate.from_dict(raw)
            elif kind == GATE_KIND:
                device = BrambleGate.from_dict(raw)
            elif kind == DISPENSER_KIND:
                device = BerryDispenser.from_dict(raw)
            else:
                raise ValueError(f"Unknown device kind {kind!r}")
            if device.id in graph.devices:
                raise ValueError(f"Duplicate device id {device.id!r}")
            graph.devices[device.id] = device
        for raw in raw_links:
            if not isinstance(raw, dict):
                raise ValueError("Each link must be an object")
            link = DeviceLink(
                id=_nonempty_str(raw.get("id"), "Link id"),
                source_id=_nonempty_str(raw.get("source_id"), "Link source_id"),
                target_id=_nonempty_str(raw.get("target_id"), "Link target_id"))
            if link.id in graph.links:
                raise ValueError(f"Duplicate link id {link.id!r}")
            source = graph.devices.get(link.source_id)
            target = graph.devices.get(link.target_id)
            if not isinstance(source, (PressurePlate, BrambleGate)):
                raise ValueError(f"Link {link.id!r} source is not a trigger device")
            if not isinstance(target, BerryDispenser):
                raise ValueError(f"Link {link.id!r} target is not a berry dispenser")
            graph.links[link.id] = link
        counters = data.get("next_kind_number", {})
        if not isinstance(counters, dict) or set(counters) - set(DEVICE_KINDS):
            raise ValueError("Device graph counters must name known device kinds")
        try:
            graph._next_kind_number = {
                kind: int(counters.get(kind, 1)) for kind in DEVICE_KINDS}
            graph._next_link_number = int(data.get("next_link_number", 1))
        except (ValueError, TypeError):
            raise ValueError("Device graph counters must be integers")
        if any(number < 1 for number in graph._next_kind_number.values()) \
                or graph._next_link_number < 1:
            raise ValueError("Device graph counters must be positive")
        return graph

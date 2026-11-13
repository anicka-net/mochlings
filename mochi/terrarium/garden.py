"""Persistent garden plants: a finite fruit supply that depletes and regrows.

A *plant* is a world object with a stable identity that outlives its fruit. The
ordinary berry does not work this way: eating it deletes the entity and a *new*
entity is spawned later at the same place, under a new id. That is enough for the
world to keep a food supply, but it means a creature can never meet the same
object twice, and it means a rejection about a berry is never a rejection about
something that still exists.

This module owns the lifecycle:

                 regrowth
      depleted ----------> fruit available
          ^                      |
          |                      |
          +--------- EAT ---------+
                 succeeds

Everything here is deterministic, expressed in **simulated seconds**, and advanced
exactly once per shared physics step, so regrowth is independent of client frame
rate and of how many Mochlings are in the world.

## Observation modes

Whether the organism can *perceive* that a plant currently has fruit is a separate
decision from the lifecycle, and it is the scientific variable of this feature:

* ``g1_visible``  — the plant's shape changes while depleted, so ripeness is carried
  by the same sensory channels the frozen encoder already reads (shape one-hot).
  This is the playable game condition.
* ``g2_hidden``   — the appearance is identical whether or not fruit is present. The
  creature can only know about depletion from its own history. This is the research
  condition, and it exists precisely to test whether memory binds an experience to a
  plant at all.

The lifecycle, physics, nutrition, reward and validator behaviour are identical in
both modes. Only appearance differs. The mode is recorded in telemetry and saved
sessions so a run can never be ambiguous afterwards.

## What is deliberately not here

No species-specific behaviour, no environmental dependencies, no growth from seeds,
no plugin system. One species with a configurable capacity is enough to prove the
lifecycle; see `docs/GARDEN-20261031.md` §11 for how a second species slots in
without touching this file's state model.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional

from mochi.core.entities import (
    Affordance,
    ColorType,
    Entity,
    EntityType,
    ShapeType,
)

GARDEN_OBSERVATION_MODES = ("g1_visible", "g2_hidden")
DEFAULT_OBSERVATION_MODE = "g1_visible"

#: CLI-facing short names. `off` means no garden at all (the legacy world).
GARDEN_MODE_TO_OBSERVATION = {"g1": "g1_visible", "g2": "g2_hidden"}

#: Simulated seconds between the appearance of successive portions of fruit.
#:
#: Calibrated against the world clock rather than guessed: cognition runs every 0.4
#: simulated seconds, so this is an integer number of *decisions*. See
#: docs/GARDEN-20261031.md §5 for the measurement that fixed this value and the
#: reasoning about round-trip travel time.
DEFAULT_REGROWTH_SECONDS = 35.0


@dataclass(frozen=True)
class GardenSpecies:
    """The configurable traits of one kind of plant.

    Frozen so a species definition cannot drift while a world is running. Future
    species differ only through these fields; the lifecycle code never branches on
    the species key.
    """

    key: str
    capacity: int = 1
    nutrition_per_portion: float = 0.40
    regrowth_seconds: float = DEFAULT_REGROWTH_SECONDS
    ripe_shape: ShapeType = ShapeType.CIRCLE
    ripe_color: ColorType = ColorType.GREEN
    depleted_shape: Optional[ShapeType] = ShapeType.SQUARE
    depleted_color: Optional[ColorType] = None
    radius: float = 0.45

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"species {self.key!r} must carry at least one portion")
        if self.nutrition_per_portion < 0.0:
            raise ValueError(f"species {self.key!r} nutrition must be non-negative")
        if not (self.regrowth_seconds > 0.0):
            raise ValueError(f"species {self.key!r} regrowth interval must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "capacity": self.capacity,
            "nutrition_per_portion": self.nutrition_per_portion,
            "regrowth_seconds": self.regrowth_seconds,
            "ripe_shape": self.ripe_shape.value,
            "ripe_color": self.ripe_color.value,
            "depleted_shape": None if self.depleted_shape is None else self.depleted_shape.value,
            "depleted_color": None if self.depleted_color is None else self.depleted_color.value,
            "radius": self.radius,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GardenSpecies":
        return cls(
            key=str(data["key"]),
            capacity=int(data["capacity"]),
            nutrition_per_portion=float(data["nutrition_per_portion"]),
            regrowth_seconds=float(data["regrowth_seconds"]),
            ripe_shape=ShapeType(data["ripe_shape"]),
            ripe_color=ColorType(data["ripe_color"]),
            depleted_shape=None if data.get("depleted_shape") is None
            else ShapeType(data["depleted_shape"]),
            depleted_color=None if data.get("depleted_color") is None
            else ColorType(data["depleted_color"]),
            radius=float(data.get("radius", 0.45)),
        )


#: The only species shipped. One harvestable portion per cycle.
BERRY_BUSH = GardenSpecies(
    key="berry_bush",
    capacity=1,
    nutrition_per_portion=0.40,
    regrowth_seconds=DEFAULT_REGROWTH_SECONDS,
    ripe_shape=ShapeType.CIRCLE,
    ripe_color=ColorType.GREEN,
    depleted_shape=ShapeType.SQUARE,
    depleted_color=None,
    radius=0.45,
)


@dataclass
class GardenPlant:
    """One plant's mutable state. The entity itself lives in the habitat."""

    entity_id: str
    species: str
    portions: int
    regrow_remaining: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "species": self.species,
            "portions": int(self.portions),
            "regrow_remaining": float(self.regrow_remaining),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GardenPlant":
        return cls(
            entity_id=str(data["entity_id"]),
            species=str(data["species"]),
            portions=int(data["portions"]),
            regrow_remaining=float(data.get("regrow_remaining", 0.0)),
        )


@dataclass
class GardenState:
    """All garden plants in one habitat, plus the observation mode they use."""

    observation_mode: str = DEFAULT_OBSERVATION_MODE
    species: Dict[str, GardenSpecies] = field(default_factory=dict)
    plants: Dict[str, GardenPlant] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.observation_mode not in GARDEN_OBSERVATION_MODES:
            raise ValueError(f"unknown garden observation mode {self.observation_mode!r}")

    # ------------------------------------------------------------------ creation
    def add_plant(self, habitat, species: GardenSpecies, entity_id: str,
                  position) -> GardenPlant:
        """Create a plant entity at `position` and register its state."""
        if entity_id in self.plants:
            raise ValueError(f"plant id {entity_id!r} already exists in the garden")
        if entity_id in habitat.entities:
            raise ValueError(f"entity id {entity_id!r} already exists in the habitat")
        self.species.setdefault(species.key, species)
        entity = create_plant(entity_id=entity_id, position=position, species=species)
        habitat.entities[entity_id] = entity
        plant = GardenPlant(entity_id=entity_id, species=species.key, portions=species.capacity)
        self.plants[entity_id] = plant
        self._apply_appearance(habitat, plant, entity)
        return plant

    # ------------------------------------------------------------------ lifecycle
    def set_observation_mode(self, habitat, observation_mode: str) -> None:
        """Switch the garden's epistemic mode live (g1/g2 experiment toggle).

        Fruit portions and regrowth timers are world state and are preserved
        exactly; only the observable appearance of each plant is rewritten, so
        toggling g1_visible -> g2_hidden mid-run hides ripeness from the
        organism without resetting the ecology. The habitat's garden config is
        updated too, so a later world reset reproduces the new mode.
        """
        if observation_mode not in GARDEN_OBSERVATION_MODES:
            raise ValueError(f"unknown garden observation mode {observation_mode!r}")
        self.observation_mode = observation_mode
        for entity_id in sorted(self.plants):
            plant = self.plants[entity_id]
            self._apply_appearance(habitat, plant, habitat.entities[entity_id])
        config = getattr(habitat, "garden_config", None)
        if isinstance(config, dict):
            config["observation_mode"] = observation_mode

    def advance(self, habitat, dt: float) -> None:
        """Regrow one step of one portion for every plant whose fruit is below capacity.

        Called exactly once per shared physics microstep (see
        `TerrariumHabitat._step_replenishment`), so the number of creatures in the
        world cannot change the rate. Plants are visited in sorted id order so the
        result never depends on dictionary insertion order.
        """
        if dt < 0.0:
            raise ValueError("garden dt must be non-negative")
        if dt == 0.0:
            return
        for entity_id in sorted(self.plants):
            plant = self.plants[entity_id]
            species = self.species[plant.species]
            if plant.portions >= species.capacity:
                plant.regrow_remaining = 0.0
                continue
            if plant.regrow_remaining == 0.0:
                # A plant below capacity always has a running timer; this only happens
                # for a state restored from a save written mid-cycle.
                plant.regrow_remaining = species.regrowth_seconds
            plant.regrow_remaining = max(0.0, plant.regrow_remaining - dt)
            if plant.regrow_remaining > 0.0:
                continue
            plant.portions = min(species.capacity, plant.portions + 1)
            if plant.portions < species.capacity:
                plant.regrow_remaining = species.regrowth_seconds
            else:
                plant.regrow_remaining = 0.0
            self._apply_appearance(habitat, plant, habitat.entities[entity_id])

    def harvest(self, habitat, entity_id: str) -> Optional[float]:
        """Remove one portion and return the nutrition delivered, or None if not a plant.

        The caller (the habitat's EAT branch) has already validated the action, so a
        depleted plant never reaches this method: the validator rejects it because
        `is_edible` is False whenever `portions == 0`.
        """
        plant = self.plants.get(entity_id)
        if plant is None:
            return None
        species = self.species[plant.species]
        if plant.portions <= 0:
            return None
        nutrition = species.nutrition_per_portion
        plant.portions -= 1
        if plant.portions < species.capacity and plant.regrow_remaining == 0.0:
            plant.regrow_remaining = species.regrowth_seconds
        self._apply_appearance(habitat, plant, habitat.entities[entity_id])
        return nutrition

    # ------------------------------------------------------------------ appearance
    def _apply_appearance(self, habitat, plant: GardenPlant, entity: Entity) -> None:
        """Write the plant's current fruit state onto the entity's observable fields.

        This is the only place that changes a plant's shape, colour or affordances, so
        the entity and the plant state can never disagree. The entity keeps its id and
        position for the whole lifecycle.
        """
        species = self.species[plant.species]
        has_fruit = plant.portions > 0
        if self.observation_mode == "g1_visible":
            shape = species.ripe_shape if has_fruit else (species.depleted_shape or species.ripe_shape)
            color = species.ripe_color if has_fruit else (species.depleted_color or species.ripe_color)
        else:
            # g2_hidden: appearance is identical whether or not fruit is present. The
            # organism receives no perceptual signal about ripeness, by construction.
            shape = species.ripe_shape
            color = species.ripe_color
        entity.shape = shape
        entity.color = color
        entity.affordances = replace(
            entity.affordances,
            is_edible=has_fruit,
            is_movable=False,
            is_inspectable=True,
            nutrition=species.nutrition_per_portion if has_fruit else 0.0,
        )

    # ------------------------------------------------------------------ queries
    def portions_of(self, entity_id: str) -> Optional[int]:
        plant = self.plants.get(entity_id)
        return None if plant is None else plant.portions

    def is_ripe(self, entity_id: str) -> bool:
        return self.portions_of(entity_id) is not None and self.portions_of(entity_id) > 0

    def summary(self) -> Dict[str, Any]:
        """Human- and renderer-facing garden state. Observability is stated explicitly."""
        return {
            "observation_mode": self.observation_mode,
            "organism_can_perceive_ripeness": self.observation_mode == "g1_visible",
            "plants": [
                {
                    "entity_id": plant.entity_id,
                    "species": plant.species,
                    "portions": plant.portions,
                    "capacity": self.species[plant.species].capacity,
                    "ripe": plant.portions > 0,
                    "regrow_remaining": round(plant.regrow_remaining, 6),
                    # The whole interval travels with the frame, so no renderer needs
                    # to duplicate the simulation constant.
                    "regrowth_seconds": float(self.species[plant.species].regrowth_seconds),
                }
                for plant_id, plant in sorted(self.plants.items())
            ],
        }

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_mode": self.observation_mode,
            "species": {key: value.to_dict() for key, value in sorted(self.species.items())},
            "plants": [plant.to_dict() for plant in
                       (self.plants[key] for key in sorted(self.plants))],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GardenState":
        species = {str(key): GardenSpecies.from_dict(value)
                   for key, value in (data.get("species") or {}).items()}
        plants = {}
        for entry in data.get("plants") or []:
            plant = GardenPlant.from_dict(entry)
            if plant.species not in species:
                raise ValueError(f"plant {plant.entity_id!r} refers to unknown species "
                                 f"{plant.species!r}")
            plants[plant.entity_id] = plant
        return cls(observation_mode=str(data.get("observation_mode", DEFAULT_OBSERVATION_MODE)),
                   species=species, plants=plants)

    def restore_appearance(self, habitat) -> None:
        """Re-apply every plant's appearance after entities have been restored from a save."""
        for entity_id in sorted(self.plants):
            plant = self.plants[entity_id]
            entity = habitat.entities.get(entity_id)
            if entity is None:
                raise ValueError(f"saved garden plant {entity_id!r} has no matching entity")
            self._apply_appearance(habitat, plant, entity)


def create_plant(entity_id: str, position, species: GardenSpecies) -> Entity:
    """Build the physical entity for a plant.

    `EntityType.FOOD` is simulator truth for auditing; it is not a neural input (the
    encoder never reads it). A plant is rooted: `is_movable=False`, so PUSH is
    rejected by the ordinary validator and no new verb or special case is needed.
    """
    return Entity(
        id=entity_id,
        name=entity_id,
        entity_type=EntityType.FOOD,
        shape=species.ripe_shape,
        color=species.ripe_color,
        position=position,
        affordances=Affordance(
            is_edible=True,
            is_movable=False,
            is_inspectable=True,
            nutrition=species.nutrition_per_portion,
        ),
        radius=species.radius,
        regrows=False,   # regrowth is owned by the garden, not the replenishment queue
        authored=False,
    )

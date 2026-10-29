"""Domain entities and affordance definitions for Project Mochi."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict

from mochi.core.geometry import Vec2D


class ShapeType(str, Enum):
    """Categorical visual shapes for grounded perception."""

    CIRCLE = "circle"
    SQUARE = "square"
    TRIANGLE = "triangle"
    STAR = "star"


class ColorType(str, Enum):
    """Categorical visual colors for grounded perception."""

    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"


class EntityType(str, Enum):
    """Semantic class of world objects."""

    FOOD = "food"
    TOY = "toy"
    CREATURE = "creature"
    OBSTACLE = "obstacle"


@dataclass(frozen=True)
class Affordance:
    """Physical and biological affordances offered by an entity."""

    is_edible: bool = False
    is_movable: bool = False
    is_inspectable: bool = True
    nutrition: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_edible": self.is_edible,
            "is_movable": self.is_movable,
            "is_inspectable": self.is_inspectable,
            "nutrition": self.nutrition,
        }


@dataclass
class Entity:
    """Physical object in the toy world."""

    id: str
    name: str
    entity_type: EntityType
    shape: ShapeType
    color: ColorType
    position: Vec2D
    affordances: Affordance = field(default_factory=Affordance)
    radius: float = 0.5
    # Whether consuming this entity queues replenishment. Authored research food can
    # be genuinely one-time; every ordinary world entity keeps the historical True.
    regrows: bool = True
    # Whether this entity was placed by a research scenario rather than by the
    # habitat's own baseline population. Authored food is an *extra* slot on top of
    # the baseline, so the baseline population cap must not starve its replenishment.
    authored: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "entity_type": self.entity_type.value,
            "shape": self.shape.value,
            "color": self.color.value,
            "position": {"x": self.position.x, "y": self.position.y},
            "affordances": self.affordances.to_dict(),
            "radius": self.radius,
            "regrows": self.regrows,
            "authored": self.authored,
        }


def create_food(
    entity_id: str,
    position: Vec2D,
    color: ColorType = ColorType.RED,
    shape: ShapeType = ShapeType.CIRCLE,
    nutrition: float = 0.4,
    name: str = "berry",
) -> Entity:
    """Factory for edible food items."""
    return Entity(
        id=entity_id,
        name=name,
        entity_type=EntityType.FOOD,
        shape=shape,
        color=color,
        position=position,
        affordances=Affordance(is_edible=True, is_movable=True, is_inspectable=True, nutrition=nutrition),
        radius=0.4,
    )


def create_toy(
    entity_id: str,
    position: Vec2D,
    color: ColorType = ColorType.BLUE,
    shape: ShapeType = ShapeType.STAR,
    name: str = "ball",
) -> Entity:
    """Factory for interactive toy objects."""
    return Entity(
        id=entity_id,
        name=name,
        entity_type=EntityType.TOY,
        shape=shape,
        color=color,
        position=position,
        affordances=Affordance(is_edible=False, is_movable=True, is_inspectable=True, nutrition=0.0),
        radius=0.5,
    )


def create_obstacle(
    entity_id: str,
    position: Vec2D,
    color: ColorType = ColorType.YELLOW,
    shape: ShapeType = ShapeType.SQUARE,
    name: str = "block",
) -> Entity:
    """Factory for immovable obstacles."""
    return Entity(
        id=entity_id,
        name=name,
        entity_type=EntityType.OBSTACLE,
        shape=shape,
        color=color,
        position=position,
        affordances=Affordance(is_edible=False, is_movable=False, is_inspectable=True, nutrition=0.0),
        radius=0.8,
    )
